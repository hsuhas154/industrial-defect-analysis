#!/usr/bin/env python3
"""Execution speed-ups for U-Net training that leave the maths unchanged: measured, and checked for reproducibility.

Setup measured: width 32, the native-resolution canvas 1296 x 512 (KolektorSDD
images are 500 px wide and 1,235 to 1,285 px tall, padded, never resized),
batch 4, bfloat16 autocast, channels-last, deterministic cuDNN (the project
default), BCE + Dice loss, random flips on the GPU. Variants:

  eager             PyTorch as is, AdamW (default implementation)
  eager+fused       AdamW(fused=True): one GPU program updates every parameter
  compile+fused     torch.compile (default mode): fuses batch norm, ReLU and friends
  compile-cg+fused  torch.compile(mode="reduce-overhead"): also CUDA graphs

For each variant: training and inference seconds per image (after warm-up and
compilation, which is timed separately), peak GPU memory, and a
reproducibility check: two runs from the same seed on the same data must give
bit-identical losses and weights. A variant that is not reproducible is
reported and must not be used for the main runs.

PyTorch is capped at the free GPU memory less 100 MB (inside WSL the Windows
driver would otherwise move overflow to system RAM and crawl).

Usage:
    python scripts/unet_execution_test.py
"""

import _bootstrap  # noqa: F401

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from idefect.models.unet import UNet

GB = 1 << 30
VARIANTS = {
    "eager": (None, False),
    "eager+fused": (None, True),
    "compile+fused": ("default", True),
    "compile-cg+fused": ("reduce-overhead", True),
}


def loss_fn(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


def build(variant, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    mode, fused = VARIANTS[variant]
    model = UNet(1, 32).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=fused)
    net = torch.compile(model, mode=mode) if mode else model
    return model, net, opt


def data(batch, hw, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.rand(batch, 1, *hw, device="cuda", generator=g).contiguous(memory_format=torch.channels_last)
    y = (torch.rand(batch, 1, *hw, device="cuda", generator=g) > 0.99).float()
    return x, y, torch.Generator().manual_seed(seed)    # CPU generator: flips never wait for the GPU


def step(net, opt, x, y, g):
    flip = bool(torch.rand((), generator=g) < 0.5)
    xa, ya = (torch.flip(x, (-1,)), torch.flip(y, (-1,))) if flip else (x, y)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = net(xa)
    loss = loss_fn(logits.float(), ya)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return loss.detach()


def fingerprint(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def run_variant(variant, batch, hw, steps):
    torch._dynamo.reset()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    # reproducibility: two identical runs of 8 steps
    prints, losses = [], []
    t_first = None
    for rep in range(2):
        model, net, opt = build(variant, seed=0)
        x, y, g = data(batch, hw, seed=1)
        net.train()
        t0 = time.perf_counter()
        ls = [float(step(net, opt, x, y, g)) for _ in range(8)]
        torch.cuda.synchronize()
        if rep == 0:
            t_first = time.perf_counter() - t0          # includes compilation
        losses.append(ls)
        prints.append(fingerprint(model))
        del model, net, opt
    reproducible = losses[0] == losses[1] and prints[0] == prints[1]
    # speed
    model, net, opt = build(variant, seed=0)
    x, y, g = data(batch, hw, seed=1)
    net.train()
    for _ in range(5):
        step(net, opt, x, y, g)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        step(net, opt, x, y, g)
    torch.cuda.synchronize()
    train_s = (time.perf_counter() - t0) / steps / batch
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):
            net(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            net(x)
        torch.cuda.synchronize()
    eval_s = (time.perf_counter() - t0) / steps / batch
    out = {"variant": variant, "train_s_per_image": train_s, "eval_s_per_image": eval_s,
           "first_8_steps_s_incl_compile": t_first, "peak_reserved_gb": torch.cuda.max_memory_reserved() / GB,
           "reproducible": reproducible, "loss_after_8_steps": losses[0][-1], "weights_sha": prints[0]}
    del model, net, opt, x, y
    torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--height", type=int, default=1296)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--headroom-gb", type=float, default=0.1)
    p.add_argument("--variants", nargs="*", default=list(VARIANTS))
    p.add_argument("--out", default="experiments/results/unet_execution_test.json")
    a = p.parse_args()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    free_b, total_b = torch.cuda.mem_get_info(0)
    cap_gb = free_b / GB - a.headroom_gb
    torch.cuda.set_per_process_memory_fraction(cap_gb / (total_b / GB), 0)
    print(f"GPU {torch.cuda.get_device_name(0)}; PyTorch capped at {cap_gb:.2f} GB; torch {torch.__version__}")
    print(f"width 32, input {a.height}x{a.width}, batch {a.batch}, {a.steps} timed steps per variant\n")
    print(f"{'variant':<18} {'train s/img':>11} {'eval s/img':>10} {'vs eager':>9} {'first 8 steps':>13} "
          f"{'peak GB':>8} {'reproducible':>12}")
    res = []
    for v in a.variants:
        r = run_variant(v, a.batch, (a.height, a.width), a.steps)
        res.append(r)
        base = res[0]["train_s_per_image"]
        print(f"{v:<18} {r['train_s_per_image']:11.4f} {r['eval_s_per_image']:10.4f} "
              f"{base / r['train_s_per_image']:8.2f}x {r['first_8_steps_s_incl_compile']:12.1f}s "
              f"{r['peak_reserved_gb']:8.2f} {str(r['reproducible']):>12}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"settings": vars(a), "results": res}, indent=1))
    print(f"\n[saved] {a.out}")


if __name__ == "__main__":
    main()
