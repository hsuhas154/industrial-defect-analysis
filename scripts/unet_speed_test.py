#!/usr/bin/env python3
"""U-Net speed test on this GPU: seconds per epoch, peak memory and the ETA of the 4-2 plan.

Every setup (width x input size x batch size) trains for a few steps exactly as
real training would: bfloat16 autocast, channels-last memory, deterministic
cuDNN (the project default), AdamW, BCE + Dice loss, random flips on the GPU.
The images are random tensors of the real size (speed does not depend on
content). Epoch times use the real image counts of the three corrected
KolektorSDD folds (data/splits/kolektorsdd_folds.json).

Usage:
    python scripts/unet_speed_test.py
"""

import _bootstrap  # noqa: F401

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from idefect.data.kolektor import load_kolektorsdd
from idefect.models.unet import UNet, count_parameters

GB = 1 << 30


def fold_sizes(root: str, split_file: str):
    per_part = {}
    for s in load_kolektorsdd(root):
        per_part[s.part] = per_part.get(s.part, 0) + 1
    folds = json.loads(Path(split_file).read_text())["folds"]
    return [{k: sum(per_part[p] for p in f[k]) for k in ("train", "val", "test")} for f in folds]


def loss_fn(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


def measure(base, hw, batch, steps, warmup, deterministic=True):
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    dev = torch.device("cuda")
    model = UNet(1, base).to(dev, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.rand(batch, 1, *hw, device=dev).contiguous(memory_format=torch.channels_last)
    y = (torch.rand(batch, 1, *hw, device=dev) > 0.99).float()

    def step():
        xa, ya = (torch.flip(x, (-1,)), torch.flip(y, (-1,))) if torch.rand(()) < 0.5 else (x, y)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xa)
        loss = loss_fn(logits.float(), ya)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.train()
    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    torch.cuda.synchronize()
    train_s = (time.perf_counter() - t0) / steps
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        model(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            model(x)
        torch.cuda.synchronize()
    eval_s = (time.perf_counter() - t0) / steps
    out = {"base": base, "hw": list(hw), "batch": batch, "params": count_parameters(model),
           "train_s_per_image": train_s / batch, "eval_s_per_image": eval_s / batch,
           "peak_alloc_gb": torch.cuda.max_memory_allocated() / GB,
           "peak_reserved_gb": torch.cuda.max_memory_reserved() / GB, "deterministic": deterministic}
    del model, opt, x, y
    torch.cuda.empty_cache()
    return out


def epoch_seconds(r, f):
    return r["train_s_per_image"] * f["train"] + r["eval_s_per_image"] * f["val"]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", default="data/raw/KolektorSDD")
    p.add_argument("--split", default="data/splits/kolektorsdd_folds.json")
    p.add_argument("--epochs", type=int, default=150, help="epochs per main run (plan assumption)")
    p.add_argument("--study-epochs", type=int, default=100, help="epochs per loss-weight study run")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--study-weights", type=int, default=4)
    p.add_argument("--headroom-gb", type=float, default=0.1,
                   help="GPU memory always left free (default 0.1 GB = 100 MB)")
    p.add_argument("--out", default="experiments/results/unet_speed_test.json")
    a = p.parse_args()
    folds = fold_sizes(a.root, a.split)
    # Under Windows (WSL 2) the driver does not fail when the card is full: it moves the overflow
    # to system RAM and the GPU crawls. Capping PyTorch's allocator turns that into a clean
    # out-of-memory error, so a setup that does not fit is skipped instead of measured at a crawl.
    # The cap is what is free once this process's CUDA context exists, less the headroom, so the
    # card always keeps `headroom_gb` free (the context and the display live outside the cap).
    free_b, total_b = torch.cuda.mem_get_info(0)
    total_gb, cap_gb = total_b / GB, free_b / GB - a.headroom_gb
    torch.cuda.set_per_process_memory_fraction(cap_gb / total_gb, 0)
    print(f"GPU {torch.cuda.get_device_name(0)}, {total_gb:.2f} GB, {free_b / GB:.2f} GB free; PyTorch "
          f"capped at {cap_gb:.2f} GB ({a.headroom_gb * 1024:.0f} MB kept free); torch {torch.__version__}")
    print("fold image counts: " + "; ".join(f"fold {k}: train {f['train']}, val {f['val']}, test {f['test']}"
                                            for k, f in enumerate(folds)))
    results = []
    print(f"\n{'width':>5} {'input HxW':>10} {'batch':>5} {'params':>7} {'train s/img':>11} {'eval s/img':>10} "
          f"{'epoch s (avg fold)':>18} {'peak GB':>8}")
    for base in (32, 64):
        for hw in ((1280, 512), (640, 256)):
            for batch in (2, 4, 8, 16):
                try:
                    r = measure(base, hw, batch, steps=10, warmup=3)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(f"{base:>5} {hw[0]:>5}x{hw[1]:<4} {batch:>5}  out of memory")
                    break
                ep = sum(epoch_seconds(r, f) for f in folds) / len(folds)
                r["epoch_s_avg_fold"] = ep
                results.append(r)
                print(f"{base:>5} {hw[0]:>5}x{hw[1]:<4} {batch:>5} {r['params'] / 1e6:6.2f}M "
                      f"{r['train_s_per_image']:11.4f} {r['eval_s_per_image']:10.4f} {ep:18.2f} "
                      f"{r['peak_reserved_gb']:8.2f}")

    # fastest batch per (width, size) that fits under the cap
    best = {}
    for r in results:
        if r["peak_reserved_gb"] > cap_gb:
            continue
        key = (r["base"], tuple(r["hw"]))
        if key not in best or r["epoch_s_avg_fold"] < best[key]["epoch_s_avg_fold"]:
            best[key] = r

    # sustained speed (a warm GPU clocks lower) and the cost of determinism, recommended setup
    rec_key = (32, (1280, 512))
    sustained = cost = None
    if rec_key in best:
        b = best[rec_key]["batch"]
        steps = max(20, int(45 / (best[rec_key]["train_s_per_image"] * b)))
        sustained = measure(32, (1280, 512), b, steps=steps, warmup=3)
        cost = measure(32, (1280, 512), b, steps=10, warmup=3, deterministic=False)
        print(f"\nsustained ({steps} steps, about 45 s): train {sustained['train_s_per_image']:.4f} s/img "
              f"(short test {best[rec_key]['train_s_per_image']:.4f}); non-deterministic cuDNN: "
              f"{cost['train_s_per_image']:.4f} s/img")

    print(f"\nPlan: main {len(folds)} folds x {a.seeds} seeds x {a.epochs} epochs; loss-weight study "
          f"{a.study_weights} weights x {len(folds)} folds x {a.study_epochs} epochs; test set once per run")
    eta = []
    for (base, hw), r in sorted(best.items()):
        rr = dict(r)
        if (base, hw) == rec_key and sustained:
            rr["train_s_per_image"] = max(r["train_s_per_image"], sustained["train_s_per_image"])
        per_fold = [epoch_seconds(rr, f) for f in folds]
        test = [rr["eval_s_per_image"] * f["test"] for f in folds]
        main_s = a.seeds * sum(e * a.epochs + t for e, t in zip(per_fold, test))
        study_s = a.study_weights * sum(e * a.study_epochs + t for e, t in zip(per_fold, test))
        run_s = sum(e * a.epochs for e in per_fold) / len(folds)
        eta.append({"base": base, "hw": list(hw), "batch": r["batch"], "epoch_s": per_fold,
                    "run_min": run_s / 60, "main_h": main_s / 3600, "study_h": study_s / 3600,
                    "total_h": (main_s + study_s) / 3600})
        print(f"  width {base:>2}, {hw[0]}x{hw[1]}, batch {r['batch']:>2}: epoch {min(per_fold):.1f} to "
              f"{max(per_fold):.1f} s, one run {run_s / 60:.1f} min, main {main_s / 3600:.2f} h, "
              f"study {study_s / 3600:.2f} h, total {(main_s + study_s) / 3600:.2f} h")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"folds": folds, "results": results, "sustained": sustained,
                                       "nondeterministic": cost, "eta": eta, "plan": vars(a)}, indent=1))
    print(f"\n[saved] {a.out}")


if __name__ == "__main__":
    main()
