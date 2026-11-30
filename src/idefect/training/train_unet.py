"""U-Net training for KolektorSDD defect segmentation (one fold, one seed).

Loss: binary cross-entropy over the valid pixels plus ``dice_weight`` times
the mean soft Dice loss of the images (or tiles) in the batch that contain
defect pixels; padding never counts. Dice is not applied to images without a
defect: with +1 smoothing it equals P / (P + 1) there, P being the summed
probability over the whole image, so any residual probability on ~650,000
pixels costs almost 1, and predicting nothing at all scores better than a
working segmenter (the first pilot collapsed into exactly that; its training
loss matched the share of batches with a defect, 0.43 against 0.41
predicted). Background is left to the BCE, a proper scoring rule.

With ``prior_correction`` (tiles), the BCE weights defect and background
pixels by the ratio of their shares in whole training images to their shares
in the tiles, a standard correction for a shift of class priors, so tiles do
not teach the model that defects are more common than they are. Optimizer: AdamW
(fused), learning rate warmed up linearly over the first ``warmup_frac`` of
the steps and then decayed linearly to zero at the end of the step budget
(Li, Yumer and Ramanan, ICLR 2020: a budget-aware linear schedule).

Validation every ``val_every`` steps on whole validation images at native
resolution: global pixel Dice and IoU (threshold 0.5 on the sigmoid), the
validation loss, and how many normal images get any predicted defect pixel.
With ``grad_clip`` > 0 the total gradient norm of each step is capped at that
value (direction kept, size limited); the logged norm is the one before
clipping. The best validation Dice selects the checkpoint (``best_state``; the
weights after the last step are returned too, as ``final_state``); with
``patience`` > 0, training stops after that many validations without
improvement. The test set is never seen here.

Execution: bfloat16 autocast, channels-last, deterministic cuDNN,
``torch.compile`` (default mode, static shapes) and fused AdamW: measured
13 percent faster training and 35 percent faster inference on the laptop RTX
5070 with bit-identical repeat runs (scripts/unet_execution_test.py).
"""

from __future__ import annotations

import faulthandler
import sys
import time
from dataclasses import asdict, dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from idefect.data.kolektor_seg import SegData, augment, gather, norm_stats, tile_plan, to_input
from idefect.models.unet import UNet, count_parameters


@dataclass
class UNetTrainConfig:
    base: int = 32
    mode: str = "full"            # full | tiles
    tile_h: int = 512
    bg_per_fg: int = 2            # tiles: background tiles per defect-centred tile
    batch: int = 4
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_frac: float = 0.02
    steps: int = 7200             # optimizer steps; the learning rate reaches zero here
    val_every: int = 48           # steps between validations
    patience: int = 0             # validations without improvement before stopping (0: never)
    dice_weight: float = 1.0
    threshold: float = 0.5
    prior_correction: bool = False  # tiles: reweight BCE to the defect share of whole images
    grad_clip: float = 0.0          # > 0: cap the total gradient norm of each step at this value
    stop_at: int = 0                # > 0: stop after this step (the schedule still assumes ``steps``)
    compile: bool = True
    seed: int = 0
    stall_s: float = 300.0        # no validation for this long: dump stacks and exit


def seg_loss(logits: torch.Tensor, y: torch.Tensor, v: torch.Tensor, dice_weight: float,
             pos_w: float = 1.0, neg_w: float = 1.0) -> torch.Tensor:
    """(Weighted) BCE over valid pixels plus ``dice_weight`` x mean soft Dice of the samples with defects.

    No branch on the data (no GPU-to-CPU wait): a batch without any defect
    pixel gets a Dice term of exactly 0.
    """
    w = v * (y * pos_w + (1 - y) * neg_w)
    bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w).sum() / v.sum().clamp_min(1)
    if dice_weight == 0:
        return bce
    p = torch.sigmoid(logits) * v
    yv = y * v
    inter = (p * yv).sum((1, 2, 3))
    fg = yv.sum((1, 2, 3))
    per = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + fg + 1)
    has = (fg > 0).float()
    return bce + dice_weight * (per * has).sum() / has.sum().clamp_min(1)


def counts(pred: torch.Tensor, y: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """[TP, FP, FN] over valid pixels (int64)."""
    pred, y, v = pred.bool(), y.bool(), v.bool()
    return torch.stack([(pred & y & v).sum(), (pred & ~y & v).sum(), (~pred & y & v).sum()])


def dice_iou(c) -> Tuple[float, float]:
    tp, fp, fn = (float(x) for x in c)
    d = 2 * tp + fp + fn
    return (2 * tp / d if d else 1.0), (tp / (tp + fp + fn) if d else 1.0)


def lr_factor(t: int, steps: int, warmup: int) -> float:
    if t < warmup:
        return (t + 1) / warmup
    return max(0.0, (steps - t) / max(1, steps - warmup))


@torch.no_grad()
def evaluate(net, data: SegData, stats, cfg: UNetTrainConfig, device) -> Dict:
    net.eval()
    tot = torch.zeros(3, dtype=torch.long, device=device)
    loss_sum, fp_images = 0.0, 0
    for s0 in range(0, len(data), cfg.batch):
        items = [(i, 0) for i in range(s0, min(s0 + cfg.batch, len(data)))]
        x, y, v = gather(data, items, None)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = net(to_input(x, v, stats))
        logits = logits.float()
        yf, vf = y.float(), v.float()
        loss_sum += float(seg_loss(logits, yf, vf, cfg.dice_weight)) * len(items)
        pred = (torch.sigmoid(logits) > cfg.threshold) & v.bool()
        tot += counts(pred, y, v)
        normal = torch.from_numpy(~data.defective[s0:s0 + len(items)]).to(device)
        fp_images += int((pred.flatten(1).any(1) & normal).sum())
    net.train()
    d, iou = dice_iou(tot)
    return {"dice": d, "iou": iou, "loss": loss_sum / len(data), "tp_fp_fn": [int(c) for c in tot],
            "fp_images": fp_images, "normal_images": int((~data.defective).sum())}


def _batches(cfg: UNetTrainConfig, train: SegData, rng: np.random.Generator):
    """Endless stream of batches (lists of (image index, top row)); full mode uses whole canvases."""
    while True:
        if cfg.mode == "full":
            items = [(int(i), 0) for i in rng.permutation(len(train))]
        elif cfg.mode == "tiles":
            items = tile_plan(train, cfg.tile_h, cfg.bg_per_fg, rng)
        else:
            raise ValueError(f"mode must be full or tiles, not {cfg.mode}")
        for s0 in range(0, len(items), cfg.batch):
            yield items[s0:s0 + cfg.batch]


GB = 1 << 30


def use_all_cpu_threads() -> int:
    """Let PyTorch and the torch.compile workers use every CPU thread (training itself is GPU-bound)."""
    import os

    n = os.cpu_count() or 1
    torch.set_num_threads(n)
    try:
        import torch._inductor.config as inductor_config

        inductor_config.compile_threads = n
    except (ImportError, AttributeError):
        pass
    return n


def cap_gpu_memory(device: torch.device) -> float:
    """Cap PyTorch's allocator at exactly what the card can still give it: its own holdings plus free memory.

    Inside WSL the Windows driver does not refuse an allocation the card cannot
    hold; it moves the overflow to system RAM and the GPU crawls. With this
    cap PyTorch never asks for more than the card has (it raises an
    out-of-memory error instead). Called at start and again after the first
    validation, when the CUDA kernels and compiled code that live outside the
    allocator have been loaded. Returns the cap in GB.
    """
    idx = device.index if device.index is not None else torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(idx)
    cap = free + torch.cuda.memory_reserved(idx)
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total), idx)
    return cap / GB


def prior_weights(train: SegData, cfg: UNetTrainConfig, n_epochs: int = 50) -> Tuple[float, float, Dict]:
    """BCE weights for defect and background pixels that undo the class-prior shift of tile sampling.

    pi_full: share of defect pixels among the valid pixels of whole training
    images; pi_tiles: the same share in tiles drawn exactly as in training
    (``n_epochs`` epochs from a separate generator, so the training draws are
    unchanged). Weights pi_full / pi_tiles and (1 - pi_full) / (1 - pi_tiles).
    """
    v = train.valid.bool()
    pi_full = float(train.mask[v].float().mean())
    rng = np.random.default_rng(10_000 + cfg.seed)
    fg = vt = 0.0
    for _ in range(n_epochs):
        plan = tile_plan(train, cfg.tile_h, cfg.bg_per_fg, rng)
        for s0 in range(0, len(plan), 64):
            _, y, vv = gather(train, plan[s0:s0 + 64], cfg.tile_h)
            fg += float((y.bool() & vv.bool()).sum())
            vt += float(vv.sum())
    pi_tiles = fg / vt
    return pi_full / pi_tiles, (1 - pi_full) / (1 - pi_tiles), {"pi_full": pi_full, "pi_tiles": pi_tiles}


def train_unet(cfg: UNetTrainConfig, train: SegData, val: SegData, device: torch.device | None = None,
               log: Callable[[str], None] = print, on_val: Optional[Callable[[Dict], None]] = None) -> Dict:
    device = device or torch.device("cuda")
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    rng = np.random.default_rng(cfg.seed)
    if device.type == "cuda":
        torch.cuda.empty_cache()     # hand back memory cached by an earlier run (no effect on results)
    stats = norm_stats(train)
    pos_w, neg_w, priors = 1.0, 1.0, {}
    if cfg.mode == "tiles" and cfg.prior_correction:
        pos_w, neg_w, priors = prior_weights(train, cfg)
        log(f"prior correction: defect share {priors['pi_full']:.5f} in whole images, {priors['pi_tiles']:.5f} "
            f"in tiles; BCE weights defect {pos_w:.4f}, background {neg_w:.4f}")
    caps = [cap_gpu_memory(device)] if device.type == "cuda" else []
    model = UNet(1, cfg.base).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                            fused=device.type == "cuda")
    net = torch.compile(model, dynamic=False) if cfg.compile else model
    warmup = max(1, int(cfg.warmup_frac * cfg.steps))
    canvas_h = train.image.shape[-2]
    px_per_item = (cfg.tile_h if cfg.mode == "tiles" else canvas_h) / canvas_h   # in canvases
    curve, best, best_state, bad = [], None, None, 0
    batches = _batches(cfg, train, rng)
    loss_acc = torch.zeros((), device=device)
    gmax = torch.zeros((), device=device)
    gsum = torch.zeros((), device=device)
    n_acc = 0
    canvases = 0.0
    if device.type == "cuda":
        faulthandler.dump_traceback_later(cfg.stall_s, exit=True, file=sys.stderr)
    t0 = time.perf_counter()
    net.train()
    for t in range(cfg.steps):
        items = next(batches)
        x, y, v = gather(train, items, cfg.tile_h if cfg.mode == "tiles" else None)
        x, y, v, gain, bias = augment(x, y, v, rng)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = net(to_input(x, v, stats, gain, bias))
        loss = seg_loss(logits.float(), y.float(), v.float(), cfg.dice_weight, pos_w, neg_w)
        for g in opt.param_groups:
            g["lr"] = cfg.lr * lr_factor(t, cfg.steps, warmup)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # returns the norm before clipping, so the log always shows the raw gradient;
        # with grad_clip = 0 the limit is infinite and nothing is changed
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip if cfg.grad_clip > 0 else float("inf"))
        gmax = torch.maximum(gmax, gn)
        gsum += gn
        opt.step()
        loss_acc += loss.detach()
        n_acc += 1
        canvases += len(items) * px_per_item
        if (t + 1) % cfg.val_every == 0 or t + 1 == cfg.steps:
            m = evaluate(net, val, stats, cfg, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
                faulthandler.dump_traceback_later(cfg.stall_s, exit=True, file=sys.stderr)
            if device.type == "cuda" and len(caps) == 1:
                caps.append(cap_gpu_memory(device))
            point = {"step": t + 1, "wall_s": time.perf_counter() - t0, "epochs": canvases / len(train),
                     "train_loss": float(loss_acc) / n_acc, "lr": opt.param_groups[0]["lr"],
                     "grad_norm_mean": float(gsum) / n_acc, "grad_norm_max": float(gmax), **m}
            loss_acc.zero_()
            gmax.zero_()
            gsum.zero_()
            n_acc = 0
            curve.append(point)
            if best is None or m["dice"] > best["dice"]:
                best, bad = point, 0
                best_state = {k: v_.detach().clone() for k, v_ in model.state_dict().items()}
            else:
                bad += 1
            if on_val:
                on_val(point)
            if cfg.stop_at and t + 1 >= cfg.stop_at:
                break
            if cfg.patience and bad >= cfg.patience:
                log(f"early stop at step {t + 1}: no improvement in {cfg.patience} validations")
                break
    if device.type == "cuda":
        faulthandler.cancel_dump_traceback_later()
    final_state = {k: v_.detach().clone() for k, v_ in model.state_dict().items()}
    return {"config": asdict(cfg), "params": count_parameters(model), "norm": list(stats),
            "prior_weights": {"defect": pos_w, "background": neg_w, **priors}, "gpu_cap_gb": caps,
            "curve": curve, "best": best, "best_state": best_state, "final_state": final_state,
            "wall_s": time.perf_counter() - t0, "steps_run": curve[-1]["step"] if curve else 0}
