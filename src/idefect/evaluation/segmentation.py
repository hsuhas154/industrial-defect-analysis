"""Segmentation evaluation: pixel counts at many thresholds, Dice-optimal threshold, summary metrics.

All counts are over valid pixels only (the padding of the native-resolution
canvas never counts). A pixel is predicted defective when its sigmoid
probability is strictly greater than the threshold, as during training.

Threshold rule for the KolektorSDD U-Net (approved 2026-12-01, fixed before
any test image is used):
  * per fold, from that fold's own validation images only (each fold's test
    parts appear in the other folds' validation sets, so pooling validation
    across folds would use test images);
  * grid 0.05, 0.10, ..., 0.95;
  * pixel counts summed over the fold's five seeds (best-validation
    checkpoints), one Dice per threshold;
  * the threshold with the highest Dice; among thresholds within TIE of the
    best Dice, the one closest to 0.5.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch

GRID = tuple(round(0.05 * k, 2) for k in range(1, 20))
TIE = 0.002
DEFAULT = 0.5


@torch.no_grad()
def counts_at_thresholds(prob: torch.Tensor, y: torch.Tensor, v: torch.Tensor, thresholds: Sequence[float],
                         normal: torch.Tensor | None = None) -> np.ndarray:
    """Per threshold: [TP, FP, FN, normal images with any predicted pixel, images with any predicted pixel].

    ``prob``, ``y``, ``v``: N x 1 x H x W (probabilities, 0/1 mask, 0/1 valid);
    ``normal``: N booleans (image has no defect); defaults to ``y`` having no pixel.
    """
    yb, vb = y.bool(), v.bool()
    if normal is None:
        normal = ~(yb & vb).flatten(1).any(1)
    out = np.zeros((len(thresholds), 5), np.int64)
    for i, t in enumerate(thresholds):
        pred = (prob > t) & vb
        anyp = pred.flatten(1).any(1)
        out[i] = [int((pred & yb).sum()), int((pred & ~yb).sum()), int((~pred & yb & vb).sum()),
                  int((anyp & normal).sum()), int(anyp.sum())]
    return out


def dice(tp, fp, fn) -> float:
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else 1.0


def metrics(tp, fp, fn) -> Dict[str, float]:
    tp, fp, fn = float(tp), float(fp), float(fn)
    return {"dice": dice(tp, fp, fn), "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
            "precision": tp / (tp + fp) if tp + fp else 1.0, "recall": tp / (tp + fn) if tp + fn else 1.0}


def choose_threshold(pooled: np.ndarray, thresholds: Sequence[float] = GRID, tie: float = TIE,
                     default: float = DEFAULT) -> Dict:
    """Apply the rule to counts summed over seeds (rows: thresholds; columns TP, FP, FN, ...)."""
    d = np.array([dice(*row[:3]) for row in pooled])
    best = float(d.max())
    near = [t for t, x in zip(thresholds, d) if x >= best - tie]
    choice = min(near, key=lambda t: (abs(t - default), t))
    return {"threshold": float(choice), "dice": float(d[list(thresholds).index(choice)]), "best_dice": best,
            "dice_at_default": float(d[list(thresholds).index(default)]) if default in thresholds else None,
            "within_tie": [float(t) for t in near], "dice_curve": [float(x) for x in d]}


def load_unet(path, device: torch.device, state: str = "best_state", compile: bool = True):
    """U-Net from a main-run checkpoint, in evaluation mode, executed as during training validation.

    Returns (network, normalization stats, checkpoint). ``state``: "best_state"
    (the primary model) or "final_state" (the last weights, secondary).
    """
    from idefect.models.unet import UNet

    ck = torch.load(path, map_location=device)
    model = UNet(1, ck["config"]["base"]).to(device).to(memory_format=torch.channels_last)
    model.load_state_dict(ck[state])
    model.eval()
    net = torch.compile(model, dynamic=False) if compile else model
    return net, tuple(ck["norm"]), ck


@torch.no_grad()
def data_counts(net, data, stats, thresholds: Sequence[float], device: torch.device, batch: int = 4,
                per_image: bool = False):
    """Counts at every threshold over a whole data set (whole canvases, bfloat16 autocast as in validation).

    With ``per_image`` also returns an N x T x 5 array (one row of counts per image and threshold).
    """
    from idefect.data.kolektor_seg import gather, to_input

    net.eval()
    tot = np.zeros((len(thresholds), 5), np.int64)
    rows = []
    for s0 in range(0, len(data), batch):
        items = [(i, 0) for i in range(s0, min(s0 + batch, len(data)))]
        x, y, v = gather(data, items, None)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = net(to_input(x, v, stats))
        prob = torch.sigmoid(logits.float())
        normal = torch.from_numpy(~data.defective[s0:s0 + len(items)]).to(device)
        tot += counts_at_thresholds(prob, y, v, thresholds, normal)
        if per_image:
            for k in range(len(items)):
                rows.append(counts_at_thresholds(prob[k:k + 1], y[k:k + 1], v[k:k + 1], thresholds, normal[k:k + 1]))
    return (tot, np.stack(rows)) if per_image else tot
