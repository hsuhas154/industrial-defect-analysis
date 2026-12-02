#!/usr/bin/env python3
"""Why the app's KolektorSDD segmenter aligns the image width (Phase 4-5, docs/experiments.md section 43).

An upload 363 px wide came back with a "defect" along its whole right edge. Flipping it left to
right left the strip on the right, so it follows the edge, not the image content. The U-Net pools
four times, so it sees the image on a 16 px grid, and every training image was 500 px wide (its
right edge 4 px into a grid cell). This script measures that on crops of fold 2 validation images
(the exported model's own validation fold; no test image is read):

  1. width scan: one 300 px high crop per normal validation image at each width 288 to 303 (all 16
     positions on the grid); how many get a false detection, with the image placed as before (top
     left, no alignment) and with up to 15 columns reflected onto the right (``right_pad``);
  2. crop sizes: three crops per validation image at several sizes (defective images are cropped
     around their defect): false-alarm crops among normal ones and pixel Dice on defective ones;
  3. native images: alignment changes nothing at 500 px wide.

Writes experiments/app/kolektor_alignment.json and docs/figures/app_kolektor_alignment.png.

Usage:
    python scripts/app_kolektor_alignment.py
"""

import _bootstrap  # noqa: F401

import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from idefect.config import load_config  # noqa: E402
from idefect.data.kolektor import load_kolektorsdd, read_mask  # noqa: E402
from idefect.data.kolektor_seg import fold_samples  # noqa: E402
from idefect.inference.segment import GRID, NATIVE_WIDTH, KolektorSegmenter, right_pad  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "experiments" / "app" / "kolektor_unet.pt"
OUT = ROOT / "experiments" / "app" / "kolektor_alignment.json"
FIG = ROOT / "docs" / "figures" / "app_kolektor_alignment.png"
DPI = 150
SCAN_HEIGHT, SCAN_WIDTHS = 300, list(range(288, 288 + GRID))
SIZES = [(256, 363), (300, 300), (200, 200), (512, 256), (800, 400), (1235, 256), (1235, 333)]
CROPS_PER_IMAGE = 3
COL = {"before": "#f47230", "aligned": "#257de0"}   # orange: as before; blue: aligned
MARK = {"before": "o", "aligned": "s"}
LABEL = {"before": "as before (top left, no alignment)", "aligned": "aligned (right edge reflected onto the grid)"}


def crop_at(rng, g, gt, ch, cw):
    if gt.any():                                    # keep the defect inside the crop
        ys, xs = np.where(gt)
        cy, cx = int(ys.mean()), int(xs.mean())
        y0 = int(np.clip(cy - rng.integers(ch // 4, 3 * ch // 4 + 1), 0, g.shape[0] - ch))
        x0 = int(np.clip(cx - rng.integers(cw // 4, 3 * cw // 4 + 1), 0, g.shape[1] - cw))
    else:
        y0, x0 = int(rng.integers(0, g.shape[0] - ch + 1)), int(rng.integers(0, g.shape[1] - cw + 1))
    return np.ascontiguousarray(g[y0:y0 + ch, x0:x0 + cw]), gt[y0:y0 + ch, x0:x0 + cw]


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seg = KolektorSegmenter(MODEL, dev)
    fold = seg.meta["source"]["fold"]
    samples = load_kolektorsdd(load_config("configs/neu_baseline.yaml").kolektorsdd.root)
    folds = json.loads((ROOT / "data" / "splits" / "kolektorsdd_folds.json").read_text())["folds"]
    parts = fold_samples(samples, folds[fold])
    val = parts["val"]
    test_ids = {s.id for s in parts["test"]}
    assert not test_ids & {s.id for s in val}, "a validation image is also a test image"
    images = [cv2.imread(s.image, cv2.IMREAD_GRAYSCALE) for s in val]
    masks = [read_mask(s.mask) > 0 for s in val]
    normal = [g for g, s in zip(images, val) if not s.defective]
    print(f"fold {fold} validation: {len(val)} images ({len(normal)} normal); threshold {seg.threshold:g}; device {dev}")

    def fires(c, align):
        return bool((seg.probability(c, align=align) > seg.threshold).any())

    # 1. width scan
    rng = np.random.default_rng(0)
    scan = {"height": SCAN_HEIGHT, "normal_crops": len(normal), "rows": []}
    print(f"\n1. width scan ({SCAN_HEIGHT} px high, one crop per normal image; training width {NATIVE_WIDTH} is "
          f"{NATIVE_WIDTH % GRID} mod {GRID})\n   width  mod 16   false-alarm crops: before  aligned")
    for w in SCAN_WIDTHS:
        crops = [crop_at(rng, g, np.zeros_like(g, bool), SCAN_HEIGHT, w)[0] for g in normal]
        row = {"width": w, "mod": w % GRID, "pad": right_pad(w),
               "before": sum(fires(c, False) for c in crops), "aligned": sum(fires(c, True) for c in crops)}
        scan["rows"].append(row)
        print(f"   {w:5d} {w % GRID:6d}   {row['before']:13d}/{len(normal)} {row['aligned']:7d}/{len(normal)}", flush=True)

    # 2. crop sizes
    rng = np.random.default_rng(1)
    sizes = []
    print(f"\n2. crop sizes ({CROPS_PER_IMAGE} crops per validation image)")
    for ch, cw in SIZES:
        acc = {k: {"false_alarm_crops": 0, "normal_crops": 0, "tp": 0, "fp": 0, "fn": 0} for k in COL}
        for g, gt in zip(images, masks):
            for _ in range(CROPS_PER_IMAGE):
                c, m = crop_at(rng, g, gt, ch, cw)
                for k in COL:
                    pr = seg.probability(c, align=(k == "aligned")) > seg.threshold
                    a = acc[k]
                    if not m.any():
                        a["normal_crops"] += 1
                        a["false_alarm_crops"] += int(pr.any())
                    a["tp"] += int((pr & m).sum()); a["fp"] += int((pr & ~m).sum()); a["fn"] += int((~pr & m).sum())
        for a in acc.values():
            a["dice"] = 2 * a["tp"] / max(1, 2 * a["tp"] + a["fp"] + a["fn"])
        sizes.append({"height": ch, "width": cw, "mod": cw % GRID, **acc})
        print(f"   {ch:4d} x {cw:3d} (width {cw % GRID:2d} mod 16): " + "; ".join(
            f"{k} false alarms {a['false_alarm_crops']}/{a['normal_crops']}, Dice {a['dice']:.3f}" for k, a in acc.items()),
            flush=True)

    # 3. native images are unchanged
    same = all(np.array_equal(seg.probability(g, align=True), seg.probability(g, align=False)) for g in images)
    print(f"\n3. native {NATIVE_WIDTH} px images: aligned output identical to before on all {len(images)}: {same}")
    if not same:
        raise SystemExit("STOP: alignment changed a native image")

    OUT.write_text(json.dumps({"fold": fold, "split": "validation", "threshold": seg.threshold,
                               "width_scan": scan, "crop_sizes": sizes, "native_identical": same,
                               "evaluated": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))

    # figure: the scan, and a normal validation crop 256 x 363 (the upload's size) before and after: of one
    # such crop per normal image, the one with the median number of pixels marked before alignment
    rng = np.random.default_rng(3)
    crops = [crop_at(rng, g, np.zeros_like(g, bool), 256, 363)[0] for g in normal]
    counts = [int((seg.probability(c, align=False) > seg.threshold).sum()) for c in crops]
    c = crops[int(np.argsort(counts)[len(counts) // 2])]
    fig = plt.figure(figsize=(15, 4.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1])
    ax = fig.add_subplot(gs[0])
    x = [r["mod"] for r in scan["rows"]]
    for k in COL:
        ax.plot(x, [100 * r[k] / len(normal) for r in scan["rows"]], color=COL[k], marker=MARK[k], ms=8, lw=2,
                label=LABEL[k])
    ax.axvline(NATIVE_WIDTH % GRID, color="0.4", ls=":", lw=1.5)
    ax.text(NATIVE_WIDTH % GRID + 0.2, 92, f"training images\n({NATIVE_WIDTH} mod {GRID} = {NATIVE_WIDTH % GRID})",
            fontsize=9, color="0.3", va="top")
    ax.set_xticks(range(GRID))
    ax.set_xlabel(f"crop width mod {GRID} (widths {SCAN_WIDTHS[0]} to {SCAN_WIDTHS[-1]})")
    ax.set_ylabel("normal crops with a false detection (%)")
    ax.set_ylim(-3, 103)
    ax.grid(alpha=0.25)
    ax.legend(loc="center left", fontsize=9, frameon=False)
    ax.set_title(f"(a) Normal fold {fold} validation crops, {SCAN_HEIGHT} px high ({len(normal)} per width)")
    for j, k in enumerate(COL):
        p = seg.probability(c, align=(k == "aligned"))
        m = p > seg.threshold
        rgb = cv2.cvtColor(c, cv2.COLOR_GRAY2RGB).astype(float)
        rgb[m] = 0.45 * rgb[m] + 0.55 * np.array([236, 70, 71])
        a2 = fig.add_subplot(gs[j + 1])
        a2.imshow(rgb.astype(np.uint8), interpolation="nearest")
        a2.set_xticks([]); a2.set_yticks([])
        a2.set_title(f"({'bc'[j]}) {k}: {int(m.sum()):,} pixels marked, highest {p.max():.3f}")
        a2.set_xlabel(f"normal validation crop, 363 x 256 (363 = {363 % GRID} mod {GRID});\nthe median of "
                      f"{len(crops)} such crops by pixels marked before" if j == 0 else
                      f"the same crop: {right_pad(363)} columns reflected on the right,\nthen cut away from the output",
                      fontsize=9)
    fig.savefig(FIG, dpi=DPI)
    print(f"\nwrote {OUT.relative_to(ROOT)} and {FIG.relative_to(ROOT)} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
