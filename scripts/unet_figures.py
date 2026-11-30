#!/usr/bin/env python3
"""Pictures of the KolektorSDD U-Net on its test images (made after the one-time test evaluation; no decision uses them).

Per fold, the seed whose test Dice (primary model, threshold 0.5) is the
median of the five is shown, so the pictures are typical rather than best
case. Its probability maps are recomputed and its per-image counts must equal
the saved test evaluation (test_per_image.npz) exactly.

Figures (experiments/logs/unet_main/figures/), drawn at native resolution (each
image panel has at least as many pixels as the image itself):
  unet_overlays.png          per fold: defective test images with the best, middle and worst
                             per-image Dice; green outline = ground truth, red = prediction at 0.5
  unet_failures_fold<k>.png  per fold: the three worst defective images and the three normal images
                             with the most false-positive pixels, each as overlay and probability map
  unet_dice_vs_size.png      per-image Dice against defect size, all seeds, all folds (from the saved counts)

Usage:
    python scripts/unet_figures.py
"""

import _bootstrap  # noqa: F401

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from idefect.config import load_config  # noqa: E402
from idefect.data.kolektor import load_kolektorsdd  # noqa: E402
from idefect.data.kolektor_seg import fold_samples, gather, load_seg, to_input  # noqa: E402
from idefect.evaluation import segmentation as SE  # noqa: E402
from idefect.training import unet_protocol as P  # noqa: E402

OUT = Path("experiments/logs/unet_main")
FIG = OUT / "figures"
CANVAS = (1296, 512)
DPI = 150
PANEL_W = 512 / DPI * 1.12        # inches per panel: room for the 500 px wide image at this dpi
PANEL_H = 1296 / DPI * 1.12 + 0.7  # plus room for a two-line title


def check_native(fig, image_axes, heights):
    """Raise if any image panel is drawn with fewer pixels than the image has (figures are never downscaled)."""
    fig.canvas.draw()
    k = DPI / fig.dpi                  # extents are measured at the figure's dpi; the file is saved at DPI
    worst = min(min(k * ax.get_window_extent().width / 500, k * ax.get_window_extent().height / h)
                for ax, h in zip(image_axes, heights))
    if worst < 1:
        raise RuntimeError(f"an image panel is drawn at {worst:.2f} of its native size")
    return worst


def image_dice(row):
    tp, fp, fn = row[:3]
    return SE.dice(tp, fp, fn)


@torch.no_grad()
def probabilities(net, data, stats, dev, batch=4):
    out = []
    for s0 in range(0, len(data), batch):
        items = [(i, 0) for i in range(s0, min(s0 + batch, len(data)))]
        x, y, v = gather(data, items, None)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            logits = net(to_input(x, v, stats))
        out.append(torch.sigmoid(logits.float()).cpu())
    return torch.cat(out)[:, 0].numpy()


def overlay(ax, img, mask, pred, title):
    rgb = np.repeat(img[..., None], 3, axis=2).astype(np.float32) / 255
    red = np.zeros_like(rgb)
    red[..., 0] = 1
    rgb = np.where(pred[..., None], 0.55 * rgb + 0.45 * red, rgb)
    ax.imshow(rgb, interpolation="nearest")
    if mask.any():
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cs:
            c = c[:, 0]
            ax.plot(np.r_[c[:, 0], c[0, 0]], np.r_[c[:, 1], c[0, 1]], color="lime", lw=1.2)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda")
    res = json.loads((OUT / "test_results.json").read_text())
    per_image = np.load(OUT / "test_per_image.npz")
    store = P.Store(OUT)
    lam = res["lambda"]
    samples = load_kolektorsdd(load_config("configs/neu_baseline.yaml").kolektorsdd.root)
    folds = json.loads(Path("data/splits/kolektorsdd_folds.json").read_text())["folds"]
    FIG.mkdir(parents=True, exist_ok=True)

    shown = {}
    size_rows = []
    for f in P.FOLDS:
        r = res["folds"][str(f)]
        tau = r["threshold"]
        ths = sorted({0.5, tau})
        k05 = ths.index(0.5)
        dices = [row["primary@0.5"]["dice"] for row in r["seeds"]]
        order = np.argsort(dices)
        seed = r["seeds"][int(order[len(order) // 2])]["seed"]
        test_samples = fold_samples(samples, folds[f])["test"]
        test = load_seg(test_samples, CANVAS, dev)
        heights = test.heights
        defect_px = np.array([int(test.mask[i].sum()) for i in range(len(test))])
        for row in r["seeds"]:
            pim = per_image[f"fold{f}_seed{row['seed']}_primary"][:, k05]
            for i in np.nonzero(test.defective)[0]:
                size_rows.append((f, row["seed"], int(defect_px[i]), image_dice(pim[i])))
        run = P.Run(1 if seed == P.SEED_STUDY else 2, lam, f, seed)
        net, stats, _ = SE.load_unet(store.pt(run), dev)
        prob = probabilities(net, test, stats, dev)
        saved = per_image[f"fold{f}_seed{seed}_primary"]
        tot, img_counts = SE.data_counts(net, test, stats, ths, dev, per_image=True)
        if not np.array_equal(img_counts, saved):
            print(f"STOP: fold {f} seed {seed} does not reproduce the saved per-image test counts")
            return 2
        imgs = test.image[:, 0].cpu().numpy()
        masks = test.mask[:, 0].cpu().numpy().astype(bool)
        valid = test.valid[:, 0].cpu().numpy().astype(bool)
        pred = (prob > 0.5) & valid
        d05 = np.array([image_dice(row) for row in saved[:, k05]])
        fp_px = saved[:, k05, 1]
        defect = np.nonzero(test.defective)[0]
        normal = np.nonzero(~test.defective)[0]
        ds = defect[np.argsort(-d05[defect], kind="stable")]
        mid = len(ds) // 2
        pick = list(ds[:2]) + list(ds[mid - 1:mid + 1]) + list(ds[-2:])
        worst_def = list(ds[-3:][::-1])
        worst_norm = list(normal[np.argsort(-fp_px[normal], kind="stable")][:3])
        shown[f] = dict(seed=seed, pick=pick, imgs=imgs, masks=masks, pred=pred, prob=prob, heights=heights,
                        d05=d05, fp_px=fp_px, defect_px=defect_px, ids=test.ids, worst_def=worst_def,
                        worst_norm=worst_norm, test_dice=dices[int(order[len(order) // 2])])
        print(f"fold {f}: seed {seed} (median test Dice {shown[f]['test_dice']:.4f}); per-image counts reproduced exactly")
        del net, test
        torch.cuda.empty_cache()

    crop = lambda a, h: a[:h, :500]
    # ---- overlays: best, middle and worst defective images per fold
    fig, axes = plt.subplots(len(P.FOLDS), 6, figsize=(6 * PANEL_W, len(P.FOLDS) * PANEL_H + 0.8), squeeze=False,
                             layout="constrained")
    drawn = []
    for row_ax, f in zip(axes, P.FOLDS):
        s = shown[f]
        for k, (ax, i) in enumerate(zip(row_ax, s["pick"])):
            h = s["heights"][i]
            tag = ("best", "best", "middle", "middle", "worst", "worst")[k]
            overlay(ax, crop(s["imgs"][i], h), crop(s["masks"][i], h), crop(s["pred"][i], h),
                    f"fold {f} ({tag}) {s['ids'][i]}\nDice {s['d05'][i]:.3f}, defect {s['defect_px'][i]} px")
            drawn.append((ax, h))
    fig.suptitle("U-Net on KolektorSDD test images (lambda 0, threshold 0.5; per fold the seed with the median test Dice)\n"
                 "green outline: ground truth; red: predicted defect pixels", fontsize=12)
    scale = check_native(fig, *zip(*drawn))
    fig.savefig(FIG / "unet_overlays.png", dpi=DPI)
    print(f"unet_overlays.png: smallest image panel at {scale:.2f} x native size")
    plt.close(fig)

    # ---- failures per fold: overlay and probability map
    for f in P.FOLDS:
        s = shown[f]
        cases = [("worst defective", i) for i in s["worst_def"]] + [("normal, most false alarms", i) for i in s["worst_norm"]]
        fig, axes = plt.subplots(2, 6, figsize=(6 * PANEL_W + 1.2, 2 * PANEL_H + 0.8), squeeze=False, layout="constrained")
        drawn = []
        for n, (kind, i) in enumerate(cases):
            ax_o, ax_p = axes[n // 3, 2 * (n % 3)], axes[n // 3, 2 * (n % 3) + 1]
            h = s["heights"][i]
            info = (f"Dice {s['d05'][i]:.3f}, defect {s['defect_px'][i]} px" if kind.startswith("worst")
                    else f"{s['fp_px'][i]} false-positive px")
            overlay(ax_o, crop(s["imgs"][i], h), crop(s["masks"][i], h), crop(s["pred"][i], h),
                    f"{kind}\n{s['ids'][i]}: {info}")
            im = ax_p.imshow(crop(s["prob"][i], h), cmap="magma", vmin=0, vmax=1, interpolation="nearest")
            ax_p.set_title(f"probability (max {crop(s['prob'][i], h).max():.2f})", fontsize=9)
            ax_p.axis("off")
            drawn += [(ax_o, h), (ax_p, h)]
        fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01, label="defect probability")
        fig.suptitle(f"Fold {f} test failures (seed {s['seed']}, threshold 0.5): top row the three worst defective images, "
                     f"bottom row the three normal images with the most false-positive pixels", fontsize=12)
        scale = check_native(fig, *zip(*drawn))
        fig.savefig(FIG / f"unet_failures_fold{f}.png", dpi=DPI)
        print(f"unet_failures_fold{f}.png: smallest image panel at {scale:.2f} x native size")
        plt.close(fig)

    # ---- per-image Dice against defect size (every seed, every fold)
    a = np.array(size_rows, float)
    fig, ax = plt.subplots(figsize=(14, 8), layout="constrained")
    marks = dict(zip(P.FOLDS, ["o", "s", "^"]))
    colors = dict(zip(P.FOLDS, ["tab:blue", "tab:orange", "tab:green"]))
    for f in P.FOLDS:
        m = a[:, 0] == f
        ax.scatter(a[m, 2], a[m, 3], marker=marks[f], color=colors[f], alpha=0.55, s=40, edgecolors="k", linewidths=0.4,
                   label=f"fold {f} ({int(m.sum() / 5)} defective test images x 5 seeds)")
    ax.set_xscale("log")
    ticks = [500, 700, 1000, 1500, 2000, 3000, 4000, 5000, 7000, 10000]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:,}" for t in ticks])
    ax.minorticks_off()
    ax.set(xlabel="defect size (pixels, log scale)", ylabel="per-image Dice at threshold 0.5",
           title="Per-image test Dice against defect size (primary model, every seed)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10)
    fig.savefig(FIG / "unet_dice_vs_size.png", dpi=DPI)
    plt.close(fig)
    small = a[:, 2] < np.median(a[:, 2])
    print(f"per-image Dice: images below the median defect size ({np.median(a[:, 2]):.0f} px) mean {a[small, 3].mean():.3f}, "
          f"above {a[~small, 3].mean():.3f}; images missed entirely (Dice 0): {int((a[:, 3] == 0).sum())} of {len(a)}")
    print(f"saved figures in {FIG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
