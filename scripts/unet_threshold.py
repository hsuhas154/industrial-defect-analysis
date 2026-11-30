#!/usr/bin/env python3
"""Choose the decision threshold of each fold's U-Net from that fold's validation images (test never loaded).

Rule (approved 2026-12-01, in idefect.evaluation.segmentation): per fold,
pixel counts of the five best-validation checkpoints (lambda 0, seeds 0-4) on
the fold's own validation images at thresholds 0.05, 0.10, ..., 0.95, summed
over the seeds; the threshold with the highest Dice, and among thresholds
within 0.002 of it the one closest to 0.5.

Integrity check first: at 0.5 every checkpoint must reproduce exactly the
validation counts logged at its best check during training (same images,
same execution), so the checkpoint on disk is the one that was selected.

Writes experiments/logs/unet_main/thresholds.json and thresholds_curves.png.
Running it again recomputes and must give the same thresholds.

Usage:
    python scripts/unet_threshold.py
"""

import _bootstrap  # noqa: F401

import json
import time
from pathlib import Path

import numpy as np
import torch

from idefect.config import load_config
from idefect.data.kolektor import load_kolektorsdd
from idefect.data.kolektor_seg import fold_samples, load_seg
from idefect.evaluation import segmentation as SE
from idefect.training import unet_protocol as P

OUT = Path("experiments/logs/unet_main")
CANVAS = (1296, 512)
SEEDS = (P.SEED_STUDY,) + P.SEEDS_MAIN


def runs_for(store, fold):
    ch = store.lambda_choice()
    lam = ch["lambda"]
    return [P.Run(1 if s == P.SEED_STUDY else 2, lam, fold, s) for s in SEEDS]


def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda")
    store = P.Store(OUT)
    if store.lambda_choice() is None or not all(store.done(r) for r in P.plan_runs(store.lambda_choice()["lambda"])):
        print("the main runs are not complete")
        return 1
    samples = load_kolektorsdd(load_config("configs/neu_baseline.yaml").kolektorsdd.root)
    folds = json.loads(Path("data/splits/kolektorsdd_folds.json").read_text())["folds"]
    grid = list(SE.GRID)
    i05 = grid.index(0.5)
    result = {"rule": SE.__doc__.split("Threshold rule")[1].strip(), "grid": grid, "lambda": store.lambda_choice()["lambda"],
              "folds": {}, "computed": time.strftime("%Y-%m-%d %H:%M:%S")}
    for f in P.FOLDS:
        val = load_seg(fold_samples(samples, folds[f])["val"], CANVAS, dev)      # validation only
        per_seed, checks = [], []
        for run in runs_for(store, f):
            net, stats, ck = SE.load_unet(store.pt(run), dev)
            c = SE.data_counts(net, val, stats, grid, dev)
            rec = store.load(run)
            logged = rec["best"]
            ok = c[i05, :3].tolist() == logged["tp_fp_fn"] and int(c[i05, 3]) == logged["fp_images"]
            checks.append({"run": run.name, "identical_to_training_log": ok, "now": c[i05, :4].tolist(),
                           "logged": logged["tp_fp_fn"] + [logged["fp_images"]]})
            print(f"fold {f} {run.name}: at 0.5 now {c[i05, :4].tolist()} logged {logged['tp_fp_fn'] + [logged['fp_images']]} "
                  f"-> {'identical' if ok else 'DIFFERENT'}", flush=True)
            per_seed.append(c)
            del net
            torch.cuda.empty_cache()
        pooled = np.sum(per_seed, axis=0)
        ch = SE.choose_threshold(pooled, grid)
        k = grid.index(ch["threshold"])
        result["folds"][str(f)] = {
            **ch, "checks": checks, "all_identical": all(x["identical_to_training_log"] for x in checks),
            "pooled_counts": pooled.tolist(), "per_seed_counts": [c.tolist() for c in per_seed],
            "at_default": SE.metrics(*pooled[i05, :3]) | {"fp_images": int(pooled[i05, 3])},
            "at_chosen": SE.metrics(*pooled[k, :3]) | {"fp_images": int(pooled[k, 3])},
            "calibration_check_half_best_dice": ch["best_dice"] / 2,
            "validation_images": len(val), "normal_images": int((~val.defective).sum()),
        }
        r = result["folds"][str(f)]
        print(f"fold {f}: chosen threshold {ch['threshold']:.2f} (Dice {ch['dice']:.4f}; at 0.5 {ch['dice_at_default']:.4f}; "
              f"within the tie: {ch['within_tie']}); precision {r['at_default']['precision']:.3f} -> {r['at_chosen']['precision']:.3f}, "
              f"recall {r['at_default']['recall']:.3f} -> {r['at_chosen']['recall']:.3f}, FP images (5 seeds) "
              f"{r['at_default']['fp_images']} -> {r['at_chosen']['fp_images']}; prediction best Dice / 2 = "
              f"{ch['best_dice'] / 2:.3f}", flush=True)
        del val
        torch.cuda.empty_cache()

    path = OUT / "thresholds.json"
    if not all(r["all_identical"] for r in result["folds"].values()):
        print("STOP: a checkpoint does not reproduce its logged validation counts; nothing written")
        return 2
    if path.exists():
        old = json.loads(path.read_text())
        same = all(old["folds"][f]["threshold"] == result["folds"][f]["threshold"] and
                   old["folds"][f]["pooled_counts"] == result["folds"][f]["pooled_counts"] for f in result["folds"])
        print(f"thresholds.json exists; recomputed values {'identical' if same else 'DIFFERENT'}; file kept as first written")
        return 0 if same else 2
    path.write_text(json.dumps(result, indent=1))
    figure(result, OUT / "thresholds_curves.png")
    print(f"saved {path} and {OUT / 'thresholds_curves.png'}")
    return 0


def figure(result, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = result["grid"]
    fig, axes = plt.subplots(2, len(result["folds"]), figsize=(24, 12), layout="constrained", squeeze=False)
    cmap = plt.get_cmap("viridis")
    for j, (f, r) in enumerate(result["folds"].items()):
        ax = axes[0, j]
        for i, c in enumerate(r["per_seed_counts"]):
            ax.plot(grid, [SE.dice(*row[:3]) for row in c], color=cmap(i / 5), lw=1, alpha=0.8, label=f"seed {SEEDS[i]}")
        ax.plot(grid, r["dice_curve"], color="k", lw=2.5, label="five seeds pooled (the rule)")
        ax.axvline(0.5, color="grey", ls=":", lw=1.2, label="default 0.5")
        ax.axvline(r["threshold"], color="tab:red", ls="--", lw=1.5, label=f"chosen {r['threshold']:.2f}")
        ax.set(title=f"fold {f}: validation Dice against threshold", xlabel="threshold", ylabel="Dice")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9, loc="lower center")
        ax = axes[1, j]
        pc = np.array(r["pooled_counts"], float)
        prec = pc[:, 0] / np.maximum(pc[:, 0] + pc[:, 1], 1)
        rec = pc[:, 0] / np.maximum(pc[:, 0] + pc[:, 2], 1)
        ax.plot(grid, prec, color="tab:blue", lw=2, label="pixel precision")
        ax.plot(grid, rec, color="tab:orange", lw=2, label="pixel recall")
        ax2 = ax.twinx()
        ax2.plot(grid, pc[:, 3] / 5, color="tab:purple", lw=1.5, ls="-.", label="false-positive normal images per seed")
        ax2.set_ylabel(f"false-positive normal images per seed (of {r['normal_images']})")
        ax.axvline(0.5, color="grey", ls=":", lw=1.2)
        ax.axvline(r["threshold"], color="tab:red", ls="--", lw=1.5)
        ax.set(title=f"fold {f}: pooled precision, recall and false alarms", xlabel="threshold", ylim=(0, 1.02))
        ax.grid(alpha=0.3)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=9, loc="lower center")
    fig.suptitle("Decision threshold per fold, chosen on that fold's validation images only (lambda 0, five seeds)",
                 fontsize=14)
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
