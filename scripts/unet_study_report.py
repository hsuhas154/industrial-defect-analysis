#!/usr/bin/env python3
"""Figures and numbers for the stage 1 loss-weight study (validation only).

Reads the finished stage 1 records in experiments/logs/unet_main/runs and writes, next to them:
  study_analysis.json    per run: best, best 5-check average, late (last-quarter) and final Dice,
                         false-positive images and pixels, pixel precision and recall, dips
  study_full_curves.png  every curve per fold: Dice, precision, recall, false-positive images and pixels
  study_full_summary.png last-quarter statistics per lambda and fold, and precision against recall per fold

Usage:
    python scripts/unet_study_report.py
"""

import _bootstrap  # noqa: F401

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from idefect.training import unet_protocol as P  # noqa: E402

OUT = Path("experiments/logs/unet_main")
COLOR = dict(zip(P.LAMBDAS, ["tab:purple", "tab:orange", "tab:blue", "tab:green"]))
MARKER = dict(zip(P.FOLDS, ["o", "s", "^"]))


def smooth(x, k=5):
    return np.convolve(np.asarray(x, float), np.ones(k) / k, "valid")


def stats(rec):
    c = rec["curve"]
    n = len(c)
    q = c[int(0.75 * n):]
    tp, fp, fn = (sum(p["tp_fp_fn"][k] for p in q) for k in range(3))
    after = c[int(0.1 * n):]
    return {"best": rec["best"]["dice"], "best_epoch": rec["best"]["epochs"], "ma5": P.ma5(c)["dice"],
            "late": P.late(c)["dice"], "late_sd": float(np.std([p["dice"] for p in q], ddof=1)),
            "final": c[-1]["dice"], "fp_images": P.late(c)["fp"], "fp_pixels": fp / len(q), "fn_pixels": fn / len(q),
            "precision": tp / (tp + fp), "recall": tp / (tp + fn),
            "dips": sum(1 for a, b in zip(after, after[1:]) if a["dice"] - b["dice"] > 0.15),
            "normal_images": c[0]["normal_images"], "wall_s": rec["wall_s"]}


def curves(store):
    fig, ax = plt.subplots(5, len(P.FOLDS), figsize=(32, 30), layout="constrained", squeeze=False)
    for j, f in enumerate(P.FOLDS):
        for lam in P.LAMBDAS:
            c = store.load(P.Run(1, lam, f, P.SEED_STUDY))["curve"]
            ep = np.array([p["epochs"] for p in c])
            e5 = ep[4:]
            tp, fp, fn = (np.array([p["tp_fp_fn"][i] for p in c], float) for i in range(3))
            d = [p["dice"] for p in c]
            lab = f"lambda {lam:g}"
            ax[0, j].plot(ep, d, color=COLOR[lam], lw=0.5, alpha=0.3)
            ax[0, j].plot(e5, smooth(d), color=COLOR[lam], lw=1.8, label=lab)
            ax[1, j].plot(e5, smooth(tp / np.maximum(tp + fp, 1)), color=COLOR[lam], lw=1.6, label=lab)
            ax[2, j].plot(e5, smooth(tp / np.maximum(tp + fn, 1)), color=COLOR[lam], lw=1.6, label=lab)
            ax[3, j].plot(e5, smooth([p["fp_images"] for p in c]), color=COLOR[lam], lw=1.6, label=lab)
            ax[4, j].plot(e5, smooth(fp), color=COLOR[lam], lw=1.6, label=lab)
        n = c[0]["normal_images"]
        for a in ax[:, j]:
            a.axvspan(0.75 * P.EPOCHS, P.EPOCHS, color="grey", alpha=0.1)
            a.grid(alpha=0.3)
            a.legend(fontsize=9)
            a.set_xlabel("epochs")
        ax[0, j].set(title=f"fold {f}: validation Dice (thin: every check; thick: 5-check average; shaded: last quarter)",
                     ylabel="Dice", ylim=(0, 0.95))
        ax[1, j].set(title=f"fold {f}: pixel precision TP / (TP + FP), 5-check average", ylabel="precision", ylim=(0, 1.02))
        ax[2, j].set(title=f"fold {f}: pixel recall TP / (TP + FN), 5-check average", ylabel="recall", ylim=(0, 1.02))
        ax[3, j].set(title=f"fold {f}: normal validation images with any predicted defect pixel (of {n}), 5-check average",
                     ylabel="images", ylim=(0, n + 1))
        ax[4, j].set(title=f"fold {f}: false-positive pixels over all validation images, 5-check average (log scale)",
                     ylabel="pixels", yscale="log")
    fig.suptitle("Lambda study (folds 0-2, seed 0), validation only: every curve", fontsize=14)
    fig.savefig(OUT / "study_full_curves.png", dpi=150)
    plt.close(fig)


def summary(st):
    """Top row: one statistic per panel, lambda on the x axis, folds side by side (never on top of each other).
    Bottom row: precision against recall, one panel per fold on its own scale, lambdas joined in order."""
    fig, ax = plt.subplots(2, 3, figsize=(24, 13), layout="constrained")
    off = dict(zip(P.FOLDS, (-0.18, 0.0, 0.18)))
    tops = (("late", "late Dice (mean over the last quarter); bar: mean of the folds", False),
            ("fp_images", "false-positive normal images, mean over the last quarter", False),
            ("fp_pixels", "false-positive pixels per check, mean over the last quarter (log scale)", True))
    for a, (key, title, log) in zip(ax[0], tops):
        for i, lam in enumerate(P.LAMBDAS):
            v = [st[(f, lam)][key] for f in P.FOLDS]
            for f, y in zip(P.FOLDS, v):
                a.plot(i + off[f], y, MARKER[f], color=COLOR[lam], ms=11, mec="k")
            if key == "late":
                a.plot([i - 0.3, i + 0.3], [np.mean(v)] * 2, color=COLOR[lam], lw=2.5)
                a.annotate(f"{np.mean(v):.4f}", (i, np.mean(v)), xytext=(0, 7), textcoords="offset points",
                           ha="center", fontsize=10)
        a.set_xticks(range(len(P.LAMBDAS)))
        a.set_xticklabels([f"lambda {lam:g}" for lam in P.LAMBDAS])
        a.set_xlim(-0.5, len(P.LAMBDAS) - 0.5)
        a.set_title(title, fontsize=11)
        a.grid(alpha=0.3)
        if log:
            a.set_yscale("log")
    fold_handles = [Line2D([], [], ls="", marker=MARKER[f], color="lightgrey", mec="k", ms=10, label=f"fold {f}")
                    for f in P.FOLDS]
    ax[0, 0].legend(handles=fold_handles, fontsize=10, loc="lower right")

    for a, f in zip(ax[1], P.FOLDS):
        lam_handles = [Line2D([], [], ls="", marker=MARKER[f], color=COLOR[lam], mec="k", ms=10, label=f"lambda {lam:g}")
                       for lam in P.LAMBDAS]
        r = [st[(f, lam)]["recall"] for lam in P.LAMBDAS]
        p = [st[(f, lam)]["precision"] for lam in P.LAMBDAS]
        a.plot(r, p, color="grey", lw=1, zorder=1)
        for k in range(len(r) - 1):
            a.annotate("", (r[k + 1], p[k + 1]), (r[k], p[k]),
                       arrowprops=dict(arrowstyle="->", color="grey", lw=1, shrinkA=9, shrinkB=9), zorder=1)
        for lam, x, y in zip(P.LAMBDAS, r, p):
            a.plot(x, y, MARKER[f], color=COLOR[lam], ms=13, mec="k", zorder=2)
        pad_x, pad_y = 0.15 * (max(r) - min(r)) + 0.005, 0.15 * (max(p) - min(p)) + 0.005
        a.set_xlim(min(r) - pad_x, max(r) + pad_x)
        a.set_ylim(min(p) - pad_y, max(p) + pad_y)
        a.set(xlabel="pixel recall, last quarter", ylabel="pixel precision, last quarter",
              title=f"fold {f}: precision against recall (arrows: lambda 0 to 0.5 to 1 to 2; own scale)")
        a.grid(alpha=0.3)
        a.legend(handles=lam_handles, fontsize=10, loc="best")
    fig.suptitle("Lambda study, last-quarter statistics (validation only, seed 0)", fontsize=14)
    fig.savefig(OUT / "study_full_summary.png", dpi=150)
    plt.close(fig)


def main():
    store = P.Store(OUT)
    runs = P.plan_runs()
    missing = [r.name for r in runs if not store.done(r)]
    if missing:
        print(f"stage 1 is not complete: {len(missing)} runs missing")
        return 1
    st = {(r.fold, r.lam): stats(store.load(r)) for r in runs}
    (OUT / "study_analysis.json").write_text(json.dumps({f"fold{f}_lam{lam:g}": v for (f, lam), v in st.items()}, indent=1))
    curves(store)
    summary(st)
    print(f"saved {OUT / 'study_analysis.json'}, {OUT / 'study_full_curves.png'} and {OUT / 'study_full_summary.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
