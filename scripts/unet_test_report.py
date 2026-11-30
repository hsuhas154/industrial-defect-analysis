#!/usr/bin/env python3
"""Figure of the KolektorSDD U-Net test result against its validation estimates (reads files only; no GPU).

Inputs: experiments/logs/unet_main/test_results.json, thresholds.json and the run records.
Output: experiments/logs/unet_main/test_summary.png
  left:   per fold and seed, Dice by estimate: validation best check, validation last
          quarter, validation last weights, test primary at 0.5, at the chosen threshold,
          and test secondary (last weights) at 0.5;
  middle: pixel precision against recall per seed on validation and test, at 0.5 and at
          each fold's chosen threshold;
  right:  share of normal images with any predicted defect pixel, validation and test.

Usage:
    python scripts/unet_test_report.py
"""

import _bootstrap  # noqa: F401

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from idefect.evaluation import segmentation as SE  # noqa: E402
from idefect.training import unet_protocol as P  # noqa: E402

OUT = Path("experiments/logs/unet_main")
FOLD_MARK = dict(zip(P.FOLDS, ["o", "s", "^"]))
FOLD_COLOR = dict(zip(P.FOLDS, ["tab:blue", "tab:orange", "tab:green"]))


def main():
    res = json.loads((OUT / "test_results.json").read_text())
    th = json.loads((OUT / "thresholds.json").read_text())
    store = P.Store(OUT)
    grid = th["grid"]
    fig, ax = plt.subplots(1, 3, figsize=(30, 9), layout="constrained")

    labels = ["validation\nbest check (0.5)", "validation\nlast quarter (0.5)", "validation\nlast weights (0.5)",
              "test primary\n(0.5)", "test primary\n(chosen threshold)", "test secondary\n(last weights, 0.5)"]
    off = dict(zip(P.FOLDS, (-0.22, 0.0, 0.22)))
    for f in P.FOLDS:
        r = res["folds"][str(f)]
        tau = r["threshold"]
        vals = [[] for _ in labels]
        for row in r["seeds"]:
            s = row["seed"]
            st = P.run_stats(store.load(P.Run(1 if s == P.SEED_STUDY else 2, res["lambda"], f, s)))
            for k, v in enumerate([st["best_dice"], st["late_dice"], st["final_dice"], row["primary@0.5"]["dice"],
                                   row[f"primary@{tau:g}"]["dice"], row["secondary@0.5"]["dice"]]):
                vals[k].append(v)
        for k, v in enumerate(vals):
            x = k + off[f] + np.linspace(-0.06, 0.06, len(v))
            ax[0].scatter(x, v, marker=FOLD_MARK[f], color=FOLD_COLOR[f], s=45, edgecolors="k", linewidths=0.5, zorder=2)
            ax[0].plot([k + off[f] - 0.09, k + off[f] + 0.09], [np.mean(v)] * 2, color="k", lw=2, zorder=3)
    ax[0].axvspan(2.5, 5.5, color="grey", alpha=0.08)
    ax[0].set_xticks(range(len(labels)))
    ax[0].set_xticklabels(labels, fontsize=10)
    ax[0].set_xlim(-0.5, len(labels) - 0.5)
    ax[0].set_ylabel("pixel Dice")
    ax[0].set_title("Dice by estimate (each point one seed, bar the fold mean; shaded: test)", fontsize=12)
    ax[0].grid(alpha=0.3)
    ax[0].legend(handles=[Line2D([], [], ls="", marker=FOLD_MARK[f], color=FOLD_COLOR[f], mec="k", ms=9,
                                 label=f"fold {f} (threshold {res['folds'][str(f)]['threshold']:g})") for f in P.FOLDS],
                 fontsize=10, loc="lower left")

    for f in P.FOLDS:
        r = res["folds"][str(f)]
        tau = r["threshold"]
        for t, filled in dict.fromkeys(((0.5, True), (tau, tau == 0.5))):     # the chosen threshold, if not 0.5
            k = grid.index(t)
            vp = [SE.metrics(*c[k][:3]) for c in th["folds"][str(f)]["per_seed_counts"]]
            tp = [row[f"primary@{t:g}"] for row in r["seeds"]]
            for pts, ls in ((vp, "validation"), (tp, "test")):
                ax[1].scatter([p["recall"] for p in pts], [p["precision"] for p in pts], marker=FOLD_MARK[f], s=70,
                              facecolors=(FOLD_COLOR[f] if filled else "none"), edgecolors="k" if filled else FOLD_COLOR[f],
                              linewidths=1.5, alpha=0.9 if ls == "test" else 0.45, zorder=2)
                mx, my = np.mean([p["recall"] for p in pts]), np.mean([p["precision"] for p in pts])
                ax[1].plot(mx, my, marker="*" if ls == "test" else "P", color=FOLD_COLOR[f], ms=16, mec="k", zorder=3)
    ax[1].set(xlabel="pixel recall", ylabel="pixel precision",
              title="precision against recall per seed: pale = validation, strong = test; filled = 0.5, hollow = chosen threshold;\n"
                    "plus = validation mean, star = test mean")
    ax[1].grid(alpha=0.3)
    ax[1].legend(handles=[Line2D([], [], ls="", marker=FOLD_MARK[f], color=FOLD_COLOR[f], mec="k", ms=9, label=f"fold {f}")
                          for f in P.FOLDS], fontsize=10, loc="lower left")

    w = 0.2
    for j, f in enumerate(P.FOLDS):
        r = res["folds"][str(f)]
        tau = r["threshold"]
        tv = th["folds"][str(f)]
        k05 = grid.index(0.5)
        val05 = np.mean([c[k05][3] for c in tv["per_seed_counts"]]) / tv["normal_images"]
        test05 = r["summary"]["primary@0.5"]["fp_images"]["mean"] / r["normal_images"]
        bars = [("validation 0.5", val05, 0.45), ("test 0.5", test05, 0.95)]
        if tau != 0.5:
            kt = grid.index(tau)
            bars += [(f"validation {tau:g}", np.mean([c[kt][3] for c in tv["per_seed_counts"]]) / tv["normal_images"], 0.45),
                     (f"test {tau:g}", r["summary"][f"primary@{tau:g}"]["fp_images"]["mean"] / r["normal_images"], 0.95)]
        for i, (lab, v, al) in enumerate(bars):
            x = j + (i - (len(bars) - 1) / 2) * w
            ax[2].bar(x, v, w * 0.9, color=FOLD_COLOR[f], alpha=al, edgecolor="k", hatch="//" if "0.5" not in lab else None)
            ax[2].text(x, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax[2].set_xticks(range(len(P.FOLDS)))
    ax[2].set_xticklabels([f"fold {f}\n({res['folds'][str(f)]['normal_images']} normal test images, "
                           f"{th['folds'][str(f)]['normal_images']} validation)" for f in P.FOLDS])
    ax[2].set_ylabel("share of normal images with any predicted defect pixel (mean over seeds)")
    ax[2].set_title("false alarms on normal images: validation against test", fontsize=12)
    ax[2].legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="grey", alpha=0.45, ec="k", label="validation, 0.5"),
                          plt.Rectangle((0, 0), 1, 1, fc="grey", alpha=0.95, ec="k", label="test, 0.5"),
                          plt.Rectangle((0, 0), 1, 1, fc="grey", alpha=0.45, ec="k", hatch="//",
                                        label="validation, chosen threshold (fold 0: 0.25)"),
                          plt.Rectangle((0, 0), 1, 1, fc="grey", alpha=0.95, ec="k", hatch="//",
                                        label="test, chosen threshold (fold 0: 0.25)")], fontsize=10, loc="upper right")
    ax[2].set_ylim(0, max(0.2, ax[2].get_ylim()[1] * 1.15))
    ax[2].grid(alpha=0.3, axis="y")
    fig.suptitle(f"KolektorSDD U-Net (lambda {res['lambda']:g}, five seeds per fold): test result against validation "
                 f"(test evaluated once, {res['evaluated']})", fontsize=14)
    fig.savefig(OUT / "test_summary.png", dpi=150)
    plt.close(fig)
    print(f"saved {OUT / 'test_summary.png'}")


if __name__ == "__main__":
    main()
