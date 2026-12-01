#!/usr/bin/env python3
"""Figures for DAGM detection after the one-time test evaluation (reads files; no training, no decisions).

Writes to experiments/logs/dagm/test/figures/ (never downscaled):
  dagm_test_summary.png    per seed: validation against test balanced error and AP; test errors at both
                           thresholds and of the secondary checkpoint
  dagm_roc_pr.png          ROC (also zoomed on the CNN seeds) and precision-recall on test; classical models too
  dagm_per_class.png       missed defective and falsely flagged normal test images per DAGM class
  dagm_errors_<model>.png  the test images that the median seed of each CNN gets wrong (native resolution)

Usage:
    python scripts/dagm_report.py
"""

import _bootstrap  # noqa: F401

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from idefect.config import load_config  # noqa: E402
from idefect.data.dagm import load_dagm  # noqa: E402
from idefect.data.dagm_cls import split_samples  # noqa: E402
from idefect.training import dagm_protocol as P  # noqa: E402

ROOT = Path("experiments/logs/dagm")
FIG = ROOT / "test" / "figures"
DPI = 150
COLORS = {"custom_cnn": "tab:blue", "resnet18_imagenet_full": "tab:red", "logreg": "tab:green",
          "svm": "tab:olive", "random_forest": "tab:brown"}
SEED_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#555555"]   # colour-blind safe, one per seed
MARKERS = ["o", "s", "^", "D", "v"]


def main():
    res = json.loads((ROOT / "test" / "test_results.json").read_text())
    z = np.load(ROOT / "test" / "test_probs.npz")
    y, cls = z["y"], z["cls"]
    main_store = P.Store(ROOT / "main")
    FIG.mkdir(parents=True, exist_ok=True)
    models = list(res["models"])

    # ---- validation against test, per seed; test errors of the primary model at both thresholds and the secondary
    fig, ax = plt.subplots(1, 3, figsize=(24, 7.5), layout="constrained")
    for j, m in enumerate(models):
        r = res["models"][m]
        t_pri = f"{r['thresholds']['final_state']:g}"
        for i, row in enumerate(r["seeds"]):
            arch, fine = ("custom_cnn", "full") if m == "custom_cnn" else ("resnet18_imagenet", "full")
            st = P.final_stats(main_store.load(P.Run("main", arch, fine, r["size"], row["seed"])))
            kw = dict(color=SEED_COLORS[i % 5], marker=MARKERS[i % 5], ms=7, lw=1.8,
                      label=f"seed {row['seed']}" if j == 0 else None)
            for k, (key, vt) in enumerate((("ber", row["primary"]["at"]["0.5"]["ber"]), ("ap", row["primary"]["ap"]))):
                ax[k].plot([j * 3, j * 3 + 1], [st[key], vt], **kw)
            errs = [row["primary"]["at"]["0.5"]["errors"], row["primary"]["at"][t_pri]["errors"],
                    row["secondary"]["at"]["0.5"]["errors"]]
            ax[2].bar(j * 4 + np.arange(3) + (i - 2) * 0.16, errs, 0.16, color=SEED_COLORS[i % 5])
            for x, e in zip(j * 4 + np.arange(3) + (i - 2) * 0.16, errs):
                ax[2].text(x, e + 0.3, str(e), ha="center", va="bottom", fontsize=8)
        ax[2].set_xticks(j * 4 + np.arange(3))
        ax[2].set_xticklabels(["final weights\nthreshold 0.5", f"final weights\nthreshold {t_pri} (from validation)",
                               "lowest-validation-BER\ncheckpoint, threshold 0.5"], fontsize=10)
    for k, t in enumerate(("balanced error rate at 0.5 (final weights)", "average precision (final weights)")):
        ax[k].set_xticks([x for j in range(len(models)) for x in (j * 3, j * 3 + 1)])
        ax[k].set_xticklabels([f"{m}\n{part}" for m in models for part in ("validation (1,610 images)",
                                                                             "test (8,050 images)")], fontsize=10)
        ax[k].set_xlim(-0.4, 3 * len(models) - 1.6)
        ax[k].set_title(t)
        ax[k].grid(alpha=0.3)
    ax[2].set(title=f"wrong test images (of {len(y):,}) per seed", ylabel="errors")
    ax[2].grid(alpha=0.3, axis="y")
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), fontsize=11, frameon=False,
               title="one colour per seed, the same in all three panels (lines and bars)", title_fontsize=11)
    fig.suptitle("DAGM detection: validation against test, and the test errors of each seed", fontsize=14)
    fig.savefig(FIG / "dagm_test_summary.png", dpi=DPI)
    plt.close(fig)

    # ---- ROC and PR on test (middle panel: the CNN seeds, zoomed)
    fig, ax = plt.subplots(1, 3, figsize=(27, 8.5), layout="constrained")
    for m in models:
        for i, row in enumerate(res["models"][m]["seeds"]):
            p = z[f"main_{m}_{res['models'][m]['size']}px_seed{row['seed']}_primary"]
            fpr, tpr, _ = roc_curve(y, p)
            pr, rc, _ = precision_recall_curve(y, p)
            lab = f"{m} (5 seeds)" if i == 0 else None
            ax[0].plot(fpr, tpr, color=COLORS[m], lw=1, alpha=0.8, label=lab)
            ax[2].plot(rc, pr, color=COLORS[m], lw=1, alpha=0.8, label=lab)
            if len(models) == 1:
                ax[1].plot(fpr, tpr, color=SEED_COLORS[i % 5], lw=1.6, label=f"seed {row['seed']}")
    for name in res["classical"]:
        p = z[f"classical_{name}"]
        fpr, tpr, _ = roc_curve(y, p)
        pr, rc, _ = precision_recall_curve(y, p)
        ax[0].plot(fpr, tpr, color=COLORS[name], lw=1.5, ls="--", label=f"LBP + GLCM + {name}")
        ax[2].plot(rc, pr, color=COLORS[name], lw=1.5, ls="--", label=f"LBP + GLCM + {name}")
    ax[0].set(xscale="log", xlim=(1e-4, 1), xlabel="false-positive rate (normal images flagged, log scale)",
              ylabel="true-positive rate (defective images found)", title="ROC on test")
    ax[1].set(xscale="log", xlim=(1e-4, 1), ylim=(0.95, 1.002), xlabel="false-positive rate (log scale)",
              ylabel="true-positive rate", title=f"ROC on test, {models[0]} seeds only (zoom: 0.95 to 1)")
    ax[2].set(xlabel="recall (defective images found)", ylabel="precision", title="precision-recall on test")
    for a in ax:
        a.grid(alpha=0.3)
    ax[1].legend(fontsize=10, loc="lower right")
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), fontsize=11, frameon=False)
    fig.suptitle(f"DAGM detection on the official Test side ({len(y):,} images, {int(y.sum()):,} defective)", fontsize=14)
    fig.savefig(FIG / "dagm_roc_pr.png", dpi=DPI)
    plt.close(fig)

    # ---- per class
    classes = sorted(np.unique(cls))
    fig, ax = plt.subplots(1, 2, figsize=(24, 8), layout="constrained")
    w = 0.8 / (len(models) + len(res["classical"]))
    entries = [(m, [s["primary"]["per_class"]["0.5"] for s in res["models"][m]["seeds"]]) for m in models] + \
              [(n, [res["classical"][n]["report"]["per_class"]["0.5"]]) for n in res["classical"]]
    for i, (name, pcs) in enumerate(entries):
        for k, key in enumerate(("missed", "false_alarms")):
            vals = [np.mean([pc[str(c)][key] for pc in pcs]) for c in classes]
            ax[k].bar(np.arange(len(classes)) + (i - (len(entries) - 1) / 2) * w, vals, w, color=COLORS[name],
                      label=name + (" (mean of 5 seeds)" if name in models else " (LBP + GLCM)"))
    d = res["models"][models[0]]["seeds"][0]["primary"]["per_class"]["0.5"]
    for k, t in enumerate(("defective test images missed, per class", "normal test images flagged, per class")):
        ax[k].set_xticks(range(len(classes)))
        ax[k].set_xticklabels([f"{c}\n{d[str(c)]['defective']} / {d[str(c)]['images']}" for c in classes], fontsize=10)
        ax[k].set_xlabel("DAGM class (defective / all test images)")
        ax[k].set_yscale("symlog", linthresh=1)
        ax[k].set_title(t + " (threshold 0.5, log scale)")
        ax[k].grid(alpha=0.3, axis="y")
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), fontsize=11, frameon=False)
    fig.suptitle("DAGM detection: errors per class on test", fontsize=13)
    fig.savefig(FIG / "dagm_per_class.png", dpi=DPI)
    plt.close(fig)

    # ---- errors of the median seed of each CNN (native 512 px panels)
    cfg = load_config("configs/neu_baseline.yaml")
    test = split_samples(load_dagm(cfg.dagm.root, cfg.dagm.classes), "data/splits/dagm_split.json")["test"]
    for m in models:
        rows = res["models"][m]["seeds"]
        bers = [s["primary"]["at"]["0.5"]["ber"] for s in rows]
        seed = rows[int(np.argsort(bers)[len(bers) // 2])]["seed"]
        p = z[f"main_{m}_{res['models'][m]['size']}px_seed{seed}_primary"]
        wrong = np.nonzero((p > 0.5) != y.astype(bool))[0]
        wrong = wrong[np.argsort(-np.abs(p[wrong] - 0.5))][:24]
        if len(wrong) == 0:
            continue
        cols = min(6, len(wrong))
        rows_n = int(np.ceil(len(wrong) / cols))
        side = 512 / DPI * 1.1
        fig, axes = plt.subplots(rows_n, cols, figsize=(cols * side, rows_n * (side + 0.5)), squeeze=False,
                                 layout="constrained")
        for ax_, i in zip(axes.ravel(), wrong):
            s = test[i]
            img = cv2.imread(s.image, cv2.IMREAD_GRAYSCALE)
            ax_.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            if s.label:
                lab = cv2.imread(s.label, cv2.IMREAD_GRAYSCALE) > 0
                ax_.contour(lab, levels=[0.5], colors="lime", linewidths=1)
            kind = "missed defect" if y[i] else "false alarm"
            ax_.set_title(f"{s.id}\n{kind}, p(defective) = {p[i]:.3f}", fontsize=8)
            ax_.axis("off")
        for ax_ in axes.ravel()[len(wrong):]:
            ax_.axis("off")
        fig.suptitle(f"{m}, seed {seed} (median test BER): the {len(wrong)} most confident test errors "
                     f"(green: weak defect label)", fontsize=12)
        fig.savefig(FIG / f"dagm_errors_{m}.png", dpi=DPI)
        plt.close(fig)
    print(f"saved figures in {FIG}")


if __name__ == "__main__":
    main()
