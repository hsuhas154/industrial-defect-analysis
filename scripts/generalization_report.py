#!/usr/bin/env python3
"""Figures for the generalization study after its one-time test evaluation (reads files; no training, no decisions).

Writes to experiments/logs/generalization/test/figures/ (never downscaled):
  gen_init_test.png       starting weights: test balanced error and AP per seed, errors per class; probes
  gen_cv_test.png         cross-validation fold models on test, 256 against 512 px, per class (post hoc)

Usage:
    python scripts/generalization_report.py
    python scripts/generalization_report.py --dir DIR    # the outputs of a dry run (generalization_test_eval.py --dry-out)
"""

import _bootstrap  # noqa: F401

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path("experiments/logs/generalization")
DPI = 150
AP_CAP = 1 - 1e-4          # a logit axis cannot show AP = 1; such points sit at the top edge and are named in the title
BER_FLOOR = 1e-4           # a log axis cannot show BER = 0; such points sit at the floor and are named in the title
INIT_COL = {"random": "#555555", "imagenet": "#0072B2", "neu": "#E69F00"}
INIT_LABEL = {"random": "random weights", "imagenet": "ImageNet weights (Phase 4-3)", "neu": "NEU weights (ImageNet then NEU)"}
MARKERS = ["o", "s", "^", "D", "v"]


def empty_note(ax, what):
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 1])
    ax.text(0.5, 0.5, what, transform=ax.transAxes, ha="center", va="center", fontsize=14)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "test", help="folder with test_results.json")
    a = ap.parse_args()
    res = json.loads((a.dir / "test_results.json").read_text())
    FIG = a.dir / "figures"
    FIG.mkdir(parents=True, exist_ok=True)
    split = "validation (DRY RUN)" if "DRY RUN" in res.get("evaluated", "") else "test"
    n_ber0 = n_ap1 = 0
    inits = [i for i in ("random", "imagenet", "neu") if i in res["inits"]]
    classes = list(range(1, 11))

    fig, ax = plt.subplots(2, 2, figsize=(22, 14), layout="constrained")
    for j, init in enumerate(inits):
        r = res["inits"][init]
        t = f"{r['thresholds']['final_state']:g}"
        for i, s in enumerate(r["seeds"]):
            x = j + (i - 2) * 0.08
            kw = dict(color=INIT_COL[init], marker=MARKERS[i % 5], s=70, zorder=3)
            b05, bt, apv = s["primary"]["at"]["0.5"]["ber"], s["primary"]["at"][t]["ber"], s["primary"]["ap"]
            n_ber0 += (b05 == 0) + (bt == 0)
            n_ap1 += apv >= AP_CAP
            ax[0, 0].scatter(x, max(b05, BER_FLOOR), **kw)
            ax[0, 0].scatter(x, max(bt, BER_FLOOR), facecolor="none", edgecolor=INIT_COL[init],   # larger, so it
                             marker=MARKERS[i % 5], s=220, lw=1.5, zorder=4)                     # rings an equal filled one
            ax[0, 1].scatter(x, min(apv, AP_CAP), **kw)
        m = res["summary"][init]
        ax[0, 0].hlines(max(m["ber_0.5"][0], BER_FLOOR), j - 0.3, j + 0.3, color=INIT_COL[init], lw=2)
        ax[0, 1].hlines(min(m["ap"][0], AP_CAP), j - 0.3, j + 0.3, color=INIT_COL[init], lw=2)
        w = 0.8 / len(inits)
        miss = [np.mean([s["primary"]["per_class"]["0.5"][str(c)]["missed"] for s in r["seeds"]]) for c in classes]
        ax[1, 0].bar(np.arange(10) + (j - (len(inits) - 1) / 2) * w, miss, w, color=INIT_COL[init],
                     label=f"{INIT_LABEL[init]}, {r['epochs']} epochs")
    for k in (0, 1):
        ax[0, k].set_xticks(range(len(inits)))
        ax[0, k].set_xticklabels([f"{INIT_LABEL[i]}\n{res['inits'][i]['epochs']} epochs" for i in inits], fontsize=10)
        ax[0, k].grid(alpha=0.3, axis="y")
    from matplotlib.lines import Line2D
    nseed = max(len(res["inits"][i]["seeds"]) for i in inits)
    seed_h = [Line2D([], [], ls="none", marker=MARKERS[i % 5], color="0.35", ms=9, label=f"seed {i}") for i in range(nseed)]
    ax[0, 0].legend(handles=seed_h + [Line2D([], [], ls="none", marker="o", color="0.35", ms=9, label="at 0.5"),
                                      Line2D([], [], ls="none", marker="o", mfc="none", mec="0.35", ms=14,
                                             label="at the validation threshold")],
                    fontsize=10, loc="best", ncol=2)
    ax[0, 1].legend(handles=seed_h, fontsize=10, loc="best")
    ax[0, 0].set(yscale="log", ylabel="balanced error rate (log scale)",
                 title=f"{split} balanced error per seed: filled at 0.5, open at the validation threshold; bar = mean at 0.5"
                       + (f"\n({n_ber0} points with BER 0 drawn at {BER_FLOOR:g})" if n_ber0 else ""))
    ax[0, 1].set(yscale="logit", ylabel="average precision (logit scale)", title=f"{split} average precision per seed"
                 + (f"\n({n_ap1} seeds with AP 1 drawn at the top edge)" if n_ap1 else ""))
    d = res["inits"][inits[0]]["seeds"][0]["primary"]["per_class"]["0.5"]
    ax[1, 0].set_xticks(range(10))
    ax[1, 0].set_xticklabels([f"{c}\n{d[str(c)]['defective']} / {d[str(c)]['images']}" for c in classes], fontsize=10)
    ax[1, 0].set(ylabel="missed (mean of 5 seeds)",
                 xlabel=f"DAGM class (defective / all {split} images)",
                 title=f"defective {split} images missed per class (final weights, 0.5)")
    ax[1, 0].grid(alpha=0.3, axis="y")
    ax[1, 0].legend(fontsize=10, loc="upper left")
    pr = res["probes"]
    names = [i for i in ("random", "imagenet", "neu") if i in pr]
    x = np.arange(len(names))
    ax[1, 1].bar(x - 0.2, [pr[i]["report"]["ap"] for i in names], 0.4, color=[INIT_COL[i] for i in names])
    ax[1, 1].bar(x + 0.2, [pr[i]["report"]["auroc"] for i in names], 0.4, color=[INIT_COL[i] for i in names], alpha=0.45,
                 hatch="//", edgecolor="white")
    for xi, i in zip(x, names):
        ax[1, 1].text(xi - 0.2, pr[i]["report"]["ap"] + 0.01, f"{pr[i]['report']['ap']:.3f}", ha="center", fontsize=10)
        ax[1, 1].text(xi + 0.2, pr[i]["report"]["auroc"] + 0.01, f"{pr[i]['report']['auroc']:.3f}", ha="center", fontsize=10)
    prior = pr[names[0]]["report"]["defective"] / pr[names[0]]["report"]["n"]
    ax[1, 1].axhline(prior, color="k", ls=":", lw=1)
    ax[1, 1].axhline(0.5, color="k", ls="--", lw=1)
    from matplotlib.patches import Patch
    ax[1, 1].legend(handles=[Patch(facecolor="0.35", label="average precision (left bar)"),
                             Patch(facecolor="0.35", alpha=0.45, hatch="//", edgecolor="white", label="ROC-AUC (right bar)"),
                             Line2D([], [], color="k", ls=":", lw=1, label=f"AP of a random ranking ({prior:.3f})"),
                             Line2D([], [], color="k", ls="--", lw=1, label="ROC-AUC of a random ranking (0.5)")],
                    fontsize=10, loc="upper left")
    ax[1, 1].set_xticks(x)
    ax[1, 1].set_xticklabels([INIT_LABEL[i] for i in names], fontsize=10)
    ax[1, 1].set(ylim=(0, 1.05), title=f"linear probes on frozen features (no fine-tuning), {split}; bar colour = weights")
    ax[1, 1].grid(alpha=0.3, axis="y")
    n, nd = pr[names[0]]["report"]["n"], pr[names[0]]["report"]["defective"]
    fig.suptitle(f"DAGM: ResNet-18 from {len(inits)} starting weights, {split} ({n:,} images, {nd:,} defective)",
                 fontsize=14)
    fig.savefig(FIG / "gen_init_test.png", dpi=DPI)
    plt.close(fig)

    col = {"256": "#0072B2", "512": "#E69F00"}
    fig, ax = plt.subplots(1, 2, figsize=(24, 8), layout="constrained")
    for j, size in enumerate(("256", "512")):
        rows = res["cv"][size]
        w = 0.38
        miss = np.array([[r["report"]["per_class"]["0.5"][str(c)]["missed"] for c in classes] for r in rows], float)
        fa = np.array([[r["report"]["per_class"]["0.5"][str(c)]["false_alarms"] for c in classes] for r in rows], float)
        xs = np.arange(10) + (j - 0.5) * w
        lab = f"{size} px ({len(rows)} fold models: mean, min to max)"
        for a_, v in ((ax[0], miss), (ax[1], fa)):
            a_.bar(xs, v.mean(0), w, color=col[size], label=lab)
            a_.errorbar(xs, v.mean(0), yerr=[v.mean(0) - v.min(0), v.max(0) - v.mean(0)], fmt="none", ecolor="k",
                        capsize=3, lw=1)
    d = res["cv"]["256"][0]["report"]["per_class"]["0.5"]
    for a_, t in ((ax[0], f"defective {split} images missed per class"), (ax[1], f"normal {split} images flagged per class")):
        a_.set_xticks(range(10))
        a_.set_xticklabels([f"{c}\n{d[str(c)]['defective']} / {d[str(c)]['images']}" for c in classes], fontsize=10)
        a_.set(title=t + " (threshold 0.5)", xlabel=f"DAGM class (defective / all {split} images)")
        a_.grid(alpha=0.3, axis="y")
    nfa = sum(r["report"]["at"]["0.5"]["fp"] for size in ("256", "512") for r in res["cv"][size])
    nn_each = sum(v["images"] - v["defective"] for v in d.values())
    tot = {z: sum(r["report"]["at"]["0.5"]["fp"] for r in res["cv"][z]) for z in ("256", "512")}
    if nfa:
        ax[1].set_ylim(0, ax[1].get_ylim()[1] * 1.2)    # headroom above the whiskers for the note
        ax[1].text(0.5, 0.95, f"total over the fold models: 256 px {tot['256']}, 512 px {tot['512']} "
                              f"(each model sees {nn_each:,} normal {split} images)",
                   transform=ax[1].transAxes, ha="center", fontsize=12,
                   bbox=dict(boxstyle="round", facecolor="white", edgecolor="0.7"))
    if nfa == 0:                                        # nothing to draw: say so instead of an empty axis
        nn = sum(v["images"] - v["defective"] for v in d.values())
        empty_note(ax[1], f"no normal image flagged by any of the {sum(len(res['cv'][z]) for z in ('256', '512'))} "
                          f"fold models\n(0 of {nn:,} normal {split} images each)")
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=11, frameon=False)
    fig.suptitle(f"DAGM input size on {split}, checked after the fact (the hypothesis came from Phase 4-3 test errors)",
                 fontsize=14)
    fig.savefig(FIG / "gen_cv_test.png", dpi=DPI)
    plt.close(fig)
    print(f"saved figures in {FIG}")


if __name__ == "__main__":
    main()
