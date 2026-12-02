#!/usr/bin/env python3
"""Input-size cross-validation (Phase 4-4): out-of-fold predictions, the pre-stated McNemar test, figures.

Reads the finished cv runs (scripts/generalization_runs.py cv). For every run
the final weights predict the run's held-out fold again (eager, deterministic)
and must reproduce the last logged validation numbers exactly. Every Train-side
image then has one out-of-fold probability per seed and size.

Hypothesis (generalization_protocol.py, stated before the runs): at 512 px fewer
defective images of classes 5 and 8 are missed. Exact two-sided McNemar test per
seed on those images; supported only if 512 px misses fewer in both seeds with
p < 0.05 in both. Also: every class, false alarms, BER and AP, all images, and
the label area of the defects that one size finds and the other misses.

Test images are never loaded here. Works on the seeds whose ten runs are all
finished (the verdict needs both seeds).

Writes experiments/logs/generalization/cv/{analysis.json, oof.npz, cv_per_class.png, cv_paired.png}.

Usage:
    python scripts/generalization_cv_report.py
    python scripts/generalization_cv_report.py --figures-only    # redraw from the saved analysis.json and oof.npz
"""

import _bootstrap  # noqa: F401

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from idefect.config import load_config
from idefect.data.dagm import load_dagm
from idefect.data.dagm_cls import load_set, split_samples, subset
from idefect.evaluation import detection as D
from idefect.training import dagm_protocol as DP
from idefect.training import generalization_protocol as G
from idefect.training.train_dagm import DagmTrainConfig, build_model, predict

ROOT = Path("experiments/logs/generalization/cv")


def load_net(store, run, dev):
    ck = torch.load(store.pt(run), map_location=dev)
    m = build_model(DagmTrainConfig(**ck["config"]), pretrained=False).to(dev).to(memory_format=torch.channels_last)
    m.load_state_dict(ck["final_state"])
    return m.eval()


def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda")
    store = DP.Store(ROOT)
    runs = G.cv_runs()
    seeds = [s for s in G.CV_SEEDS if all(store.done(r) for r in runs if r.seed == s)]
    if not seeds:
        print("STOP: no seed has all ten cv runs finished")
        return 2
    cfg = load_config("configs/neu_baseline.yaml")
    samples = load_dagm(cfg.dagm.root, cfg.dagm.classes)
    parts = split_samples(samples, "data/splits/dagm_split.json")
    pool = sorted(parts["train"] + parts["val"], key=lambda s: (s.cls, s.split, s.name))
    fold = G.fold_of(pool, G.cv_fold_file(samples))
    y = np.array([int(s.defective) for s in pool])
    cls = np.array([s.cls for s in pool])
    oof = {}
    for size in G.CV_SIZES:
        full = load_set(pool, size)
        for seed in seeds:
            p = np.full(len(pool), np.nan)
            for k in range(G.CV_K):
                run = G.GRun("cv", "imagenet", size, G.PRETRAINED_EPOCHS, seed, k)
                held = subset(full, fold == k)
                net = load_net(store, run, dev)
                pk = predict(net, held, dev, 64)
                del net
                torch.cuda.empty_cache()
                last = store.load(run)["curve"][-1]
                now = {**D.threshold_free(pk, held.y), **D.at_threshold(pk, held.y, 0.5)}
                bad = [f"{key}: logged {last[key]!r}, now {now[key]!r}" for key in ("ap", "auroc", "ber", "errors", "fn", "fp")
                       if last[key] != now[key]]
                if bad:
                    print(f"STOP: {run.name} does not reproduce its last logged validation: {bad}")
                    return 3
                p[fold == k] = pk
            oof[(size, seed)] = p
            print(f"{size} px seed {seed}: out-of-fold predictions reproduce the logged values of all {G.CV_K} folds",
                  flush=True)
        del full

    area = np.full(len(pool), np.nan)
    for i, s in enumerate(pool):
        if s.defective:
            area[i] = (cv2.imread(s.label, cv2.IMREAD_GRAYSCALE) > 0).mean()

    hyp = np.isin(cls, G.HYPOTHESIS_CLASSES) & (y == 1)
    res = {"seeds": seeds, "n": int(len(pool)), "defective": int(y.sum()), "hypothesis_images": int(hyp.sum()),
           "per_seed": {}}
    for seed in seeds:
        p256, p512 = oof[(256, seed)], oof[(512, seed)]
        w256, w512 = (p256 > 0.5) != (y == 1), (p512 > 0.5) != (y == 1)
        r = {"hypothesis": G.paired_misses(w256[hyp], w512[hyp]),        # a = 256 px, b = 512 px
             "all_images": G.paired_misses(w256, w512),
             "defective": G.paired_misses(w256[y == 1], w512[y == 1]),
             "normal": G.paired_misses(w256[y == 0], w512[y == 0])}
        for size, p in ((256, p256), (512, p512)):
            r[str(size)] = {**D.report(p, y, cls, (0.5,)),
                            "fold_ap": [float(D.threshold_free(p[fold == k], y[fold == k])["ap"]) for k in range(G.CV_K)]}
        only256 = w256 & ~w512 & (y == 1)
        only512 = w512 & ~w256 & (y == 1)
        both = w256 & w512 & (y == 1)
        found = ~w256 & ~w512 & (y == 1)
        r["label_area_median"] = {k: (float(np.nanmedian(area[m])) if m.any() else None) for k, m in
                                  (("missed_only_at_256", only256), ("missed_only_at_512", only512),
                                   ("missed_at_both", both), ("found_at_both", found))}
        res["per_seed"][str(seed)] = r
        h = r["hypothesis"]
        print(f"seed {seed}: classes 5 and 8, {h['n']} defective images: missed at 256 px {h['wrong_a']}, at 512 px "
              f"{h['wrong_b']} (only at 256: {h['only_a']}, only at 512: {h['only_b']}), exact McNemar p = {h['p']:.4g}")
        al = r["all_images"]
        print(f"         all {al['n']} images: wrong at 256 px {al['wrong_a']}, at 512 px {al['wrong_b']} "
              f"(p = {al['p']:.4g}); BER {r['256']['at']['0.5']['ber']:.4f} -> {r['512']['at']['0.5']['ber']:.4f}, "
              f"AP {r['256']['ap']:.4f} -> {r['512']['ap']:.4f}; false alarms {r['256']['at']['0.5']['fp']} -> "
              f"{r['512']['at']['0.5']['fp']}")
    if len(seeds) == len(G.CV_SEEDS):
        hs = [res["per_seed"][str(s)]["hypothesis"] for s in seeds]
        ok = all(h["wrong_b"] < h["wrong_a"] and h["p"] < G.ALPHA for h in hs)
        res["verdict"] = ("SUPPORTED: 512 px misses fewer defective images of classes 5 and 8 in both seeds, p < 0.05"
                          if ok else "NOT SUPPORTED by the pre-stated test (needs fewer misses at 512 px and p < 0.05 "
                                     "in both seeds)")
    else:
        res["verdict"] = f"incomplete: seeds {seeds} only; the verdict needs seeds {list(G.CV_SEEDS)}"
    print(f"\nHYPOTHESIS: {res['verdict']}")
    (ROOT / "analysis.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(ROOT / "oof.npz", y=y, cls=cls, fold=fold, area=area,
                        ids=np.array([s.id for s in pool]), **{f"p{size}_seed{seed}": p for (size, seed), p in oof.items()})
    print(f"saved {ROOT / 'analysis.json'} and {ROOT / 'oof.npz'}")
    return figures_from_saved()


def figures_from_saved():
    """Draw the figures from the saved analysis.json and oof.npz, so they show exactly what is on disk."""
    res = json.loads((ROOT / "analysis.json").read_text())
    z = np.load(ROOT / "oof.npz")
    seeds = res["seeds"]
    oof = {(size, seed): z[f"p{size}_seed{seed}"] for size in G.CV_SIZES for seed in seeds}
    figures(res, oof, z["y"], z["cls"], z["area"], seeds)
    print(f"saved {ROOT / 'cv_per_class.png'} and {ROOT / 'cv_paired.png'}")
    return 0


def figures(res, oof, y, cls, area, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {256: "#0072B2", 512: "#E69F00"}
    classes = list(range(1, 11))
    fig, ax = plt.subplots(1, 2, figsize=(24, 8), layout="constrained")
    w = 0.8 / (2 * len(seeds))
    for j, (size, seed) in enumerate([(sz, sd) for sd in seeds for sz in G.CV_SIZES]):
        pc = res["per_seed"][str(seed)][str(size)]["per_class"]["0.5"]
        x = np.arange(10) + (j - (2 * len(seeds) - 1) / 2) * w
        kw = dict(color=col[size], alpha=1.0 if seed == seeds[0] else 0.55, hatch=None if seed == seeds[0] else "//",
                  edgecolor="white", label=f"{size} px, seed {seed}")
        ax[0].bar(x, [pc[str(c)]["missed"] / pc[str(c)]["defective"] * 100 for c in classes], w, **kw)
        ax[1].bar(x, [pc[str(c)]["false_alarms"] for c in classes], w, **kw)
    fa = [res["per_seed"][str(sd)][str(sz)]["at"]["0.5"]["fp"] for sd in seeds for sz in G.CV_SIZES]
    if max(fa) == 0:                                    # nothing to draw: say so instead of an empty axis
        ax[1].set_ylim(0, 1)
        ax[1].set_yticks([0, 1])
        ax[1].text(0.5, 0.5, f"no normal image flagged at either size in any seed\n(0 of {res['n'] - res['defective']:,} "
                   "normal Train-side images)", transform=ax[1].transAxes, ha="center", va="center", fontsize=14)
    d = res["per_seed"][str(seeds[0])]["256"]["per_class"]["0.5"]
    for a, t, yl in ((ax[0], "defective Train-side images missed, out of fold (percent of the class's defective)",
                      "missed (%)"),
                     (ax[1], "normal Train-side images flagged, out of fold (count)", "false alarms")):
        a.set_xticks(range(10))
        a.set_xticklabels([f"{c}\n{d[str(c)]['defective']} / {d[str(c)]['images']}" for c in classes], fontsize=10)
        a.set(title=t, ylabel=yl, xlabel="DAGM class (defective / all Train-side images)")
        a.grid(alpha=0.3, axis="y")
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), fontsize=11, frameon=False)
    fig.suptitle("DAGM input size, 5-fold cross-validation of the Train side (threshold 0.5, final weights)", fontsize=14)
    fig.savefig(ROOT / "cv_per_class.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, len(seeds) + 1, figsize=(9 * (len(seeds) + 1), 8.5), layout="constrained", squeeze=False)
    ax = ax[0]
    hyp = np.isin(cls, G.HYPOTHESIS_CLASSES) & (y == 1)
    for i, seed in enumerate(seeds):
        p256, p512 = oof[(256, seed)], oof[(512, seed)]
        for c, mk, colr in ((5, "o", "#CC79A7"), (8, "s", "#009E73")):
            m = hyp & (cls == c)
            ax[i].scatter(np.clip(p256[m], 1e-4, 1), np.clip(p512[m], 1e-4, 1), s=22, marker=mk, color=colr, alpha=0.7,
                          label=f"class {c} defective ({int(m.sum())})")
        ax[i].axvline(0.5, color="k", lw=0.8, ls="--")
        ax[i].axhline(0.5, color="k", lw=0.8, ls="--")
        m256, m512 = p256[hyp] <= 0.5, p512[hyp] <= 0.5
        ax[i].text(0.06, 0.40, f"classes 5 and 8, {int(hyp.sum())} defective images (dashed lines: threshold 0.5)\n"
                   f"found at both sizes: {int((~m256 & ~m512).sum())}\n"
                   f"missed only at 256 px (upper left): {int((m256 & ~m512).sum())}\n"
                   f"missed only at 512 px (lower right): {int((~m256 & m512).sum())}\n"
                   f"missed at both (lower left): {int((m256 & m512).sum())}",
                   transform=ax[i].transAxes, fontsize=11, va="center",
                   bbox=dict(boxstyle="round", facecolor="white", edgecolor="0.7"))
        h = res["per_seed"][str(seed)]["hypothesis"]
        ax[i].set(xscale="log", yscale="log", xlim=(8e-5, 1.3), ylim=(8e-5, 1.3), xlabel="p(defective) at 256 px",
                  ylabel="p(defective) at 512 px",
                  title=f"seed {seed}: missed only at 256 px {h['only_a']}, only at 512 px {h['only_b']} "
                        f"(McNemar p = {h['p']:.3g})")
        ax[i].legend(loc="lower right", fontsize=10)
        ax[i].grid(alpha=0.3)
    d = y == 1
    for seed, ls in zip(seeds, ("-", "--")):
        for size in G.CV_SIZES:
            miss = d & (oof[(size, seed)] <= 0.5)
            xs = np.sort(area[miss])
            if len(xs):
                ax[-1].plot(xs * 100, np.arange(1, len(xs) + 1) / len(xs), color=col[size], ls=ls, lw=2,
                            drawstyle="steps-post", label=f"missed at {size} px, seed {seed} ({len(xs)})")
    xs = np.sort(area[d])
    ax[-1].plot(xs * 100, np.arange(1, len(xs) + 1) / len(xs), color="0.5", lw=2, drawstyle="steps-post",
                label=f"all defective ({len(xs)})")
    ax[-1].set(xscale="log", xlabel="label area (percent of the image; the ellipse is larger than the defect)",
               ylabel="cumulative share", title="size of the missed defects (out of fold, every class)")
    ax[-1].legend(fontsize=10, loc="upper left")
    ax[-1].grid(alpha=0.3)
    fig.suptitle("DAGM input size: the same Train-side images at 256 and 512 px (out of fold)", fontsize=14)
    fig.savefig(ROOT / "cv_paired.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    raise SystemExit(figures_from_saved() if "--figures-only" in sys.argv[1:] else main())
