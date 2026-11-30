#!/usr/bin/env python3
"""Test evaluation of the KolektorSDD U-Net: run once, after every decision is fixed on validation.

Requires experiments/logs/unet_main/thresholds.json (written from validation
only by scripts/unet_threshold.py) and refuses to run without it. For every
fold and each of its five seeds (lambda 0):
  primary model (best-validation checkpoint) at 0.5 and at the fold's chosen threshold;
  secondary model (last weights, declared before the study) at 0.5.
Pixel Dice, IoU, precision and recall over each fold's test images (valid
pixels only), false-positive normal images, and image-level detection (an
image counts as flagged when any pixel is predicted defective). Summaries:
mean and standard deviation over seeds per fold, and the mean over folds.

Before loading anything it checks that each fold's test parts are disjoint
from that fold's training and validation parts. The first evaluation is
kept: a later run recomputes and must give identical numbers.

Writes experiments/logs/unet_main/test_results.json (+ per-image counts in test_per_image.npz).

Usage:
    python scripts/unet_test_eval.py
    python scripts/unet_test_eval.py --dry-run   # same code on the validation images; nothing written, test not loaded
"""

import _bootstrap  # noqa: F401

import argparse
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


def summarize(counts, n_def, n_norm):
    tp, fp, fn, fp_img, any_img = (int(x) for x in counts)
    m = SE.metrics(tp, fp, fn)
    flagged_def = any_img - fp_img
    return {**m, "tp_fp_fn": [tp, fp, fn], "fp_images": fp_img, "normal_images": n_norm,
            "defective_images_flagged": flagged_def, "defective_images": n_def,
            "image_sensitivity": flagged_def / n_def if n_def else None,
            "image_specificity": 1 - fp_img / n_norm if n_norm else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    dry = ap.parse_args().dry_run
    part = "val" if dry else "test"
    if dry:
        print("DRY RUN on the validation images: the test images are not loaded and nothing is written")
    th_path = OUT / "thresholds.json"
    if not th_path.exists():
        print("STOP: thresholds.json is missing; run scripts/unet_threshold.py (validation only) first")
        return 2
    th = json.loads(th_path.read_text())
    folds = json.loads(Path("data/splits/kolektorsdd_folds.json").read_text())["folds"]
    for f in P.FOLDS:
        tr, va, te = (set(folds[f][k]) for k in ("train", "val", "test"))
        if te & (tr | va):
            print(f"STOP: fold {f} test parts overlap its training or validation parts: {sorted(te & (tr | va))}")
            return 2
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda")
    store = P.Store(OUT)
    lam = store.lambda_choice()["lambda"]
    samples = load_kolektorsdd(load_config("configs/neu_baseline.yaml").kolektorsdd.root)
    res = {"lambda": lam, "thresholds": {f: th["folds"][f]["threshold"] for f in th["folds"]},
           "thresholds_file_computed": th["computed"], "folds": {}, "evaluated": time.strftime("%Y-%m-%d %H:%M:%S")}
    per_image = {}
    for f in P.FOLDS:
        tau = th["folds"][str(f)]["threshold"]
        test = load_seg(fold_samples(samples, folds[f])[part], CANVAS, dev)
        n_def, n_norm = int(test.defective.sum()), int((~test.defective).sum())
        rows = []
        for s in SEEDS:
            run = P.Run(1 if s == P.SEED_STUDY else 2, lam, f, s)
            out = {"seed": s}
            for state, ths, tag in (("best_state", [0.5, tau], "primary"), ("final_state", [0.5], "secondary")):
                net, stats, _ = SE.load_unet(store.pt(run), dev, state=state)
                tot, img = SE.data_counts(net, test, stats, sorted(set(ths)), dev, per_image=True)
                grid = sorted(set(ths))
                for t in ths:
                    out[f"{tag}@{t:g}"] = summarize(tot[grid.index(t)], n_def, n_norm)
                per_image[f"fold{f}_seed{s}_{tag}"] = img
                del net
                torch.cuda.empty_cache()
            rows.append(out)
            p05, pt, s05 = out["primary@0.5"], out[f"primary@{tau:g}"], out["secondary@0.5"]
            print(f"fold {f} seed {s}: primary@0.5 Dice {p05['dice']:.4f} | primary@{tau:g} Dice {pt['dice']:.4f} "
                  f"(P {pt['precision']:.3f} R {pt['recall']:.3f}, FP img {pt['fp_images']}/{n_norm}) | "
                  f"secondary@0.5 Dice {s05['dice']:.4f}", flush=True)
        keys = [k for k in rows[0] if k != "seed"]
        agg = {}
        for k in keys:
            agg[k] = {m: {"mean": float(np.mean([r[k][m] for r in rows])), "sd": float(np.std([r[k][m] for r in rows], ddof=1))}
                      for m in ("dice", "iou", "precision", "recall", "fp_images", "image_sensitivity", "image_specificity")}
        res["folds"][str(f)] = {"threshold": tau, "test_images": len(test), "defective_images": n_def,
                                "normal_images": n_norm, "seeds": rows, "summary": agg}
        del test
        torch.cuda.empty_cache()
    keys = ["primary@0.5", "primary@chosen", "secondary@0.5"]
    res["over_folds"] = {}
    for k in keys:
        per_fold = [res["folds"][f]["summary"][k if k != "primary@chosen" else f"primary@{res['folds'][f]['threshold']:g}"]
                    for f in res["folds"]]
        res["over_folds"][k] = {m: float(np.mean([pf[m]["mean"] for pf in per_fold]))
                                for m in ("dice", "iou", "precision", "recall", "fp_images", "image_sensitivity",
                                          "image_specificity")}
    print(f"\n{'DRY RUN, VALIDATION' if dry else 'TEST RESULT'} (lambda {lam:g}; mean +- sd over 5 seeds per fold)")
    for f, r in res["folds"].items():
        tau = r["threshold"]
        for k in dict.fromkeys(("primary@0.5", f"primary@{tau:g}", "secondary@0.5")):     # 0.5 chosen: one line
            a = r["summary"][k]
            print(f"fold {f} {k:<16} Dice {a['dice']['mean']:.4f} +- {a['dice']['sd']:.4f}  IoU {a['iou']['mean']:.4f}  "
                  f"P {a['precision']['mean']:.3f}  R {a['recall']['mean']:.3f}  FP img {a['fp_images']['mean']:.1f}/"
                  f"{r['normal_images']}  image sens {a['image_sensitivity']['mean']:.3f} spec {a['image_specificity']['mean']:.3f}")
    for k, a in res["over_folds"].items():
        print(f"mean over folds {k:<16} Dice {a['dice']:.4f}  IoU {a['iou']:.4f}  P {a['precision']:.3f}  R {a['recall']:.3f}  "
              f"image sens {a['image_sensitivity']:.3f} spec {a['image_specificity']:.3f}")

    if dry:
        print("dry run complete; nothing written")
        return 0
    path = OUT / "test_results.json"
    if path.exists():
        old = json.loads(path.read_text())
        same = all(old["folds"][f]["seeds"] == res["folds"][f]["seeds"] for f in res["folds"])
        print(f"test_results.json exists (first evaluated {old['evaluated']}); recomputed values "
              f"{'identical' if same else 'DIFFERENT'}; file kept as first written")
        return 0 if same else 2
    path.write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT / "test_per_image.npz", **per_image)
    print(f"saved {path} and {OUT / 'test_per_image.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
