#!/usr/bin/env python3
"""Analyse a U-Net pilot run folder: every curve, collapse detection and its mechanism.

For every run (config x seed): validation Dice, training and validation loss,
learning rate and false-positive normal images against steps and wall time.

Collapse: from some validation on, the model predicts no defect pixel at all
(validation Dice 0 with 0 false-positive images) for at least ``--min-run``
consecutive validations. For a model that predicts nothing, the loss is
predictable from the data alone: the BCE is close to zero and the soft Dice
term is close to 1 on every batch that contains a defect pixel and close to 0
on every batch that does not. So the expected collapsed training loss is the
fraction of training batches that contain a defect pixel. That fraction is
computed here from the fold's real masks with the same batch sampling as
training (whole images, or tiles as drawn by ``tile_plan``), and compared with
the logged training loss during collapse.

Usage:
    python scripts/unet_pilot_analysis.py [run folder]   # default: the latest pilot
"""

import _bootstrap  # noqa: F401

import argparse
import json
from pathlib import Path

import numpy as np

CANVAS = (1296, 512)


def collapse(curve, min_run):
    """First step of a run of >= min_run validations predicting nothing, and its length."""
    best = None
    k = 0
    while k < len(curve):
        if curve[k]["dice"] == 0 and curve[k]["fp_images"] == 0:
            j = k
            while j < len(curve) and curve[j]["dice"] == 0 and curve[j]["fp_images"] == 0:
                j += 1
            if j - k >= min_run and best is None:
                best = (k, j)
            k = j
        else:
            k += 1
    return best


def defect_batch_fraction(fold, tile_h, n_sim, seed=0):
    """Fraction of training batches of 4 containing a defect pixel: whole images and tiles."""
    import torch

    from idefect.config import load_config
    from idefect.data.kolektor import load_kolektorsdd
    from idefect.data.kolektor_seg import fold_samples, load_seg, tile_plan

    cfg = load_config("configs/neu_baseline.yaml")
    folds = json.loads(Path("data/splits/kolektorsdd_folds.json").read_text())["folds"]
    parts = fold_samples(load_kolektorsdd(cfg.kolektorsdd.root), folds[fold])
    train = load_seg(parts["train"], CANVAS, torch.device("cpu"))
    has = train.mask.flatten(1).any(1).numpy()
    rng = np.random.default_rng(seed)
    full = []
    for _ in range(n_sim):
        perm = rng.permutation(len(train))
        full += [has[perm[s:s + 4]].any() for s in range(0, len(perm), 4)]
    rows = train.mask.any(-1)[:, 0].numpy()          # N x H: rows containing defect pixels
    tiles, frac_tiles_with_defect = [], []
    for _ in range(n_sim):
        plan = tile_plan(train, tile_h, 2, rng)
        hit = [rows[i, t:t + tile_h].any() for i, t in plan]
        frac_tiles_with_defect += hit
        tiles += [any(hit[s:s + 4]) for s in range(0, len(hit), 4)]
    return float(np.mean(full)), float(np.mean(tiles)), float(np.mean(frac_tiles_with_defect)), int(has.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_dir", nargs="?", default=None)
    p.add_argument("--min-run", type=int, default=3)
    p.add_argument("--n-sim", type=int, default=400)
    a = p.parse_args()
    run_dir = Path(a.run_dir) if a.run_dir else sorted(Path("experiments/logs/unet_pilot").glob("2*"))[-1]
    runs = [json.loads(f.read_text()) for f in sorted(run_dir.glob("*_s*.json"))]
    names = ["full_150", "full_75", "tiles_eq", "tiles_eq_pc", "tiles_half", "tiles_half_pc"]
    runs.sort(key=lambda r: (names.index(r["name"]) if r["name"] in names else 9, r["seed"]))
    print(f"run folder {run_dir}: {len(runs)} finished runs")

    f_full, f_tiles, f_tile_hit, n_def = defect_batch_fraction(0, 512, a.n_sim)
    print(f"\nfold 0 training set: {n_def} defective images; share of batches of 4 that contain a defect pixel: "
          f"whole images {f_full:.3f}, tiles {f_tiles:.3f} (single tile {f_tile_hit:.3f})")
    print("=> predicted training loss of a model that predicts nothing: about "
          f"{f_full:.2f} (whole images), {f_tiles:.2f} (tiles)\n")

    rows = []
    hdr = (f"{'run':<15} {'best dice':>9} {'at step':>7} {'lr at best':>10} {'final':>7} {'collapse from':>13} "
           f"{'lr then':>8} {'validations':>11} {'train loss in collapse':>22} {'recovered':>9}")
    print(hdr)
    for r in runs:
        c = r["curve"]
        b = r["best"]
        col = collapse(c, a.min_run)
        if col:
            k, j = col
            tl = [pt["train_loss"] for pt in c[k:j]]
            rec = j < len(c)
            line = (f"{c[k]['step']:>13} {c[k]['lr']:8.2e} {j - k:>11} "
                    f"{np.mean(tl):>10.3f} +- {np.std(tl):.3f}      {'yes' if rec else 'no':>9}")
        else:
            line = f"{'none':>13} {'':>8} {'':>11} {'':>22} {'':>9}"
        print(f"{r['name'] + ' s' + str(r['seed']):<15} {b['dice']:9.4f} {b['step']:>7} {b['lr']:10.2e} "
              f"{c[-1]['dice']:7.4f} " + line)
        rows.append({"run": f"{r['name']}_s{r['seed']}", "best": b["dice"], "best_step": b["step"],
                     "best_wall_s": b["wall_s"], "final": c[-1]["dice"],
                     "collapse_step": c[col[0]]["step"] if col else None,
                     "collapse_lr": c[col[0]]["lr"] if col else None,
                     "collapse_validations": (col[1] - col[0]) if col else 0,
                     "collapse_train_loss": float(np.mean([pt["train_loss"] for pt in c[col[0]:col[1]]])) if col else None,
                     "recovered": bool(col and col[1] < len(c)), "wall_s": r["wall_s"]})
    (run_dir / "analysis.json").write_text(json.dumps({"defect_batch_fraction": {"full": f_full, "tiles": f_tiles},
                                                        "runs": rows}, indent=1))
    _figure(runs, run_dir / "pilot_all_curves.png", f_full, f_tiles)
    print(f"\n[saved] {run_dir / 'analysis.json'} and {run_dir / 'pilot_all_curves.png'}")


def _figure(runs, out, f_full, f_tiles):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(runs)
    fig, axes = plt.subplots(n, 3, figsize=(20, 3.1 * n), squeeze=False, layout="constrained")
    for row, r in zip(axes, runs):
        c = r["curve"]
        st = [pt["step"] for pt in c]
        tag = f"{r['name']} seed {r['seed']}"
        row[0].plot(st, [pt["dice"] for pt in c], color="tab:blue", lw=1)
        row[0].plot(st, [pt["iou"] for pt in c], color="tab:cyan", lw=0.8, alpha=0.7)
        row[0].axvline(r["best"]["step"], color="tab:green", lw=0.8, ls=":")
        row[0].set_ylim(-0.02, 0.8)
        row[0].set_ylabel(tag, fontsize=10)
        row[0].set_title("validation Dice (blue), IoU (cyan); green: best", fontsize=9)
        row[1].plot(st, [pt["train_loss"] for pt in c], color="tab:orange", lw=1, label="train loss")
        row[1].plot(st, [pt["loss"] for pt in c], color="tab:red", lw=1, label="validation loss")
        row[1].axhline(f_tiles if r["config"]["mode"] == "tiles" else f_full, color="k", lw=0.8, ls="--",
                       label="predicted loss if nothing is predicted")
        ax2 = row[1].twinx()
        ax2.plot(st, [pt["lr"] for pt in c], color="grey", lw=0.8)
        ax2.set_ylabel("learning rate (grey)", fontsize=8)
        row[1].set_ylim(0, 1.8)
        row[1].legend(fontsize=7, loc="upper right")
        row[1].set_title("losses and learning rate", fontsize=9)
        row[2].plot(st, [pt["fp_images"] for pt in c], color="tab:purple", lw=1)
        row[2].set_ylim(-1, 43)
        row[2].set_title("normal validation images with any predicted defect pixel (of 42)", fontsize=9)
        for ax in row:
            ax.grid(alpha=0.3)
            ax.set_xlabel("step", fontsize=8)
    fig.suptitle("U-Net pilot, KolektorSDD fold 0, validation only: every run", fontsize=12)
    fig.savefig(out, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
