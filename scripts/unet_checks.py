#!/usr/bin/env python3
"""Two paired checks on KolektorSDD fold 0 (validation only): gradient clipping, and 300 epochs.

Reference: the full_150 runs (seeds 0 and 1) of pilot v2, already on disk.
Training is deterministic, so rerunning a seed with one setting changed
isolates that setting. Step 0 proves it: full_150 seed 0 is trained again for
480 steps and every logged number (training loss, gradient norms, validation
Dice, IoU, loss, false-positive images) must equal the pilot v2 log exactly;
otherwise the checks stop, because the pairing would not hold.

Checks (each with seeds 0 and 1; everything else as full_150):
  full_150_clip   gradient norm of each step capped at 1.0 (typical norm about 0.3)
  full_300        300 epochs (14,400 steps), learning rate decaying to zero at the end

Decision rules, fixed before the run (MA5 = best 5-check moving average of
validation Dice; FP = false-positive normal images in that window; a dip =
Dice falling by more than 0.15 between consecutive checks after the first 10
percent of steps; collapse as in the pilot):
  clip adopted if: no collapse, mean MA5 >= reference - 0.02, mean FP <= reference + 2,
                   and fewer dips than the reference (both seeds together)
  300 adopted if:  no collapse, mean MA5 >= reference + max(reference seed spread, 0.02),
                   mean FP <= reference + 2 (a clear gain, because it doubles every main run)

Usage:
    python scripts/unet_checks.py            # about 2 h
    python scripts/unet_checks.py --repro-only   # step 0 only, about 2 min
    python scripts/unet_checks.py --smoke    # a few minutes, nothing is decided
"""

import _bootstrap  # noqa: F401

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from idefect.config import load_config
from idefect.data.kolektor import load_kolektorsdd
from idefect.data.kolektor_seg import fold_samples, load_seg
from idefect.training.train_unet import UNetTrainConfig, train_unet, use_all_cpu_threads

CANVAS = (1296, 512)
REFERENCE = "experiments/logs/unet_pilot/20261128-165343"
CHECK_KEYS = ("train_loss", "grad_norm_mean", "grad_norm_max", "dice", "iou", "loss", "fp_images", "tp_fp_fn")


def fmt(sec):
    sec = int(round(sec))
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def ma5(curve):
    d = np.array([pt["dice"] for pt in curve])
    fp = np.array([pt["fp_images"] for pt in curve])
    if len(d) < 5:
        k = int(d.argmax())
        return float(d[k]), float(fp[k])
    m = np.convolve(d, np.ones(5) / 5, mode="valid")
    k = int(m.argmax())
    return float(m[k]), float(fp[k:k + 5].mean())


def after_warm(curve, steps):
    return [pt for pt in curve if pt["step"] >= 0.1 * steps]


def dips(curve, steps):
    c = after_warm(curve, steps)
    return sum(1 for a, b in zip(c, c[1:]) if a["dice"] - b["dice"] > 0.15)


def collapsed(curve, steps):
    run = 0
    for pt in after_warm(curve, steps):
        run = run + 1 if (pt["dice"] == 0 and pt["fp_images"] == 0) else 0
        if run >= 3:
            return True
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", default="configs/neu_baseline.yaml")
    p.add_argument("--reference", default=REFERENCE)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--repro-only", action="store_true", help="run step 0 (about 2 min) and stop")
    a = p.parse_args()

    run_dir = Path("experiments/logs") / ("unet_checks_smoke" if a.smoke else "unet_checks") / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    logf = open(run_dir / "checks.log", "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    threads = use_all_cpu_threads()
    cfg = load_config(a.config)
    folds = json.loads(Path("data/splits/kolektorsdd_folds.json").read_text())["folds"]
    parts = fold_samples(load_kolektorsdd(cfg.kolektorsdd.root), folds[0])
    dev = torch.device("cuda")
    train = load_seg(parts["train"], CANVAS, dev)
    val = load_seg(parts["val"], CANVAS, dev)
    del parts["test"]                      # never loaded, never used
    epoch_steps = math.ceil(len(train) / 4)
    steps150 = (2 if a.smoke else 150) * epoch_steps
    val_every = epoch_steps // (4 if a.smoke else 1)
    ref_dir = Path(a.reference)
    ref = {s: json.loads((ref_dir / f"full_150_s{s}.json").read_text()) for s in a.seeds}
    log(f"run folder {run_dir}; {threads} CPU threads; reference {ref_dir}")
    log(f"fold 0: train {len(train)} images, val {len(val)}; test not loaded; validation every {val_every} steps")

    # step 0: the pairing holds only if a rerun reproduces the reference exactly
    if not a.smoke:
        n_check = 10
        log(f"=== step 0: reproducibility, full_150 seed {a.seeds[0]} again for {n_check * val_every} steps ===")
        c0 = UNetTrainConfig(mode="full", steps=steps150, val_every=val_every, seed=a.seeds[0],
                             stop_at=n_check * val_every)
        r0 = train_unet(c0, train, val, dev, log=log)
        bad = []
        for got, want in zip(r0["curve"], ref[a.seeds[0]]["curve"][:n_check]):
            for k in CHECK_KEYS:
                if got[k] != want[k]:
                    bad.append(f"step {got['step']} {k}: {got[k]!r} vs {want[k]!r}")
        if bad or len(r0["curve"]) != n_check:
            log("NOT REPRODUCIBLE, so the checks would not be paired. Stopping. First differences:")
            for b in bad[:10]:
                log("  " + b)
            return 1
        log(f"reproducible: all {n_check} checks x {len(CHECK_KEYS)} logged values identical to the pilot v2 log")
        if a.repro_only:
            return 0

    plans = {"full_150_clip": dict(steps=steps150, grad_clip=a.clip),
             "full_300": dict(steps=2 * steps150)}
    order = [(name, seed) for name in plans for seed in a.seeds]
    log("plan: " + ", ".join(f"{n} ({o['steps']} steps" + (f", clip {o['grad_clip']}" if 'grad_clip' in o else "")
                             + ")" for n, o in plans.items()) + f"; seeds {a.seeds}")
    results = []
    t_all = time.perf_counter()
    for k, (name, seed) in enumerate(order, 1):
        o = plans[name]
        c = UNetTrainConfig(mode="full", val_every=val_every, seed=seed, **o)
        log(f"=== run {k}/{len(order)}: {name}, seed {seed} ({o['steps']} steps) ===")
        last, best = {"t": 0.0}, {"dice": -1.0}

        def on_val(pt, name=name, steps=o["steps"], last=last, best=best, seed=seed):
            new = pt["dice"] > best["dice"]
            if new:
                best.update(pt)
            if new or pt["wall_s"] - last["t"] >= 30 or pt["step"] == steps:
                last["t"] = pt["wall_s"]
                eta = pt["wall_s"] * (steps - pt["step"]) / pt["step"]
                log(f"{name} s{seed} step {pt['step']:>5}/{steps} ep {pt['epochs']:6.1f} {fmt(pt['wall_s']):>6} | "
                    f"train {pt['train_loss']:.4f} grad {pt['grad_norm_mean']:.2f}/{pt['grad_norm_max']:.2f} | "
                    f"val dice {pt['dice']:.4f} iou {pt['iou']:.4f} loss {pt['loss']:.4f} "
                    f"fp-img {pt['fp_images']}/{pt['normal_images']} | best {best['dice']:.4f} @ {best['step']}"
                    f"{' NEW' if new else ''} | ETA {fmt(eta)}")

        r = train_unet(c, train, val, dev, log=log, on_val=on_val)
        r.pop("best_state")
        r.update(name=name, seed=seed)
        results.append(r)
        (run_dir / f"{name}_s{seed}.json").write_text(json.dumps(r, indent=1))
        b = r["best"]
        log(f"{name} s{seed} done in {fmt(r['wall_s'])}: best val dice {b['dice']:.4f} at step {b['step']}; "
            f"all runs so far {fmt(time.perf_counter() - t_all)}")

    # summary and decisions (rules in the module docstring)
    rows = {"full_150 (reference)": [(r["curve"], r["config"]["steps"]) for r in ref.values()]}
    for name in plans:
        rows[name] = [(r["curve"], r["config"]["steps"]) for r in results if r["name"] == name]
    stats = {}
    for name, rs in rows.items():
        m = [ma5(c) for c, _ in rs]
        stats[name] = {"ma5": [x[0] for x in m], "fp": [x[1] for x in m],
                       "dips": [dips(c, s) for c, s in rs], "collapsed": [collapsed(c, s) for c, s in rs],
                       "grad_max": [max(pt["grad_norm_max"] for pt in c) for c, _ in rs]}
    R = stats["full_150 (reference)"]
    r_ma5, r_fp, r_dips = float(np.mean(R["ma5"])), float(np.mean(R["fp"])), sum(R["dips"])
    r_spread = float(np.ptp(R["ma5"])) if len(R["ma5"]) > 1 else 0.0
    log("")
    log("SUMMARY (fold 0, validation only)")
    log(f"{'config':<22} {'MA5 dice per seed':<17} {'mean':>6} {'fp imgs':>8} {'dips':>5} {'max grad':>8} {'collapse':>8}")
    for name, st in stats.items():
        log(f"{name:<22} {', '.join(f'{x:.4f}' for x in st['ma5']):<17} {np.mean(st['ma5']):6.4f} "
            f"{np.mean(st['fp']):8.1f} {sum(st['dips']):>5} {max(st['grad_max']):8.2f} "
            f"{'yes' if any(st['collapsed']) else 'no':>8}")
    decisions = {}
    if not a.smoke:
        C, T = stats["full_150_clip"], stats["full_300"]
        decisions["clip"] = bool(not any(C["collapsed"]) and np.mean(C["ma5"]) >= r_ma5 - 0.02
                                 and np.mean(C["fp"]) <= r_fp + 2 and sum(C["dips"]) < r_dips)
        decisions["epochs_300"] = bool(not any(T["collapsed"]) and np.mean(T["ma5"]) >= r_ma5 + max(r_spread, 0.02)
                                       and np.mean(T["fp"]) <= r_fp + 2)
        log(f"DECISION clip {a.clip}: {'ADOPT' if decisions['clip'] else 'do not adopt'} "
            f"(needs MA5 >= {r_ma5 - 0.02:.4f}, FP <= {r_fp + 2:.1f}, dips < {r_dips})")
        log(f"DECISION 300 epochs: {'ADOPT' if decisions['epochs_300'] else 'do not adopt'} "
            f"(needs MA5 >= {r_ma5 + max(r_spread, 0.02):.4f}, FP <= {r_fp + 2:.1f})")
    (run_dir / "summary.json").write_text(json.dumps({"reference": str(ref_dir), "stats": stats,
                                                      "decisions": decisions}, indent=1))
    _figure(rows, run_dir / "checks_curves.png")
    log(f"saved {run_dir / 'summary.json'} and {run_dir / 'checks_curves.png'}")
    return 0


def _figure(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"full_150 (reference)": "tab:blue", "full_150_clip": "tab:orange", "full_300": "tab:green"}
    fig, axes = plt.subplots(1, 3, figsize=(21, 6), layout="constrained")
    for name, rs in rows.items():
        for i, (c, _) in enumerate(rs):
            ls = "-" if i == 0 else "--"
            ep = [pt["epochs"] for pt in c]
            lab = f"{name} seed {i}"
            axes[0].plot(ep, [pt["dice"] for pt in c], ls, color=colors[name], lw=1, label=lab)
            axes[1].plot(ep, [pt["fp_images"] for pt in c], ls, color=colors[name], lw=1)
            axes[2].plot(ep, [pt["grad_norm_max"] for pt in c], ls, color=colors[name], lw=0.8)
    axes[0].set_ylabel("validation Dice")
    axes[1].set_ylabel("false-positive normal images (of 42)")
    axes[2].set_ylabel("largest gradient norm since the last check")
    axes[2].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("epochs")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Paired checks on KolektorSDD fold 0 (validation only): gradient clipping and 300 epochs "
                 "against the full_150 reference", fontsize=12)
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
