#!/usr/bin/env python3
"""Pilot on KolektorSDD fold 0 (validation images only): do tiles or a shorter schedule train as well, faster?

Version 2, with the corrected loss (Dice only on samples that contain a
defect; the first pilot showed that the batch-wide Dice made "predict nothing"
the lower-loss state and every whole-image run collapsed into it).

Runs (each with seeds 0 and 1, width 32, native resolution, compile + fused
AdamW, linear learning-rate decay to zero at the end of each run's budget):

  full_150       whole 1296 x 512 canvases, 150 epochs of steps (the planned main setting)
  full_75        whole canvases, half the steps (a shorter, budget-aware schedule)
  tiles_eq       native-resolution 512-row tiles, one in three centred on a defect, same steps as full_150
  tiles_eq_pc    the same with prior correction (BCE reweighted to the defect share of whole images)
  tiles_half     tiles, half the steps
  tiles_half_pc  tiles with prior correction, half the steps

Every run validates on the same fold-0 validation images every 48 steps. The
test images are never loaded. Single validation checks swing by about 0.15
(only 6 of the 48 validation images are defective), so decisions use the
best 5-check moving average of validation Dice ("MA5") and the false-positive
normal images in that same window.

Decision rules, fixed before the run:
  R1 stable: no seed collapses (3 or more consecutive checks with no predicted
     defect pixel at all, after the first 10 percent of steps).
  R2 quality: mean MA5 Dice over seeds at least full_150's mean minus
     max(full_150's seed spread, 0.02).
  R3 false alarms: mean false-positive normal images in the MA5 window at most
     full_150's mean plus max(full_150's seed spread, 2).
  The fastest configuration that passes R1 to R3 is adopted for the main runs;
  if full_150 itself fails R1, the recipe is still broken and nothing is adopted.

Usage:
    python scripts/unet_pilot.py              # about 1.5 h
    python scripts/unet_pilot.py --smoke      # a few minutes: checks that everything runs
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

GB = 1 << 30
CANVAS = (1296, 512)


def fmt(sec):
    sec = int(round(sec))
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", default="configs/neu_baseline.yaml")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--configs", nargs="*", default=None, help="subset of the configurations")
    a = p.parse_args()

    run_dir = Path("experiments/logs") / ("unet_pilot_smoke" if a.smoke else "unet_pilot") / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    logf = open(run_dir / "pilot.log", "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    threads = use_all_cpu_threads()
    cfg = load_config(a.config)
    samples = load_kolektorsdd(cfg.kolektorsdd.root)
    folds = json.loads(Path("data/splits/kolektorsdd_folds.json").read_text())["folds"]
    parts = fold_samples(samples, folds[a.fold])
    dev = torch.device("cuda")
    train = load_seg(parts["train"], CANVAS, dev)
    val = load_seg(parts["val"], CANVAS, dev)
    del parts["test"]                      # never loaded, never used
    epoch_steps = math.ceil(len(train) / 4)
    full_steps = (2 if a.smoke else a.epochs) * epoch_steps
    val_every = epoch_steps // (4 if a.smoke else 1)
    plans = {"full_150": ("full", full_steps, False), "full_75": ("full", full_steps // 2, False),
             "tiles_eq": ("tiles", full_steps, False), "tiles_eq_pc": ("tiles", full_steps, True),
             "tiles_half": ("tiles", full_steps // 2, False), "tiles_half_pc": ("tiles", full_steps // 2, True)}
    if a.configs:
        plans = {k: plans[k] for k in a.configs}
    log(f"run folder {run_dir}; {threads} CPU threads; GPU memory: PyTorch capped at what the card can hold "
        "(set at start and after the first validation)")
    log(f"fold {a.fold}: train {len(train)} images ({int(train.defective.sum())} defective), "
        f"val {len(val)} ({int(val.defective.sum())} defective); test not loaded")
    log(f"steps per full epoch {epoch_steps}; full_150 = {full_steps} steps; validation every {val_every} steps")
    log("plan: " + ", ".join(f"{n} ({m}{' + prior correction' if pc else ''}, {s} steps)"
                             for n, (m, s, pc) in plans.items()) + f"; seeds {a.seeds}")

    results = []
    order = [(name, seed) for seed in a.seeds for name in plans]
    t_all = time.perf_counter()
    for k, (name, seed) in enumerate(order, 1):
        mode, steps, pc = plans[name]
        c = UNetTrainConfig(mode=mode, steps=steps, val_every=val_every, seed=seed, prior_correction=pc)
        log(f"=== run {k}/{len(order)}: {name}, seed {seed} ({mode}, {steps} steps) ===")
        last = {"t": 0.0}
        best = {"dice": -1.0}

        def on_val(pt, name=name, steps=steps, last=last, best=best):
            new = pt["dice"] > best["dice"]
            if new:
                best.update(pt)
            if new or pt["wall_s"] - last["t"] >= 30 or pt["step"] == steps:
                last["t"] = pt["wall_s"]
                eta = pt["wall_s"] * (steps - pt["step"]) / pt["step"]
                log(f"{name} s{seed} step {pt['step']:>5}/{steps} ep {pt['epochs']:6.1f} {fmt(pt['wall_s']):>6} | "
                    f"train {pt['train_loss']:.4f} grad {pt['grad_norm_mean']:.2f}/{pt['grad_norm_max']:.2f} | "
                    f"val dice {pt['dice']:.4f} iou {pt['iou']:.4f} "
                    f"loss {pt['loss']:.4f} fp-img {pt['fp_images']}/{pt['normal_images']} | "
                    f"best {best['dice']:.4f} @ {best['step']}{' NEW' if new else ''} | ETA {fmt(eta)}")

        r = train_unet(c, train, val, dev, log=log, on_val=on_val)
        r.pop("best_state")
        r.update(name=name, seed=seed, peak_gb=torch.cuda.max_memory_reserved() / GB)
        torch.cuda.reset_peak_memory_stats()
        results.append(r)
        (run_dir / f"{name}_s{seed}.json").write_text(json.dumps(r, indent=1))
        b = r["best"]
        log(f"{name} s{seed} done in {fmt(r['wall_s'])}: best val dice {b['dice']:.4f} (iou {b['iou']:.4f}) at "
            f"step {b['step']} ({fmt(b['wall_s'])}), final dice {r['curve'][-1]['dice']:.4f}; "
            f"all runs so far {fmt(time.perf_counter() - t_all)}")

    # summary and decision (rules R1 to R3 in the module docstring)
    def ma5(r):
        d = np.array([pt["dice"] for pt in r["curve"]])
        fp = np.array([pt["fp_images"] for pt in r["curve"]])
        if len(d) < 5:
            return float(d.max()), float(fp[d.argmax()]), r["curve"][int(d.argmax())]["wall_s"]
        m = np.convolve(d, np.ones(5) / 5, mode="valid")
        k = int(m.argmax())
        return float(m[k]), float(fp[k:k + 5].mean()), r["curve"][k + 4]["wall_s"]

    def collapsed(r):
        c = r["curve"]
        start = next((i for i, pt in enumerate(c) if pt["step"] >= 0.1 * r["config"]["steps"]), len(c))
        run = 0
        for pt in c[start:]:
            run = run + 1 if (pt["dice"] == 0 and pt["fp_images"] == 0) else 0
            if run >= 3:
                return True
        return False

    by = {}
    for r in results:
        by.setdefault(r["name"], []).append(r)
    stats_ = {}
    for name, rs in by.items():
        m = [ma5(r) for r in rs]
        stats_[name] = {"ma5": [x[0] for x in m], "fp": [x[1] for x in m], "t_ma5": [x[2] for x in m],
                        "best": [r["best"]["dice"] for r in rs], "run_s": [r["wall_s"] for r in rs],
                        "collapsed": [collapsed(r) for r in rs],
                        "grad_max": [max(pt["grad_norm_max"] for pt in r["curve"]) for r in rs]}
    summary = {"fold": a.fold, "seeds": a.seeds, "configs": {}, "adopted": None}
    ref = stats_.get("full_150")
    log("")
    log(f"SUMMARY (fold {a.fold}, validation only)")
    log(f"{'config':<14} {'MA5 dice per seed':<17} {'mean':>6} {'best':>6} {'fp imgs':>8} {'run time':>9} "
        f"{'speed-up':>8} {'max grad':>8} {'R1':>3} {'R2':>3} {'R3':>3}")
    passing = []
    for name, st in stats_.items():
        mean_ma5, mean_fp = float(np.mean(st["ma5"])), float(np.mean(st["fp"]))
        run_t = float(np.mean(st["run_s"]))
        r1 = not any(st["collapsed"])
        if ref:
            sp = float(np.ptp(ref["ma5"])) if len(ref["ma5"]) > 1 else 0.0
            spf = float(np.ptp(ref["fp"])) if len(ref["fp"]) > 1 else 0.0
            r2 = mean_ma5 >= float(np.mean(ref["ma5"])) - max(sp, 0.02)
            r3 = mean_fp <= float(np.mean(ref["fp"])) + max(spf, 2.0)
            speed = float(np.mean(ref["run_s"])) / run_t
        else:
            r2 = r3 = True
            speed = 1.0
        if r1 and r2 and r3:
            passing.append((run_t, name))
        summary["configs"][name] = {**st, "mean_ma5": mean_ma5, "mean_fp": mean_fp, "run_s_mean": run_t,
                                    "speedup_vs_full_150": speed, "R1": r1, "R2": r2, "R3": r3}
        log(f"{name:<14} {', '.join(f'{x:.4f}' for x in st['ma5']):<17} {mean_ma5:6.4f} {np.mean(st['best']):6.4f} "
            f"{mean_fp:8.1f} {fmt(run_t):>9} {speed:7.2f}x {max(st['grad_max']):8.2f} "
            f"{'ok' if r1 else 'NO':>3} {'ok' if r2 else 'NO':>3} {'ok' if r3 else 'NO':>3}")
    if ref and not summary["configs"]["full_150"]["R1"]:
        log("DECISION: full_150 still collapses, so the recipe is not fixed; nothing is adopted.")
    elif passing:
        summary["adopted"] = min(passing)[1]
        log(f"DECISION (rules fixed before the run): adopt {summary['adopted']}, the fastest configuration "
            "passing R1 to R3.")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    _figure(results, run_dir / "pilot_curves.png", float(np.mean(ref["ma5"])) * 0.95 if ref else 0.0)
    log(f"saved {run_dir / 'summary.json'} and {run_dir / 'pilot_curves.png'}")


def _figure(results, out, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"full_150": "tab:blue", "tiles_eq": "tab:orange", "full_75": "tab:green", "tiles_half": "tab:red",
              "tiles_eq_pc": "tab:purple", "tiles_half_pc": "tab:brown"}
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), layout="constrained")
    for r in results:
        t = [pt["wall_s"] / 60 for pt in r["curve"]]
        d = [pt["dice"] for pt in r["curve"]]
        ls = "-" if r["seed"] == min(x["seed"] for x in results) else "--"
        axes[0].plot(t, d, ls, color=colors.get(r["name"]), lw=1.2, label=f"{r['name']} seed {r['seed']}")
        axes[1].plot([pt["epochs"] for pt in r["curve"]], d, ls, color=colors.get(r["name"]), lw=1.2)
    for ax, xl in zip(axes, ("wall-clock minutes", "epochs (full-image equivalents of pixels processed)")):
        ax.axhline(target, color="grey", lw=0.8, ls=":")
        ax.set_xlabel(xl)
        ax.set_ylabel("validation Dice (fold 0)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle("U-Net pilot on KolektorSDD fold 0, validation images only: full images versus native-resolution "
                 "tiles, full versus half schedule\n(dotted line: 95 percent of the full-image mean MA5 Dice)",
                 fontsize=11)
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
