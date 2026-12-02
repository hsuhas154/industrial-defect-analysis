#!/usr/bin/env python3
"""Generalization runs (Phase 4-4), resumable: starting-weights study and input-size cross-validation.

Protocol and rules: src/idefect/training/generalization_protocol.py (fixed before any run).
Test images are never loaded here.

  scratch-pilot: ResNet-18 from random weights, 30 / 60 / 120 epochs, seeds 0 and 1 (6 runs,
                 validation only); when the last one finishes the budget rule is applied
                 (experiments/logs/generalization/scratch_pilot/decision.json) and the curves are drawn.
  scratch-pilot-2: the amendment after pilot 1 failed (generalization_protocol.py): the same 6 runs with
                 the ImageNet recipe's learning rates (backbone 1e-4, head 1e-3); its own decision.json.
  init:          random weights at the budget a pilot chose (pilot 1, else pilot 2) and NEU weights at
                 30 epochs, seeds 0 to 4 (ImageNet weights are the Phase 4-3 main runs).
  cv:            5-fold cross-validation of the official Train side, ImageNet weights, 256 and 512 px,
                 seeds 0 and 1 (20 runs; seed 0 of every fold and size first).

Each run is saved when it finishes; a new session skips finished runs, first retrains the first
finished run for 3 epochs (must be identical), and Ctrl+C loses only the run in progress.

Usage:
    python scripts/generalization_runs.py scratch-pilot
    python scripts/generalization_runs.py scratch-pilot-2
    python scripts/generalization_runs.py init --runs 5
    python scripts/generalization_runs.py cv --runs 10
    python scripts/generalization_runs.py cv --status        # done, next, time left; trains nothing
    python scripts/generalization_runs.py cv --figures       # redraw the stage's figure from its saved records
"""

import _bootstrap  # noqa: F401

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from idefect.config import load_config
from idefect.data.dagm import load_dagm
from idefect.data.dagm_cls import load_set, split_samples
from idefect.training import dagm_protocol as DP
from idefect.training import generalization_protocol as G
from idefect.training.dagm_session import FoldData, Logger, SizedData, fmt, run_session, take_lock
from idefect.training.train_dagm import DagmTrainConfig
from idefect.training.train_unet import use_all_cpu_threads

ROOT = Path("experiments/logs/generalization")
DAGM = Path("experiments/logs/dagm")
SPLIT = Path("data/splits/dagm_split.json")
STAGES = {"scratch-pilot": "scratch_pilot", "scratch-pilot-2": "scratch_pilot2", "init": "init", "cv": "cv"}
PILOTS = {"scratch_pilot": (G.scratch_pilot_runs, None, "Random weights, pilot 1 (every layer at 1e-3)"),
          "scratch_pilot2": (G.scratch_pilot2_runs, G.PILOT2_MULT,
                             "Random weights, pilot 2 (ImageNet recipe: backbone 1e-4, head 1e-3)")}
S_PER_EPOCH = {256: 5.6, 512: 21.6}      # eager, batch 64, 6,440 training images, with validation (Phase 4-3 runs)


def config_for(run, batch):
    return DagmTrainConfig(arch=G.ARCH, finetune=G.FINETUNE, size=run.size, batch=batch, epochs=run.epochs,
                           seed=run.seed, compile=False, init=run.init,
                           init_path=G.NEU_CHECKPOINT if run.init == "neu" else "",
                           backbone_lr_mult=G.mult_of(run))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=tuple(STAGES))
    ap.add_argument("--runs", type=int, default=0, help="at most this many runs in this session (0: all)")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--figures", action="store_true", help="redraw the stage's figure from saved records; trains nothing")
    a = ap.parse_args()

    timing = json.loads((DAGM / "timing.json").read_text())
    batch = DP.choose_batch(timing["results"])
    stage = STAGES[a.stage]
    store = DP.Store(ROOT / stage)
    dec1 = DP.Store(ROOT / "scratch_pilot").read_json("decision.json")
    dec2 = DP.Store(ROOT / "scratch_pilot2").read_json("decision.json")
    if stage in PILOTS:
        if stage == "scratch_pilot2" and (dec1 is None or dec1["epochs"] is not None):
            print("STOP: pilot 2 is the amendment for a failed pilot 1; pilot 1 is "
                  + ("not complete" if dec1 is None else f"successful ({dec1['epochs']} epochs)"))
            return 2
        plan = PILOTS[stage][0]
    elif stage == "init":
        try:
            arm = G.random_arm(dec1, dec2)
        except ValueError as e:
            print(f"STOP: {e}")
            return 2
        if arm is None:
            print("random weights failed in both pilots; only the NEU runs are trained")
        plan = lambda: G.init_plan(dec1, dec2)  # noqa: E731
    else:
        plan = G.cv_runs

    if a.status:
        runs = plan()
        todo = [r for r in runs if not store.done(r)]
        print(f"{a.stage}: {len(runs) - len(todo)} of {len(runs)} runs finished" + (f"; next {todo[0].name}" if todo else ""))
        if todo:
            print(f"time left about {fmt(sum(S_PER_EPOCH[r.size] * r.epochs for r in todo))}")
        return 0
    if a.figures:
        if not all(store.done(r) for r in plan()):
            print(f"STOP: {a.stage} is not complete")
            return 2
        print(f"saved {stage_figure(stage, store, plan)}")
        return 0

    lock = take_lock(store.root)
    if lock is None:
        print(f"another session is already running on {store.root}; nothing was started")
        return 4
    log = Logger(store.root / "runs.log")
    cfg_all = load_config("configs/neu_baseline.yaml")
    samples = load_dagm(cfg_all.dagm.root, cfg_all.dagm.classes)
    parts = split_samples(samples, SPLIT)
    del parts["test"]                                     # never loaded in this script
    manifest = {"stage": stage, "batch": batch, "compile": False, "runs": [r.name for r in plan()],
                "split_sha256": hashlib.sha256(SPLIT.read_bytes()).hexdigest(),
                "backbone_lr_mult": {r.name: G.mult_of(r) for r in plan()}}
    if stage == "init":
        if G.sha256(G.NEU_CHECKPOINT) != G.NEU_SHA256:
            log(f"STOP: {G.NEU_CHECKPOINT} is not the NEU checkpoint the protocol names (SHA-256 differs)")
            return 2
        manifest["neu_sha256"] = G.NEU_SHA256
    if stage == "cv":
        pool = sorted(parts["train"] + parts["val"], key=lambda s: (s.cls, s.split, s.name))
        folds = G.cv_fold_file(samples)
        fold = G.fold_of(pool, folds)
        manifest["cv_sha256"] = hashlib.sha256(Path(G.CV_FILE).read_bytes()).hexdigest()
        manifest["fold_sizes"] = [int((fold == k).sum()) for k in range(G.CV_K)]
        manifest["fold_defective"] = [int(sum(s.defective for s, f in zip(pool, fold) if f == k)) for k in range(G.CV_K)]
        data = FoldData(pool, fold, load_set)
    else:
        data = SizedData(parts, load_set)
    old = store.read_json("manifest.json")
    if old is None:
        store.write_json("manifest.json", manifest)
    elif old != json.loads(json.dumps(manifest)):
        log(f"STOP: settings differ from the first session: now {manifest}, first {old}. Nothing was trained.")
        return 2
    threads = use_all_cpu_threads()
    log("=" * 100)
    log(f"{a.stage} session: batch {batch}, eager, {threads} CPU threads; " +
        (f"Train side {len(data.samples)} images in {G.CV_K} folds {manifest['fold_sizes']} "
         f"(defective {manifest['fold_defective']})" if stage == "cv" else
         f"train {len(parts['train'])}, val {len(parts['val'])} images") + "; test not loaded")

    def after_run(run):
        if stage in PILOTS and all(store.done(r) for r in plan()) and store.read_json("decision.json") is None:
            write_decision(store, stage, log)

    code = run_session(store, plan, lambda r: config_for(r, batch), data, log, max_runs=a.runs, after_run=after_run)
    if code == 0 and all(store.done(r) for r in plan()):
        if stage in PILOTS and store.read_json("decision.json") is None:
            write_decision(store, stage, log)
        elif stage == "init":
            summarize_init(store, plan(), log)
        elif stage == "cv":
            log("CROSS-VALIDATION RUNS COMPLETE; next: python scripts/generalization_cv_report.py")
            stage_figure(stage, store, plan)
    return code


def stage_figure(stage, store, plan):
    """Draw a finished stage's curves figure from its saved records; returns its path."""
    if stage in PILOTS:
        runs_fn, _, title = PILOTS[stage]
        out = store.root / f"{stage}_curves.png"
        figure([(f"{r.epochs} epochs", r, store.load(r)["curve"]) for r in runs_fn()], out,
               f"{title}: training budget (validation only, seeds 0 and 1)")
    elif stage == "init":
        out = store.root / "init_curves.png"
        figure(init_curves(store, plan()), out, "Starting weights (validation only, five seeds; ImageNet = Phase 4-3)")
    else:
        out = store.root / "cv_curves.png"
        figure([(f"{r.size} px", r, store.load(r)["curve"]) for r in plan()], out,
               "Input-size cross-validation (held-out fold of each run; ImageNet weights)", by_group_only=True)
    return out


def write_decision(pilot, stage, log):
    runs_fn, mult, title = PILOTS[stage]
    dec = G.choose_budget(pilot.records(runs_fn()), stage, mult)
    dec["backbone_lr_mult"] = mult if mult is not None else G.BACKBONE_MULT["random"]
    pilot.write_json("decision.json", dec)
    log("")
    log(f"{title.upper()} COMPLETE (validation only; rule fixed in generalization_protocol.py). Final weights, 0.5:")
    for e in G.SCRATCH_BUDGETS:
        st = dec["per_seed"][str(e)]
        log(f"  {e:>3} epochs: BER {st[0]['ber']:.4f} / {st[1]['ber']:.4f} (mean {dec['ber'][str(e)]:.4f}), "
            f"AP {dec['ap'][str(e)]:.4f}, errors {st[0]['errors']} / {st[1]['errors']}"
            + (" FAILED" if dec["failed"][str(e)] else ""))
    log(f"CHOSEN: {dec['epochs']} epochs ({dec['reason']})")
    out = stage_figure(stage, pilot, runs_fn)
    log(f"saved {pilot.root / 'decision.json'} and {out}")


def imagenet_reference():
    """The Phase 4-3 main runs: ResNet-18 from ImageNet, 256 px, 30 epochs, seeds 0 to 4 (eager)."""
    store = DP.Store(DAGM / "main")
    return [(DP.Run("main", "resnet18_imagenet", "full", 256, s), store) for s in G.MAIN_SEEDS]


def init_groups(store, runs):
    return [("imagenet", [(r, st) for r, st in imagenet_reference()])] + \
           [(i, [(r, store) for r in runs if r.init == i]) for i in ("random", "neu")]


def init_curves(store, runs):
    return [(f"{init} weights", r, s.load(r)["curve"]) for init, rs in init_groups(store, runs) for r, s in rs]


def summarize_init(store, runs, log):
    log("")
    log("STARTING-WEIGHTS RUNS COMPLETE (validation only; final weights, threshold 0.5)")
    out = {}
    for init, rs in init_groups(store, runs):
        if not rs:
            log(f"resnet18_{init}: no runs (failed in the pilot)")
            continue
        st = [DP.final_stats(s.load(r)) for r, s in rs]
        out[init] = st
        ber, apv, err = ([x[k] for x in st] for k in ("ber", "ap", "errors"))
        log(f"resnet18_{init:<9} BER {np.mean(ber):.4f} +- {np.std(ber, ddof=1):.4f}, AP {np.mean(apv):.4f} +- "
            f"{np.std(apv, ddof=1):.4f}, errors {np.mean(err):.1f} of 1,610 (per seed {err})")
    store.write_json("summary.json", out)
    log(f"saved {store.root / 'summary.json'} and {stage_figure('init', store, lambda: runs)}")


def figure(entries, out, title, by_group_only=False):
    """entries: (group label, run, curve). Colour per group, line style and marker per seed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = list(dict.fromkeys(g for g, _, _ in entries))
    palette = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#555555", "#D55E00"]
    styles = ["-", "--", ":", "-.", (0, (5, 1))]
    markers = ["o", "s", "^", "D", "v"]
    fig, ax = plt.subplots(2, 2, figsize=(20, 12), layout="constrained")
    seen = set()
    for g, r, c in entries:
        ep = [p["epoch"] for p in c]
        lab = g if by_group_only else f"{g}, seed {r.seed}"
        kw = dict(color=palette[groups.index(g) % len(palette)], lw=1.2 if by_group_only else 1.5,
                  ls="-" if by_group_only else styles[r.seed % 5], alpha=0.5 if by_group_only else 0.9,
                  marker=None if by_group_only else markers[r.seed % 5], ms=4,
                  markevery=max(1, len(ep) // 10), label=None if lab in seen else lab)
        seen.add(lab)
        ax[0, 0].plot(ep, [p["ber"] for p in c], **kw)
        ax[0, 1].plot(ep, [p["ap"] for p in c], **kw)
        ax[1, 0].plot(ep, [p["fn"] for p in c], **kw)
        ax[1, 1].plot(ep, [p["fp"] for p in c], **kw)
    for a_, t, yl in ((ax[0, 0], "balanced error rate at 0.5 (log scale)", "BER"),
                      (ax[0, 1], "average precision", "AP"),
                      (ax[1, 0], "defective images missed, log scale", "missed"),
                      (ax[1, 1], "normal images flagged, log scale", "false alarms")):
        a_.set(title=t, xlabel="epoch", ylabel=yl)
        a_.grid(alpha=0.3)
    if min(p["ber"] for _, _, c in entries for p in c) < 0.05:      # log scale only where errors are small
        ax[0, 0].set_yscale("symlog", linthresh=1e-3)
        ax[1, 0].set_yscale("symlog", linthresh=1)
    else:
        ax[0, 0].set_title("balanced error rate at 0.5")
        ax[1, 0].set_title("defective images missed")
    ax[1, 1].set_yscale("symlog", linthresh=1)
    for a_, ticks in ((ax[0, 0], (0, 1e-3, 2e-3, 5e-3, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)),
                      (ax[1, 0], (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)),
                      (ax[1, 1], (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000))):
        if a_.get_yscale() == "symlog":                 # readable 1-2-5 labels instead of bare powers of ten
            lo, hi = a_.get_ylim()
            a_.set_yticks([t for t in ticks if lo <= t <= hi])
            a_.set_yticklabels([f"{t:g}" for t in ticks if lo <= t <= hi])
            a_.minorticks_off()
    handles, labels = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels) if len(labels) <= 6 else 5, fontsize=10,
               frameon=False)
    fig.suptitle(f"DAGM generalization: {title}", fontsize=14)
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
