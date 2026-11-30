#!/usr/bin/env python3
"""Main U-Net training on KolektorSDD, resumable: 24 runs over any number of sessions.

Protocol, settings and the rule that picks the Dice weight lambda are in
src/idefect/training/unet_protocol.py (fixed before any of these runs):
stage 1 trains lambda in {0, 0.5, 1, 2} on folds 0-2 with seed 0 (12 runs);
the rule picks lambda from validation results only; stage 2 trains that
lambda with seeds 1-4 on folds 0-2 (12 runs). Test images are never loaded.

Sessions. Each run (20 to 23 minutes) is saved the moment it finishes; a new
session skips finished runs and starts the next one from its beginning. The
results are the same as one uninterrupted session, because every run is a
self-contained deterministic computation. Three guards check that:
  1. manifest.json pins the protocol, the per-fold training settings and the
     fold file; a later session refuses to continue if any of them changed;
  2. at the start of every later session a probe retrains the first finished
     run for 10 epochs and must reproduce its record exactly, or the session
     stops before training anything (this catches a changed driver, library
     or code that would alter the numbers);
  3. the stage 1 run lambda = 1, fold 0, seed 0 has the same settings as the
     pilot v2 run full_150 seed 0 (trained on 2026-11-28 in another process),
     so its whole curve must equal that log; the same for seed 1 if lambda = 1
     is chosen.

Interrupting (Ctrl+C) loses only the run in progress; finished runs stay.
Only one session can run at a time (a lock file in the run folder).

Usage:
    python scripts/unet_main.py --runs 8          # one part: the next 8 runs, then stop
    python scripts/unet_main.py                   # every remaining run
    python scripts/unet_main.py --stop-after-study   # stop once the lambda study is complete
    python scripts/unet_main.py --status          # what is done, what is next; trains nothing
    python scripts/unet_main.py --summary-only    # tables and figures from finished runs
    python scripts/unet_main.py --smoke           # a few minutes, tiny runs, separate folder
"""

import _bootstrap  # noqa: F401

import argparse
import faulthandler
import gc
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from idefect.config import load_config
from idefect.data.kolektor import load_kolektorsdd
from idefect.data.kolektor_seg import fold_samples, load_seg, norm_stats
from idefect.training import unet_protocol as P
from idefect.training.train_unet import UNetTrainConfig, train_unet, use_all_cpu_threads

CANVAS = (1296, 512)
FOLDS_FILE = Path("data/splits/kolektorsdd_folds.json")
PILOT = Path("experiments/logs/unet_pilot/20261128-165343")
CODE = ["src/idefect/training/train_unet.py", "src/idefect/training/unet_protocol.py",
        "src/idefect/models/unet.py", "src/idefect/data/kolektor_seg.py", "src/idefect/data/kolektor.py",
        "scripts/unet_main.py"]
PROBE_CHECKS = 10
SEC_PER_STEP = 0.1675          # measured on fold 0 (1,204 s for 7,200 steps), used until runs are done


def fmt(sec):
    sec = int(round(sec))
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def env_fingerprint():
    drv = None
    for exe in ("nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"):
        try:
            out = subprocess.run([exe, "--query-gpu=driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=30).stdout.strip()
            if out:
                drv = out
                break
        except (OSError, subprocess.SubprocessError):
            pass
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0), "driver": drv, "numpy": np.__version__,
            "python": platform.python_version()}


class Folds:
    """Train and validation images of one fold at a time on the GPU (the test images are never loaded)."""

    def __init__(self, samples, folds, device):
        self.samples, self.folds, self.device = samples, folds, device
        self.fold, self.train, self.val = None, None, None
        self.sizes = {f: len(fold_samples(samples, folds[f])["train"]) for f in P.FOLDS}

    def get(self, fold):
        if fold != self.fold:
            self.train = self.val = None
            gc.collect()
            torch.cuda.empty_cache()
            parts = fold_samples(self.samples, self.folds[fold])
            self.train = load_seg(parts["train"], CANVAS, self.device)
            self.val = load_seg(parts["val"], CANVAS, self.device)
            norm_stats(self.train)          # once per fold, on a nearly empty GPU
            self.fold = fold
        return self.train, self.val


def fold_settings(n_train, smoke):
    epoch = math.ceil(n_train / P.BATCH)
    if smoke:
        return {"steps": 6, "val_every": 3}
    return {"steps": P.EPOCHS * epoch, "val_every": epoch}


def run_config(run, sizes, smoke):
    return UNetTrainConfig(mode="full", batch=P.BATCH, dice_weight=run.lam, seed=run.seed,
                           **fold_settings(sizes[run.fold], smoke))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", type=int, default=0, help="train at most this many runs in this session (0: all)")
    p.add_argument("--stop-after-study", action="store_true", help="do not start stage 2 in this session")
    p.add_argument("--status", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", default=None)
    p.add_argument("--config", default="configs/neu_baseline.yaml")
    a = p.parse_args()

    out = Path(a.out or ("experiments/logs/unet_main_smoke" if a.smoke else "experiments/logs/unet_main"))
    store = P.Store(out)
    import fcntl
    if not a.status:                    # --status only reads, so it works while a part is running
        lock = open(out / ".session.lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)    # released by the system when the process ends
        except BlockingIOError:
            print(f"another session is already running on {out}; nothing was started", flush=True)
            return 4
    logf = None if a.status else open(out / "main.log", "a")

    def log(msg=""):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        if logf:
            logf.write(line + "\n")
            logf.flush()

    samples = load_kolektorsdd(load_config(a.config).kolektorsdd.root)
    folds = json.loads(FOLDS_FILE.read_text())["folds"]
    dev = torch.device("cuda")
    data = Folds(samples, folds, dev)

    # ---- manifest: what must stay the same across sessions
    manifest = {"protocol": {"lambdas": list(P.LAMBDAS), "default_lambda": P.DEFAULT_LAMBDA,
                             "seed_study": P.SEED_STUDY, "seeds_main": list(P.SEEDS_MAIN), "folds": list(P.FOLDS),
                             "epochs": P.EPOCHS, "margin": P.MARGIN, "fp_slack": P.FP_SLACK, "smoke": a.smoke},
                "canvas": list(CANVAS), "folds_sha256": P.file_sha256(FOLDS_FILE), "train_sizes": data.sizes,
                "configs": {f: {k: v for k, v in asdict(run_config(P.Run(1, 1.0, f, 0), data.sizes, a.smoke)).items()
                                if k not in ("dice_weight", "seed")} for f in P.FOLDS}}
    env = None if a.status else env_fingerprint()     # --status never touches the GPU (a part may be training)
    code = {c: P.file_sha256(Path(c)) for c in CODE}
    old = store.manifest()
    if old is None and a.status:
        print(f"nothing has been started in {out} yet", flush=True)
        return 0
    if old is None:
        store.write_manifest({**manifest, "env": env, "code_sha256": code, "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    else:
        fixed = {k: old[k] for k in manifest}
        if json.loads(json.dumps(manifest)) != fixed:
            log("STOP: the protocol, the training settings or the fold file differ from the first session:")
            for k in manifest:
                if json.loads(json.dumps(manifest[k])) != old[k]:
                    log(f"  {k}: now {json.dumps(manifest[k])[:300]}  first {json.dumps(old[k])[:300]}")
            log("Runs from different settings cannot be mixed. Nothing was trained.")
            return 2

    def plan():
        ch = store.lambda_choice()
        return P.plan_runs(ch["lambda"] if ch else None)

    def update_choice():
        study = P.plan_runs()
        if not all(store.done(r) for r in study):
            return None
        ch = P.choose_lambda(store.records(study))
        saved = store.lambda_choice()
        if saved is None:
            store.write_lambda_choice(ch)
            log("")
            log("LAMBDA STUDY COMPLETE (validation only; rule fixed in unet_protocol.py)")
            log(f"{'lambda':>6} {'late Dice per fold':>28} {'mean':>7} {'late FP':>8} {'best Dice':>9} {'collapse':>8}")
            for lam, t in ch["table"].items():
                log(f"{lam:6g} {', '.join(f'{x:.4f}' for x in t['per_fold_late_dice']):>28} {t['late_dice']:7.4f} "
                    f"{t['late_fp']:8.2f} {t['best_dice']:9.4f} {'yes' if t['collapsed'] else 'no':>8}")
            log(f"CHOSEN lambda = {ch['lambda']:g}: {ch['reason']}")
            figures_study(store, out)
        elif saved["lambda"] != ch["lambda"]:
            log(f"STOP: lambda_choice.json says {saved['lambda']:g} but the records give {ch['lambda']:g}")
            raise SystemExit(2)
        return ch

    def status():
        pl = plan()
        done = [r for r in pl if store.done(r)]
        todo = [r for r in pl if not store.done(r)]
        ch = store.lambda_choice()
        log(f"{len(done)} of {P.n_total()} runs finished"
            + (f"; lambda chosen: {ch['lambda']:g}" if ch else "; lambda not chosen yet (stage 1 not complete)"))
        if todo:
            spr = sec_per_step()
            left = sum(run_config(r, data.sizes, a.smoke).steps * spr for r in todo)
            missing = 0.0 if ch else sum(run_config(r, data.sizes, a.smoke).steps * spr for r in P.plan_runs(1.0)[len(pl):])
            log(f"next: {todo[0].name}; time left about {fmt(left + missing)}"
                + (" (stage 2 estimated)" if not ch else ""))
        return done, todo

    def sec_per_step():
        recs = [store.load(r) for r in plan() if store.done(r)]
        return float(np.mean([r["wall_s"] / r["config"]["steps"] for r in recs])) if recs else SEC_PER_STEP

    if a.status:
        status()
        return 0
    log("=" * 100)
    log(f"session start in {out}; {env['gpu']}, driver {env['driver']}, torch {env['torch']}, cuDNN {env['cudnn']}")
    if old is not None:
        for k in env:
            if old["env"].get(k) != env[k]:
                log(f"note: {k} changed since the first session ({old['env'].get(k)} -> {env[k]}); the probe decides")
        for c in code:
            if old["code_sha256"].get(c) != code[c]:
                log(f"note: {c} changed since the first session; the probe decides")
    update_choice()
    if a.summary_only:
        summary(store, out, log)
        return 0

    threads = use_all_cpu_threads()
    log(f"{threads} CPU threads; train sizes per fold {data.sizes}; test images never loaded")
    done, todo = status()
    if not todo:
        summary(store, out, log)
        return 0

    try:
        # ---- probe: a later session must reproduce the first finished run exactly
        if done:
            ref_run = done[0]
            rec = store.load(ref_run)
            cfg = run_config(ref_run, data.sizes, a.smoke)
            n = min(PROBE_CHECKS, len(rec["curve"]))
            cfg.stop_at = n * cfg.val_every
            log(f"probe: retraining {ref_run.name} for {n} checks; it must equal the saved record exactly")
            # no local references to the fold tensors, so a fold switch frees them before the next fold loads
            r = train_unet(cfg, *data.get(ref_run.fold), dev, log=log)
            bad = P.same_curve(r["curve"], rec["curve"], n)
            del r
            if bad:
                log("STOP: the probe differs from the saved run, so this session would not continue the same")
                log("computation (a driver, library or code change?). Nothing was trained. First differences:")
                for b in bad[:10]:
                    log("  " + b)
                return 3
            log(f"probe identical: {n} checks x {len(P.CHECK_KEYS)} logged values; continuing")

        trained, t_session = 0, time.perf_counter()
        while True:
            todo = [r for r in plan() if not store.done(r)]
            if not todo:
                break
            run = todo[0]
            if a.runs and trained >= a.runs:
                log(f"part complete: {trained} runs this session ({fmt(time.perf_counter() - t_session)})")
                break
            if run.stage == 2 and a.stop_after_study:
                log("lambda study complete; stopping before stage 2 as asked (--stop-after-study)")
                break
            cfg = run_config(run, data.sizes, a.smoke)
            n_done = sum(store.done(r) for r in plan())
            log(f"=== run {n_done + 1}/{P.n_total()}: {run.name} (lambda {run.lam:g}, fold {run.fold}, seed {run.seed}, "
                f"{cfg.steps} steps) ===")
            best = {"dice": -1.0}
            last = {"t": 0.0}

            def on_val(pt, cfg=cfg, run=run, best=best, last=last):
                new = pt["dice"] > best["dice"]
                if new:
                    best.update(pt)
                if new or pt["wall_s"] - last["t"] >= 60 or pt["step"] == cfg.steps:
                    last["t"] = pt["wall_s"]
                    eta = pt["wall_s"] * (cfg.steps - pt["step"]) / pt["step"]
                    print(f"[{time.strftime('%H:%M:%S')}] {run.name} step {pt['step']:>5}/{cfg.steps} "
                          f"ep {pt['epochs']:6.1f} {fmt(pt['wall_s']):>6} | train {pt['train_loss']:.4f} | "
                          f"val dice {pt['dice']:.4f} fp-img {pt['fp_images']}/{pt['normal_images']} | "
                          f"best {best['dice']:.4f} @ {best['step']}{' NEW' if new else ''} | ETA {fmt(eta)}", flush=True)

            r = train_unet(cfg, *data.get(run.fold), dev, log=log, on_val=on_val)
            store.save(run, r)
            trained += 1
            s = P.run_stats(store.load(run))
            log(f"{run.name} saved in {fmt(r['wall_s'])}: best Dice {s['best_dice']:.4f} at step {s['best_step']}, "
                f"late Dice {s['late_dice']:.4f}, late FP {s['late_fp']:.2f}, final {s['final_dice']:.4f}"
                f"{', COLLAPSED' if s['collapsed'] else ''}")
            del r
            if not a.smoke and not cross_check(run, store, log):
                return 3
            if run.stage == 1:
                update_choice()
            status()
    except KeyboardInterrupt:
        faulthandler.cancel_dump_traceback_later()
        log("interrupted: the run in progress is discarded and restarts from its beginning next time; "
            "every finished run is saved")
        return 130

    if all(store.done(r) for r in plan()) and store.lambda_choice():
        summary(store, out, log)
    return 0


def cross_check(run, store, log):
    """Runs with exactly the settings of a pilot v2 run must reproduce its whole log (another day, another process)."""
    if not (run.fold == 0 and run.lam == 1.0 and run.seed in (0, 1)):
        return True
    ref = PILOT / f"full_150_s{run.seed}.json"
    if not ref.exists():
        log(f"cross-check skipped: {ref} not found")
        return True
    want = json.loads(ref.read_text())
    got = store.load(run)
    bad = P.same_curve(got["curve"], want["curve"], len(want["curve"]))
    if bad:
        log(f"STOP: {run.name} differs from the pilot v2 run with the same settings ({ref}):")
        for b in bad[:10]:
            log("  " + b)
        return False
    log(f"cross-check: {run.name} equals pilot v2 full_150 seed {run.seed} in all {len(want['curve'])} checks "
        f"x {len(P.CHECK_KEYS)} values (trained in another process on another day)")
    return True


# ----------------------------------------------------------------------------- summary and figures

def summary(store, out, log):
    ch = store.lambda_choice()
    if ch is None:
        log("summary: the lambda study is not complete yet")
        return
    lam = ch["lambda"]
    runs = [P.Run(1, lam, f, P.SEED_STUDY) for f in P.FOLDS] + [P.Run(2, lam, f, s) for f in P.FOLDS for s in P.SEEDS_MAIN]
    if not all(store.done(r) for r in runs):
        log(f"summary: {sum(store.done(r) for r in runs)} of {len(runs)} runs with lambda {lam:g} finished")
        return
    rows = {}
    log("")
    log(f"MAIN RESULT, lambda {lam:g}, validation only (5 seeds per fold)")
    log(f"{'fold':>4} {'best Dice mean +- sd':>22} {'late Dice mean +- sd':>22} {'final Dice':>11} {'late FP':>8}")
    for f in P.FOLDS:
        st = [P.run_stats(store.load(r)) for r in runs if r.fold == f]
        rows[f] = st
        b, l_ = [s["best_dice"] for s in st], [s["late_dice"] for s in st]
        log(f"{f:>4} {np.mean(b):12.4f} +- {np.std(b, ddof=1):.4f} {np.mean(l_):12.4f} +- {np.std(l_, ddof=1):.4f} "
            f"{np.mean([s['final_dice'] for s in st]):11.4f} {np.mean([s['late_fp'] for s in st]):8.2f}")
    (out / "summary.json").write_text(json.dumps({"lambda": lam, "lambda_choice": ch["reason"],
                                                  "per_fold": {f: st for f, st in rows.items()}}, indent=1))
    figures_main(store, out, lam)
    log(f"saved {out / 'summary.json'}, {out / 'main_curves.png'} and {out / 'main_summary.png'}")


def _smooth(x, k=5):
    x = np.asarray(x, float)
    return np.convolve(x, np.ones(k) / k, "valid") if len(x) >= k else x


def figures_study(store, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(zip(P.LAMBDAS, ["tab:purple", "tab:orange", "tab:blue", "tab:green"]))
    fig, axes = plt.subplots(len(P.FOLDS), 2, figsize=(22, 6.5 * len(P.FOLDS)), squeeze=False, layout="constrained")
    for f, row in zip(P.FOLDS, axes):
        for lam in P.LAMBDAS:
            c = store.load(P.Run(1, lam, f, P.SEED_STUDY))["curve"]
            ep = [pt["epochs"] for pt in c]
            d = [pt["dice"] for pt in c]
            k = len(ep) - len(_smooth(d))
            row[0].plot(ep, d, color=colors[lam], lw=0.5, alpha=0.3)
            row[0].plot(ep[k:], _smooth(d), color=colors[lam], lw=1.8, label=f"lambda {lam:g}")
            row[1].plot(ep[k:], _smooth([pt["fp_images"] for pt in c]), color=colors[lam], lw=1.6, label=f"lambda {lam:g}")
        row[0].axvspan(0.75 * P.EPOCHS, P.EPOCHS, color="grey", alpha=0.1)
        row[0].set(title=f"fold {f}: validation Dice (thin: every check; thick: 5-check average; shaded: last quarter)",
                   xlabel="epochs", ylabel="validation Dice", ylim=(0, 0.9))
        row[1].set(title=f"fold {f}: normal validation images with any predicted defect pixel (5-check average)",
                   xlabel="epochs", ylabel="false-positive images")
        for ax in row:
            ax.grid(alpha=0.3)
            ax.legend(fontsize=9)
    fig.suptitle("Stage 1, loss-weight study (Dice weight lambda), seed 0, validation only", fontsize=14)
    fig.savefig(out / "study_curves.png", dpi=150)
    plt.close(fig)


def figures_main(store, out, lam):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seeds = (P.SEED_STUDY,) + P.SEEDS_MAIN
    run = lambda f, s: P.Run(1 if s == P.SEED_STUDY else 2, lam, f, s)
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(len(P.FOLDS), 2, figsize=(22, 6.5 * len(P.FOLDS)), squeeze=False, layout="constrained")
    for f, row in zip(P.FOLDS, axes):
        for i, s in enumerate(seeds):
            c = store.load(run(f, s))["curve"]
            ep = [pt["epochs"] for pt in c]
            d = _smooth([pt["dice"] for pt in c])
            row[0].plot(ep[len(ep) - len(d):], d, color=cmap(i / len(seeds)), lw=1.5, label=f"seed {s}")
            fp = _smooth([pt["fp_images"] for pt in c])
            row[1].plot(ep[len(ep) - len(fp):], fp, color=cmap(i / len(seeds)), lw=1.4, label=f"seed {s}")
        row[0].set(title=f"fold {f}: validation Dice, 5-check average", xlabel="epochs", ylabel="validation Dice", ylim=(0, 0.9))
        row[1].set(title=f"fold {f}: false-positive normal validation images, 5-check average", xlabel="epochs",
                   ylabel="false-positive images")
        for ax in row:
            ax.grid(alpha=0.3)
            ax.legend(fontsize=9)
    fig.suptitle(f"Main runs, lambda {lam:g}, five seeds per fold, validation only", fontsize=14)
    fig.savefig(out / "main_curves.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5), layout="constrained")
    for ax, key, title in zip(axes, ("best_dice", "late_dice", "late_fp"),
                              ("best validation Dice (checkpoint)", "mean Dice over the last quarter",
                               "false-positive normal images, last quarter")):
        ticks = []
        for f in P.FOLDS:
            v = [P.run_stats(store.load(run(f, s)))[key] for s in seeds]
            # seeds side by side (never on top of each other); mean and sd in the axis label, not on the points
            xs = [f + (i - (len(seeds) - 1) / 2) * 0.07 for i in range(len(seeds))]
            ax.scatter(xs, v, s=60, c=[cmap(i / len(seeds)) for i in range(len(seeds))], edgecolors="k", zorder=2)
            ax.plot([f - 0.25, f + 0.25], [np.mean(v)] * 2, color="k", lw=2, zorder=1)
            ticks.append(f"fold {f}\nmean {np.mean(v):.3f}, sd {np.std(v, ddof=1):.3f}")
        ax.set_xticks(list(P.FOLDS))
        ax.set_xticklabels(ticks)
        ax.set_xlim(-0.5, len(P.FOLDS) - 0.5)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(handles=[plt.Line2D([], [], ls="", marker="o", color=cmap(i / len(seeds)), mec="k", label=f"seed {s}")
                            for i, s in enumerate(seeds)], fontsize=9)
    fig.suptitle(f"Main runs, lambda {lam:g}: each point one seed, bar the mean (validation only)", fontsize=13)
    fig.savefig(out / "main_summary.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    if "--smoke" in sys.argv and "--keep" not in sys.argv:
        shutil.rmtree("experiments/logs/unet_main_smoke", ignore_errors=True)
    sys.argv = [x for x in sys.argv if x != "--keep"]
    raise SystemExit(main())
