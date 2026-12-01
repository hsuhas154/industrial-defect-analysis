#!/usr/bin/env python3
"""DAGM detection runs (Phase 4-3), resumable: the pilot (validation only) and the main runs.

Protocol and the rules that turn the pilot into the main settings are in
src/idefect/training/dagm_protocol.py (fixed before any run). The batch comes
from the timing test (experiments/logs/dagm/timing.json). Test images are never
loaded here.

  pilot: custom CNN and ResNet-18 (ImageNet) at 256 and 512 px, seeds 0 and 1 (8 runs).
         When the last one finishes, the size rule is applied and written to
         experiments/logs/dagm/pilot/decision.json, with a figure of every curve.
  main:  every model that did not fail, at its chosen size, seeds 0 to 4, in eager
         execution (dagm_protocol.py explains why; the pilot was compiled).

Each run is saved when it finishes; a new session skips finished runs, first
retrains the first finished run for 3 epochs (must be identical), and Ctrl+C
loses only the run in progress. One session per folder at a time.

Usage:
    python scripts/dagm_runs.py pilot              # every remaining pilot run
    python scripts/dagm_runs.py pilot --runs 4     # at most 4 runs in this session
    python scripts/dagm_runs.py main --runs 5
    python scripts/dagm_runs.py main --status      # what is done and what is next; trains nothing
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
from idefect.training import dagm_protocol as P
from idefect.training.dagm_session import Logger, SizedData, fmt, run_session, take_lock
from idefect.training.train_dagm import DagmTrainConfig
from idefect.training.train_unet import use_all_cpu_threads

ROOT = Path("experiments/logs/dagm")
SPLIT = Path("data/splits/dagm_split.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("pilot", "main"))
    ap.add_argument("--runs", type=int, default=0, help="at most this many runs in this session (0: all)")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()

    timing = json.loads((ROOT / "timing.json").read_text()) if (ROOT / "timing.json").exists() else None
    if timing is None:
        print("STOP: run scripts/dagm_timing.py first (it fixes the batch)")
        return 2
    batch = P.choose_batch(timing["results"])
    if batch is None:
        print("STOP: no batch in (64, 32) fits every pilot configuration; see timing.json")
        return 2
    pilot = P.Store(ROOT / "pilot")
    decision = pilot.read_json("decision.json")
    if a.stage == "main" and decision is None:
        print("STOP: the pilot is not complete (experiments/logs/dagm/pilot/decision.json is missing)")
        return 2
    store = pilot if a.stage == "pilot" else P.Store(ROOT / "main")
    if a.stage == "pilot":
        plan = P.pilot_runs
    else:
        sizes = {m: d["size"] for m, d in decision.items()}
        for m, d in decision.items():
            if d["size"] is None:
                print(f"{m} failed in the pilot ({d['reason']}); it has no main runs and is reported as failed")
        if all(s is None for s in sizes.values()):
            print("STOP: every model failed in the pilot")
            return 2
        plan = lambda: P.main_runs(sizes)  # noqa: E731

    if a.status:
        runs = plan()
        done = [r for r in runs if store.done(r)]
        todo = [r for r in runs if not store.done(r)]
        print(f"{a.stage}: {len(done)} of {len(runs)} runs finished" + (f"; next {todo[0].name}" if todo else ""))
        if todo:
            proj = timing.get("projection_s", {})
            left = sum(proj.get(f"{r.model}_{r.size}px_b{batch}", 0) for r in todo)
            print(f"time left about {fmt(left)} (from the timing test)")
        return 0

    lock = take_lock(store.root)
    if lock is None:
        print(f"another session is already running on {store.root}; nothing was started")
        return 4
    log = Logger(store.root / "runs.log")
    manifest = {"stage": a.stage, "epochs": P.EPOCHS, "batch": batch, "models": [list(m) for m in P.MODELS],
                "sizes": list(P.SIZES), "split_sha256": hashlib.sha256(SPLIT.read_bytes()).hexdigest(),
                "seeds": list(P.PILOT_SEEDS if a.stage == "pilot" else P.MAIN_SEEDS),
                "main_sizes": None if a.stage == "pilot" else {m: d["size"] for m, d in decision.items()},
                "compile": True if a.stage == "pilot" else P.MAIN_COMPILE}
    old = store.read_json("manifest.json")
    if old is None:
        store.write_json("manifest.json", manifest)
    elif old != json.loads(json.dumps(manifest)):
        log(f"STOP: settings differ from the first session: now {manifest}, first {old}. Nothing was trained.")
        return 2
    threads = use_all_cpu_threads()
    cfg_all = load_config("configs/neu_baseline.yaml")
    parts = split_samples(load_dagm(cfg_all.dagm.root, cfg_all.dagm.classes), SPLIT)
    del parts["test"]                                   # never loaded in this script
    log("=" * 100)
    log(f"{a.stage} session: batch {batch}, {P.EPOCHS} epochs, {threads} CPU threads; train {len(parts['train'])}, "
        f"val {len(parts['val'])} images; test not loaded")
    data = SizedData(parts, load_set)

    def config_for(run):
        return DagmTrainConfig(arch=run.arch, finetune=run.finetune, size=run.size, batch=batch, epochs=P.EPOCHS,
                               seed=run.seed, compile=(run.stage == "pilot") or P.MAIN_COMPILE)

    def after_run(run):
        if a.stage == "pilot" and all(pilot.done(r) for r in P.pilot_runs()) and pilot.read_json("decision.json") is None:
            write_decision(pilot, log)

    if a.stage == "main":
        log("main runs in eager execution (no torch.compile): reproducible across processes; the compiled pilot "
            "runs are not compared bit for bit (dagm_protocol.py)")
    code = run_session(store, plan, config_for, data, log, max_runs=a.runs, after_run=after_run)
    if code == 0 and a.stage == "pilot" and all(pilot.done(r) for r in P.pilot_runs()) \
            and pilot.read_json("decision.json") is None:
        write_decision(pilot, log)
    if code == 0 and a.stage == "main" and all(store.done(r) for r in plan()):
        summarize_main(store, log)
    return code


def write_decision(pilot, log):
    recs = pilot.records(P.pilot_runs())
    dec = P.choose_sizes(recs)
    pilot.write_json("decision.json", dec)
    log("")
    log("PILOT COMPLETE (validation only; rule fixed in dagm_protocol.py). Final weights, threshold 0.5:")
    log(f"{'model':<26} {'size':>5} {'BER seed 0 / 1':>18} {'mean BER':>9} {'mean AP':>8} {'errors 0 / 1':>13}")
    for model, d in dec.items():
        for s in ("256", "512"):
            st = d["per_seed"][s]
            log(f"{model:<26} {s:>5} {st[0]['ber']:8.4f} / {st[1]['ber']:.4f} {d['ber'][s]:9.4f} {d['ap'][s]:8.4f} "
                f"{st[0]['errors']:>5} / {st[1]['errors']}")
        log(f"CHOSEN {model}: {d['size']} px ({d['reason']})")
    figure(pilot, P.pilot_runs(), pilot.root / "pilot_curves.png", "Pilot (validation only, seeds 0 and 1)")
    log(f"saved {pilot.root / 'decision.json'} and {pilot.root / 'pilot_curves.png'}")


def summarize_main(store, log):
    runs = P.main_runs({m: d["size"] for m, d in P.Store(ROOT / "pilot").read_json("decision.json").items()})
    log("")
    log("MAIN RUNS COMPLETE (validation only; final weights, threshold 0.5)")
    out = {}
    for a_, f_ in P.MODELS:
        rs = [r for r in runs if r.arch == a_]
        if not rs:
            log(f"{P.Run('main', a_, f_, 0, 0).model:<26} failed in the pilot; no main runs")
            continue
        st = [P.final_stats(store.load(r)) for r in rs]
        out[rs[0].model] = st
        ber, apv, err = ([x[k] for x in st] for k in ("ber", "ap", "errors"))
        log(f"{rs[0].model:<26} {rs[0].size} px: BER {np.mean(ber):.4f} +- {np.std(ber, ddof=1):.4f}, "
            f"AP {np.mean(apv):.4f} +- {np.std(apv, ddof=1):.4f}, errors {np.mean(err):.1f} of 1,610")
    store.write_json("summary.json", out)
    figure(store, runs, store.root / "main_curves.png", "Main runs (validation only, five seeds)")
    log(f"saved {store.root / 'summary.json'} and {store.root / 'main_curves.png'}")


def figure(store, runs, out, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = sorted({(r.model, r.size) for r in runs})
    one_setting = len(keys) == 1           # main: one model and size, so seeds get their own colours
    colors = dict(zip(keys, ["tab:blue", "tab:cyan", "tab:red", "tab:orange"]))
    seed_colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#555555"]   # colour-blind safe
    markers = ["o", "s", "^", "D", "v"]
    fig, ax = plt.subplots(2, 2, figsize=(20, 12), layout="constrained")
    for r in runs:
        c = store.load(r)["curve"]
        ep = [p["epoch"] for p in c]
        if one_setting:
            kw = dict(color=seed_colors[r.seed % 5], lw=1.8, ls="-", marker=markers[r.seed % 5], ms=5,
                      markevery=(r.seed % 3, 3), alpha=0.9, label=f"{r.model} {r.size} px seed {r.seed}")
        else:
            kw = dict(color=colors[(r.model, r.size)], lw=1.3, ls=["-", "--", ":", "-.", (0, (5, 1))][r.seed % 5],
                      label=f"{r.model} {r.size} px seed {r.seed}")
        ax[0, 0].plot(ep, [p["ber"] for p in c], **kw)
        ax[0, 1].plot(ep, [p["ap"] for p in c], **kw)
        ax[1, 0].plot(ep, [p["fn"] for p in c], **kw)
        ax[1, 1].plot(ep, [p["fp"] for p in c], **kw)
    for a, t, yl in ((ax[0, 0], "balanced error rate at 0.5 (log scale)", "BER"),
                     (ax[0, 1], "average precision", "AP"),
                     (ax[1, 0], "defective validation images missed (of 209), log scale", "missed"),
                     (ax[1, 1], "normal validation images flagged (of 1,401), log scale", "false alarms")):
        a.set(title=t, xlabel="epoch", ylabel=yl)
        a.grid(alpha=0.3)
    ax[0, 0].set_yscale("symlog", linthresh=1e-3)
    ax[1, 0].set_yscale("symlog", linthresh=1)
    ax[1, 1].set_yscale("symlog", linthresh=1)
    handles, labels = ax[0, 0].get_legend_handles_labels()       # one legend for all panels, below them
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels) if one_setting else 4, fontsize=10,
               frameon=False)
    fig.suptitle(f"DAGM detection: {title}", fontsize=14)
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
