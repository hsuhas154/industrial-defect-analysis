"""Resumable sessions for the DAGM runs: lock, reproducibility probe, run-by-run saving, Ctrl+C safety.

A session trains the next unfinished runs of a plan, at most ``max_runs`` of
them, saving each the moment it finishes. If any run is already finished, the
session first retrains the first finished one for ``probe_epochs`` epochs and
stops unless every logged value is identical (a changed driver, library or code
would otherwise mix two computations). Only one session can use a folder at a
time. Ctrl+C discards only the run in progress.
"""

from __future__ import annotations

import faulthandler
import fcntl
import gc
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from idefect.training import dagm_protocol as P
from idefect.training.train_dagm import DagmTrainConfig, train_dagm


def fmt(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


class Logger:
    def __init__(self, path: Path):
        self.f = open(path, "a")

    def __call__(self, msg: str = "") -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def take_lock(folder: Path):
    lock = open(folder / ".session.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return None
    return lock


class SizedData:
    """Training and validation sets at one size at a time (the test set is never loaded here)."""

    def __init__(self, parts: Dict, loader: Callable):
        self.parts, self.loader = parts, loader
        self.size, self.train, self.val = None, None, None

    def get(self, size: int):
        if size != self.size:
            self.train = self.val = None
            gc.collect()
            self.train = self.loader(self.parts["train"], size)
            self.val = self.loader(self.parts["val"], size)
            self.size = size
        return self.train, self.val

    def get_for(self, run):
        return self.get(run.size)


class FoldData:
    """Cross-validation folds: run.fold is held out (it is the run's validation set), the rest is training.

    Every image of the pool is decoded once per size and kept; a fold's two sets are cut from it per run.
    """

    def __init__(self, samples, fold: np.ndarray, loader: Callable):
        self.samples, self.fold, self.loader = list(samples), np.asarray(fold), loader
        self.full: Dict[int, object] = {}
        self.key, self.pair = None, None

    def get_for(self, run):
        from idefect.data.dagm_cls import subset

        key = (run.size, run.fold)
        if key != self.key:
            self.pair = None
            gc.collect()
            if run.size not in self.full:
                self.full[run.size] = self.loader(self.samples, run.size)
            full = self.full[run.size]
            self.pair = (subset(full, self.fold != run.fold), subset(full, self.fold == run.fold))
            self.key = key
        return self.pair


def run_session(store: P.Store, plan: Callable[[], List], config_for: Callable[[object], DagmTrainConfig],
                data, log: Logger, max_runs: int = 0, probe_epochs: int = 3,
                cross_check: Optional[Callable[[P.Run, Dict], List[str]]] = None,
                after_run: Optional[Callable[[P.Run], None]] = None, device: Optional[torch.device] = None,
                pretrained: bool = True) -> int:
    dev = device or torch.device("cuda")
    done = [r for r in plan() if store.done(r)]
    todo = [r for r in plan() if not store.done(r)]
    log(f"{len(done)} of {len(done) + len(todo)} runs finished" + (f"; next {todo[0].name}" if todo else ""))
    if not todo:
        return 0
    try:
        if done:
            ref = done[0]
            rec = store.load(ref)
            cfg = config_for(ref)
            n = min(probe_epochs, len(rec["curve"]))
            steps = n * (len(data.get_for(ref)[0]) // cfg.batch)
            cfg.stop_after_steps = steps
            log(f"probe: retraining {ref.name} for {n} epochs; it must equal the saved record exactly")
            r = train_dagm(cfg, *data.get_for(ref), dev, log=log, pretrained=pretrained)
            bad = P.same_curve(r["curve"], rec["curve"], n)
            del r
            if bad:
                log("STOP: the probe differs from the saved run, so this session would not continue the same "
                    "computation. Nothing was trained. First differences:")
                for b in bad[:10]:
                    log("  " + b)
                return 3
            log(f"probe identical: {n} epochs x {len(P.CHECK_KEYS)} logged values")
        trained, t_session = 0, time.perf_counter()
        while True:
            todo = [r for r in plan() if not store.done(r)]
            if not todo:
                break
            if max_runs and trained >= max_runs:
                log(f"part complete: {trained} runs this session ({fmt(time.perf_counter() - t_session)})")
                break
            run = todo[0]
            cfg = config_for(run)
            n_done = sum(store.done(r) for r in plan())
            log(f"=== run {n_done + 1}/{len(plan())}: {run.name} ({cfg.epochs} epochs, batch {cfg.batch}) ===")

            def on_val(pt, run=run, cfg=cfg):
                eta = pt["wall_s"] / pt["epoch"] * (cfg.epochs - pt["epoch"])
                print(f"[{time.strftime('%H:%M:%S')}] {run.name} ep {pt['epoch']:>3}/{cfg.epochs} {fmt(pt['wall_s']):>6} | "
                      f"train {pt['train_loss']:.4f} | val AP {pt['ap']:.4f} AUROC {pt['auroc']:.4f} BER {pt['ber']:.4f} "
                      f"errors {pt['errors']} (missed {pt['fn']}, false {pt['fp']}) | ETA {fmt(eta)}", flush=True)

            r = train_dagm(cfg, *data.get_for(run), dev, log=log, on_val=on_val, pretrained=pretrained)
            store.save(run, r)
            trained += 1
            s = P.final_stats(store.load(run))
            log(f"{run.name} saved in {fmt(r['wall_s'])}: final val AP {s['ap']:.4f}, BER {s['ber']:.4f}, "
                f"errors {s['errors']} (missed {s['fn']}, false {s['fp']}); peak GPU {r['peak_gpu_gb']:.2f} GB")
            del r
            if cross_check:
                bad = cross_check(run, store.load(run))
                if bad:
                    log(f"STOP: {run.name} differs from the run it must reproduce:")
                    for b in bad[:10]:
                        log("  " + b)
                    return 3
            if after_run:
                after_run(run)
    except KeyboardInterrupt:
        faulthandler.cancel_dump_traceback_later()
        log("interrupted: the run in progress is discarded and restarts from its beginning next time; "
            "every finished run is saved")
        return 130
    return 0
