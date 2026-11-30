"""The main U-Net protocol on KolektorSDD: run plan, loss-weight choice, run statistics, resumable storage.

Settings (fixed by the pilots and checks on fold 0, validation only): width 32,
whole native-resolution canvases, corrected BCE + Dice loss, AdamW 1e-3 with
2 percent warm-up and linear decay to zero, 150 epochs, batch 4, no gradient
clipping, checkpoint = best single validation Dice (the last weights are kept
as well, as a secondary model declared now, before any test image is seen).

Stage 1, loss-weight study: Dice weight lambda in LAMBDAS on every fold, seed 0.
Stage 2: the chosen lambda with seeds 1 to 4 on every fold; with stage 1's
seed 0 that gives five seeds per fold.

Choice of lambda, fixed before stage 1 runs (validation only):
  * late Dice of a run = mean validation Dice over the last quarter of its
    checks (the learning rate is small there and the model changes slowly;
    the best single check or best 5-check average is a maximum over about
    150 noisy values and was inflated by one lucky stretch in the checks);
  * D(lambda) = mean late Dice over the folds; F(lambda) = mean false-positive
    normal images over the same checks and folds;
  * eligible: no run collapsed (3 or more consecutive checks after the first
    10 percent with no predicted defect pixel at all) and
    F(lambda) <= F(1) + FP_SLACK;
  * the eligible lambda with the highest D is chosen, unless it beats
    lambda = 1 (the equal-weight sum used in the pilots and in nnU-Net) by less
    than MARGIN; then lambda = 1 is kept, because the difference is inside the
    seed noise measured on fold 0 (two seeds: 0.022 by best 5-check average,
    0.0216 by late Dice).

Every run is a self-contained, deterministic computation: its seed fixes the
initial weights, the data order and the augmentation, cuDNN runs in
deterministic mode, and a rerun in a new process reproduces every logged
number exactly (shown by the checks). So the runs can be spread over any
number of sessions and give the same results as one uninterrupted session.
A run counts as done only when its checkpoint and its record are both on
disk (each written to a temporary file and then renamed).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

LAMBDAS = (0.0, 0.5, 1.0, 2.0)
DEFAULT_LAMBDA = 1.0
SEED_STUDY = 0
SEEDS_MAIN = (1, 2, 3, 4)
FOLDS = (0, 1, 2)
EPOCHS = 150
BATCH = 4
MARGIN = 0.02
FP_SLACK = 2.0
CHECK_KEYS = ("train_loss", "grad_norm_mean", "grad_norm_max", "dice", "iou", "loss", "fp_images", "tp_fp_fn")


@dataclass(frozen=True)
class Run:
    stage: int
    lam: float
    fold: int
    seed: int

    @property
    def name(self) -> str:
        return f"stage{self.stage}_lam{self.lam:g}_fold{self.fold}_seed{self.seed}"


def plan_runs(lam_star: Optional[float] = None) -> List[Run]:
    """Every run in order: the study (fold by fold), then, once lambda is chosen, the main seeds."""
    runs = [Run(1, lam, f, SEED_STUDY) for f in FOLDS for lam in LAMBDAS]
    if lam_star is not None:
        runs += [Run(2, lam_star, f, s) for f in FOLDS for s in SEEDS_MAIN]
    return runs


def n_total() -> int:
    return len(FOLDS) * (len(LAMBDAS) + len(SEEDS_MAIN))


# ----------------------------------------------------------------------------- run statistics

def late(curve: Sequence[Dict]) -> Dict[str, float]:
    """Mean validation Dice and false-positive images over the last quarter of the checks."""
    c = curve[int(0.75 * len(curve)):]
    return {"dice": float(np.mean([p["dice"] for p in c])), "fp": float(np.mean([p["fp_images"] for p in c]))}


def ma5(curve: Sequence[Dict]) -> Dict[str, float]:
    """Best 5-check moving average of validation Dice, and the false-positive images in that window."""
    d = np.array([p["dice"] for p in curve])
    fp = np.array([p["fp_images"] for p in curve], dtype=float)
    if len(d) < 5:
        k = int(d.argmax())
        return {"dice": float(d[k]), "fp": float(fp[k])}
    m = np.convolve(d, np.ones(5) / 5, mode="valid")
    k = int(m.argmax())
    return {"dice": float(m[k]), "fp": float(fp[k:k + 5].mean())}


def collapsed(curve: Sequence[Dict], steps: int) -> bool:
    run = 0
    for p in curve:
        if p["step"] < 0.1 * steps:
            continue
        run = run + 1 if (p["dice"] == 0 and p["fp_images"] == 0) else 0
        if run >= 3:
            return True
    return False


def run_stats(rec: Dict) -> Dict:
    c = rec["curve"]
    return {"best_dice": rec["best"]["dice"], "best_step": rec["best"]["step"], "final_dice": c[-1]["dice"],
            "late_dice": late(c)["dice"], "late_fp": late(c)["fp"], "ma5_dice": ma5(c)["dice"],
            "collapsed": collapsed(c, rec["config"]["steps"]), "wall_s": rec["wall_s"]}


def choose_lambda(records: Dict[str, Dict]) -> Dict:
    """Apply the fixed rule (module docstring) to the finished study runs."""
    table = {}
    for lam in LAMBDAS:
        st = [run_stats(records[Run(1, lam, f, SEED_STUDY).name]) for f in FOLDS]
        table[lam] = {"late_dice": float(np.mean([s["late_dice"] for s in st])),
                      "late_fp": float(np.mean([s["late_fp"] for s in st])),
                      "best_dice": float(np.mean([s["best_dice"] for s in st])),
                      "per_fold_late_dice": [s["late_dice"] for s in st],
                      "collapsed": any(s["collapsed"] for s in st)}
    ref = table[DEFAULT_LAMBDA]
    eligible = [lam for lam in LAMBDAS
                if not table[lam]["collapsed"] and table[lam]["late_fp"] <= ref["late_fp"] + FP_SLACK]
    if not eligible:
        return {"lambda": DEFAULT_LAMBDA, "table": table, "eligible": [],
                "reason": "no lambda is eligible; the default is kept"}
    top = max(eligible, key=lambda lam: table[lam]["late_dice"])
    gain = table[top]["late_dice"] - ref["late_dice"]
    if top == DEFAULT_LAMBDA:
        choice, reason = top, "lambda = 1 has the highest late Dice among the eligible values"
    elif DEFAULT_LAMBDA in eligible and gain < MARGIN:
        choice, reason = DEFAULT_LAMBDA, (f"lambda = {top:g} is best but only {gain:+.4f} above lambda = 1 "
                                          f"(< {MARGIN}), inside the seed noise; the default is kept")
    else:
        choice, reason = top, f"lambda = {top:g} beats lambda = 1 by {gain:+.4f} (>= {MARGIN}) and is eligible"
    return {"lambda": float(choice), "table": table, "eligible": eligible, "reason": reason}


def same_curve(a: Sequence[Dict], b: Sequence[Dict], n: Optional[int] = None) -> List[str]:
    """Differences between two curves in every logged value except timing (empty list: identical)."""
    n = min(len(a), len(b)) if n is None else n
    bad = [] if len(a) >= n and len(b) >= n else [f"length {len(a)} vs {len(b)} (need {n})"]
    for p, q in zip(a[:n], b[:n]):
        for k in CHECK_KEYS:
            if p[k] != q[k]:
                bad.append(f"step {p['step']} {k}: {p[k]!r} vs {q[k]!r}")
    return bad


# ----------------------------------------------------------------------------- storage

class Store:
    """One folder holds the whole protocol: per run a checkpoint (.pt) and a record (.json)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def pt(self, run: Run) -> Path:
        return self.root / "checkpoints" / f"{run.name}.pt"

    def js(self, run: Run) -> Path:
        return self.root / "runs" / f"{run.name}.json"

    def done(self, run: Run) -> bool:
        return self.js(run).exists() and self.pt(run).exists()

    def load(self, run: Run) -> Dict:
        return json.loads(self.js(run).read_text())

    def save(self, run: Run, result: Dict) -> None:
        """Checkpoint first, record second, each atomically: a record on disk means the run is complete."""
        import torch

        rec = {k: v for k, v in result.items() if k not in ("best_state", "final_state")}
        rec.update(name=run.name, stage=run.stage, lam=run.lam, fold=run.fold, seed=run.seed)
        ck = {"best_state": {k: v.cpu() for k, v in result["best_state"].items()},
              "final_state": {k: v.cpu() for k, v in result["final_state"].items()},
              "norm": result["norm"], "config": result["config"], "best_step": result["best"]["step"],
              "run": run.name}
        for path, write in ((self.pt(run), lambda p: torch.save(ck, p)),
                            (self.js(run), lambda p: p.write_text(json.dumps(rec, indent=1)))):
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            write(tmp)
            os.replace(tmp, path)

    def records(self, runs: Sequence[Run]) -> Dict[str, Dict]:
        return {r.name: self.load(r) for r in runs if self.done(r)}

    # the manifest pins what must not change between sessions
    def manifest(self) -> Optional[Dict]:
        p = self.root / "manifest.json"
        return json.loads(p.read_text()) if p.exists() else None

    def write_manifest(self, m: Dict) -> None:
        (self.root / "manifest.json").write_text(json.dumps(m, indent=1))

    def lambda_choice(self) -> Optional[Dict]:
        p = self.root / "lambda_choice.json"
        return json.loads(p.read_text()) if p.exists() else None

    def write_lambda_choice(self, ch: Dict) -> None:
        out = dict(ch, table={f"{k:g}": v for k, v in ch["table"].items()})
        (self.root / "lambda_choice.json").write_text(json.dumps(out, indent=1))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
