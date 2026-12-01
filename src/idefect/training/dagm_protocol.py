"""DAGM 2007 detection protocol (Phase 4-3): runs, rules fixed before any run, resumable storage.

Question: how well can one network tell normal from defective images across
all ten DAGM textures, does ImageNet pretraining still matter when there are
6,440 training images, and does the input need the full 512 px?

Models: the custom CNN (from scratch, 0.1 M parameters) and ResNet-18 from
ImageNet, fully fine-tuned (the cheapest of the Phase 3 transfer models within
one test image of the best). Training budget: 30 epochs, about 3,000 optimizer
steps at batch 64, the same number of steps as the Phase 3 recipe on NEU.

Pilot (validation only, seeds 0 and 1): each model at 256 px and 512 px.

Rules, fixed before the pilot runs:
  * batch: the largest of 64 and 32 whose training fits in GPU memory for
    every pilot configuration (measured by scripts/dagm_timing.py), so all
    configurations share one batch;
  * primary measure: validation balanced error rate (BER) at threshold 0.5 of
    the final weights, mean over the two seeds; average precision is reported
    alongside;
  * input size, per model: 256 px (four times cheaper) unless 512 px lowers the
    mean BER by at least max(spread of the two 256 px seeds, 0.005), about two
    missed defective images out of the 209 in validation;
  * a configuration whose final validation AP is below 0.5 has failed and
    cannot be chosen.
Main: every model that did not fail, at its chosen size, seeds 0 to 4 (a model
that failed at both sizes has no main runs and is reported as failed).

Execution of the main runs: eager (no ``torch.compile``). Found when the first
main run did not reproduce its pilot run: compiled ResNet-18 training picks one
of two kernel variants once per process at run time (24 processes with the
default settings: 19 gave one epoch-1 loss, 5 the other; the split remained with
Python's hash seed fixed, 4 and 2 of 6, and in Inductor's deterministic mode, 5
and 1 of 6 with its own pair of values), while eager training gave one value in
6 of 6 processes. The pilot runs were compiled; each is a valid run of its setting
(the variant only changes the floating-point rounding path, like a different
summation order), so the size decision stands, but main runs cannot be compared
bit for bit with them. Across main sessions the reproducibility probe still
applies, and eager runs pass it.

Every run is deterministic and saved when it finishes (checkpoint, then
record, each written atomically), so runs can be spread over sessions; a later
session first retrains the first finished run for a few epochs and must
reproduce it exactly.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

MODELS = (("custom_cnn", "full"), ("resnet18_imagenet", "full"))
SIZES = (256, 512)
PILOT_SEEDS = (0, 1)
MAIN_SEEDS = (0, 1, 2, 3, 4)
EPOCHS = 30
BATCHES = (64, 32)
MIN_GAIN = 0.005
FAIL_AP = 0.5            # a configuration whose final validation AP is below this has failed
MAIN_COMPILE = False     # eager main runs (see the module docstring)
CHECK_KEYS = ("train_loss", "auroc", "ap", "ber", "errors", "fn", "fp", "loss")


@dataclass(frozen=True)
class Run:
    stage: str          # pilot | main
    arch: str
    finetune: str
    size: int
    seed: int

    @property
    def model(self) -> str:
        return self.arch if self.arch == "custom_cnn" else f"{self.arch}_{self.finetune}"

    @property
    def name(self) -> str:
        return f"{self.stage}_{self.model}_{self.size}px_seed{self.seed}"


def pilot_runs() -> List[Run]:
    return [Run("pilot", a, f, s, seed) for a, f in MODELS for s in SIZES for seed in PILOT_SEEDS]


def main_runs(sizes: Dict[str, Optional[int]]) -> List[Run]:
    """Main runs of every model with a valid size (None: the model failed in the pilot and is left out)."""
    out = []
    for a, f in MODELS:
        size = sizes.get(Run("main", a, f, 0, 0).model)
        if size is not None:
            out += [Run("main", a, f, size, seed) for seed in MAIN_SEEDS]
    return out


def choose_batch(timing: Dict) -> Optional[int]:
    """Largest batch that fits every pilot configuration in the timing results (None if none does)."""
    for b in BATCHES:
        ok = all(timing.get(f"{Run('pilot', a, f, s, 0).model}_{s}px_b{b}", {}).get("fits", False)
                 for a, f in MODELS for s in SIZES)
        if ok:
            return b
    return None


def final_stats(rec: Dict) -> Dict:
    last = rec["curve"][-1]
    return {"ber": last["ber"], "ap": last["ap"], "auroc": last["auroc"], "errors": last["errors"],
            "fn": last["fn"], "fp": last["fp"], "best_ber": rec["best"]["ber"], "best_epoch": rec["best"]["epoch"],
            "wall_s": rec["wall_s"]}


def choose_sizes(records: Dict[str, Dict]) -> Dict:
    """Apply the size rule per model to finished pilot records (validation only)."""
    out = {}
    for a, f in MODELS:
        model = Run("pilot", a, f, 0, 0).model
        st = {s: [final_stats(records[Run("pilot", a, f, s, seed).name]) for seed in PILOT_SEEDS] for s in SIZES}
        ber = {s: float(np.mean([x["ber"] for x in st[s]])) for s in SIZES}
        ap = {s: float(np.mean([x["ap"] for x in st[s]])) for s in SIZES}
        failed = {s: any(x["ap"] < FAIL_AP for x in st[s]) for s in SIZES}
        spread = float(np.ptp([x["ber"] for x in st[256]]))
        need = max(spread, MIN_GAIN)
        gain = ber[256] - ber[512]
        if failed[256] and not failed[512]:
            size, why = 512, "256 px failed (validation AP below 0.5)"
        elif failed[512] and failed[256]:
            size, why = None, "both sizes failed"
        elif not failed[512] and gain >= need:
            size, why = 512, f"512 px lowers the BER by {gain:.4f} (>= {need:.4f})"
        else:
            size, why = 256, f"512 px changes the BER by {-gain:+.4f}; a gain of at least {need:.4f} is needed"
        out[model] = {"size": size, "reason": why, "ber": {str(s): ber[s] for s in SIZES},
                      "ap": {str(s): ap[s] for s in SIZES}, "spread_256": spread,
                      "per_seed": {str(s): st[s] for s in SIZES}}
    return out


def same_curve(a: Sequence[Dict], b: Sequence[Dict], n: Optional[int] = None) -> List[str]:
    n = min(len(a), len(b)) if n is None else n
    bad = [] if len(a) >= n and len(b) >= n else [f"length {len(a)} vs {len(b)} (need {n})"]
    for p, q in zip(a[:n], b[:n]):
        for k in CHECK_KEYS:
            if p[k] != q[k] and not (isinstance(p[k], float) and np.isnan(p[k]) and np.isnan(q[k])):
                bad.append(f"epoch {p['epoch']} {k}: {p[k]!r} vs {q[k]!r}")
    return bad


class Store:
    """Per run a checkpoint (.pt) and a record (.json); a record on disk means the run is complete."""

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

    def records(self, runs: Sequence[Run]) -> Dict[str, Dict]:
        return {r.name: self.load(r) for r in runs if self.done(r)}

    def save(self, run: Run, result: Dict) -> None:
        import torch

        rec = {k: v for k, v in result.items() if k not in ("best_state", "final_state")}
        rec.update(name=run.name, stage=run.stage, arch=run.arch, finetune=run.finetune, size=run.size, seed=run.seed)
        ck = {"final_state": {k: v.cpu() for k, v in result["final_state"].items()},
              "best_state": {k: v.cpu() for k, v in result["best_state"].items()},
              "config": result["config"], "best_epoch": result["best"]["epoch"], "run": run.name}
        for path, write in ((self.pt(run), lambda p: torch.save(ck, p)),
                            (self.js(run), lambda p: p.write_text(json.dumps(rec, indent=1)))):
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            write(tmp)
            os.replace(tmp, path)

    def read_json(self, name: str) -> Optional[Dict]:
        p = self.root / name
        return json.loads(p.read_text()) if p.exists() else None

    def write_json(self, name: str, obj: Dict) -> None:
        p = self.root / name
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1))
        os.replace(tmp, p)
