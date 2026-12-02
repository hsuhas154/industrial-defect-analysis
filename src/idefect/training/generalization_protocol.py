"""Generalization study (Phase 4-4): runs, rules fixed before any run, cross-validation folds, statistics.

Two questions left open by Phase 4-3 (DAGM detection), plus the cross-dataset
question of the project plan (do NEU-developed pipelines carry over to DAGM?).

Study 1, starting weights. ResNet-18 (torchvision, the network of Phase 4-3),
the Phase 4-3 recipe, split and input size (256 px), three starting points:
  * random:   no pretraining (He initialization); every layer learns at the
              full learning rate (backbone_lr_mult 1.0: there is nothing to
              preserve);
  * imagenet: the Phase 4-3 main runs, reused as they are;
  * neu:      the Phase 3 ResNet-18 that was fine-tuned from ImageNet on NEU
              (experiments/results/resnet18_imagenet_full.pt, SHA-256 pinned
              below); its 6-class head is replaced by a new 2-class head and
              pretrained layers learn 10 times slower, exactly as for imagenet.
  Random weights may need a longer budget than 30 epochs, so a pilot decides it
  (validation only, seeds 0 and 1, budgets 30, 60 and 120 epochs). Rule: start
  from the shortest budget that did not fail; a longer budget replaces it only
  if it lowers the mean validation balanced error rate (BER, final weights,
  threshold 0.5) by at least max(spread of the current budget's two seeds,
  0.005). A budget with final validation AP below 0.5 has failed; if all fail,
  random has no main runs and is reported as failed. Main: random at its budget
  and neu at 30 epochs, seeds 0 to 4. Linear probes on frozen features (the
  three starting points, no fine-tuning) measure what each brings before any
  training on DAGM. Comparison on the test set (once, after thresholds from
  validation by the Phase 4-3 rule): mean +- sd over the five seeds, every seed
  listed, Welch's t-test; nothing is chosen from the test result.

Study 2, input size. Phase 4-3 kept 256 px by a near tie, and its test errors
suggested that 512 px might find the small defects of classes 5 and 8. The test
set has been seen, so the question is answered without it: 5-fold
cross-validation on the official Train side (8,050 images; folds stratified by
class and defect flag, data/splits/dagm_train_cv5.json), ResNet-18 from
ImageNet, the Phase 4-3 recipe at 256 and at 512 px, seeds 0 and 1. Every
Train-side image is predicted once per seed and size by a model that never saw
it (final weights, threshold 0.5: no choice is made on the held-out fold).
  * Hypothesis (stated before the runs): at 512 px fewer defective images of
    classes 5 and 8 are missed. Test: exact two-sided McNemar test on those
    images, per seed (paired: the same image, the same fold, the same seed).
    Supported only if 512 px misses fewer in both seeds with p < 0.05 in both.
  * Also reported: every class, false alarms, BER and AP of the out-of-fold
    predictions, the same McNemar test on all images.
  * The fold models are also scored on the test set, reported as a check made
    after the hypothesis came from test errors, not as an unbiased estimate.

Execution: eager (Phase 4-3 found compiled ResNet-18 irreproducible across
processes), batch 64, deterministic; runs are saved when they finish and a
later session must first reproduce a finished run.

AMENDMENT (2026-12-02, written after pilot 1 and before any run of pilot 2).
Pilot 1 (random weights, every layer at learning rate 1e-3) failed at all three
budgets (mean validation AP 0.198, 0.247, 0.315). Diagnosis on validation and
training logs: an optimization failure, not only an absence of pretraining. The
training loss stayed at 0.32 to 0.39, close to the 0.386 of a model that knows
only the defect prior (the ImageNet runs reach 0.0025), runs fell back to
"everything normal" for 7 to 52 epochs, and learning began only when the
decaying learning rate fell to about 1e-4. The design had also changed two
things at once: the random arm's backbone learned at 1e-3, the pretrained arms'
backbones at 1e-4. Pilot 2 therefore trains random weights with the exact
ImageNet recipe (backbone_lr_mult 0.1: backbone 1e-4, new head 1e-3), so only
the starting weights differ, with the same budgets, seeds and rule. Pilot 1
stays on record as the original result. Random weights get main runs if pilot 1
or, failing that, pilot 2 chooses a budget; both pilots are reported.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from idefect.training import dagm_protocol as DP

ARCH = "resnet18_imagenet"
FINETUNE = "full"
SIZE = 256                          # Study 1 (the Phase 4-3 choice for ResNet-18)
INITS = ("random", "imagenet", "neu")
NEU_CHECKPOINT = "experiments/results/resnet18_imagenet_full.pt"
NEU_SHA256 = "46d71ffa5fc4ced2b23ed706c9414cfe798d8ce50e8b7aef875195b6baaa3efb"
BACKBONE_MULT = {"random": 1.0, "imagenet": 0.1, "neu": 0.1}
PRETRAINED_EPOCHS = DP.EPOCHS       # 30, the Phase 4-3 budget
SCRATCH_BUDGETS = (30, 60, 120)
PILOT_SEEDS = (0, 1)
MAIN_SEEDS = DP.MAIN_SEEDS          # 0 to 4
MIN_GAIN = 0.005
FAIL_AP = DP.FAIL_AP
CV_K = 5
CV_SPLIT_SEED = 0
CV_FILE = "data/splits/dagm_train_cv5.json"
CV_SIZES = (256, 512)
CV_SEEDS = (0, 1)
HYPOTHESIS_CLASSES = (5, 8)
ALPHA = 0.05


PILOT2_MULT = 0.1                   # amendment: random weights with the ImageNet recipe's learning rates


@dataclass(frozen=True)
class GRun:
    stage: str          # scratch_pilot | scratch_pilot2 | init | cv
    init: str           # random | imagenet | neu
    size: int
    epochs: int
    seed: int
    fold: int = -1      # cv only: the held-out fold
    lr_mult: Optional[float] = None     # backbone learning-rate multiplier when not the default of its init

    @property
    def model(self) -> str:
        return f"resnet18_{self.init}"

    @property
    def name(self) -> str:
        fold = f"_fold{self.fold}" if self.fold >= 0 else ""
        mult = f"_mult{self.lr_mult:g}" if self.lr_mult is not None else ""
        return f"{self.stage}_{self.model}{mult}_{self.size}px_{self.epochs}ep{fold}_seed{self.seed}"


def mult_of(run: GRun) -> float:
    return run.lr_mult if run.lr_mult is not None else BACKBONE_MULT[run.init]


def scratch_pilot_runs() -> List[GRun]:
    return [GRun("scratch_pilot", "random", SIZE, e, s) for e in SCRATCH_BUDGETS for s in PILOT_SEEDS]


def scratch_pilot2_runs() -> List[GRun]:
    return [GRun("scratch_pilot2", "random", SIZE, e, s, lr_mult=PILOT2_MULT) for e in SCRATCH_BUDGETS
            for s in PILOT_SEEDS]


def random_arm(dec1: Optional[Dict], dec2: Optional[Dict]):
    """(epochs, lr_mult) of the random-weights main runs, None if both pilots failed; raises if undecided."""
    if dec1 is None:
        raise ValueError("pilot 1 is not complete")
    if dec1["epochs"] is not None:
        return dec1["epochs"], None
    if dec2 is None:
        raise ValueError("pilot 1 failed and pilot 2 is not complete")
    return (dec2["epochs"], PILOT2_MULT) if dec2["epochs"] is not None else None


def init_runs(random_epochs: Optional[int], random_mult: Optional[float] = None) -> List[GRun]:
    """Study 1 main runs: random at its pilot budget (none if it failed), neu at the Phase 4-3 budget."""
    out = [] if random_epochs is None else [GRun("init", "random", SIZE, random_epochs, s, lr_mult=random_mult)
                                            for s in MAIN_SEEDS]
    return out + [GRun("init", "neu", SIZE, PRETRAINED_EPOCHS, s) for s in MAIN_SEEDS]


def init_plan(dec1: Optional[Dict], dec2: Optional[Dict]) -> List[GRun]:
    arm = random_arm(dec1, dec2)
    return init_runs(*arm) if arm else init_runs(None)


def cv_runs() -> List[GRun]:
    """Seed 0 for every fold and both sizes first, so a partial study is already a paired comparison."""
    return [GRun("cv", "imagenet", size, PRETRAINED_EPOCHS, seed, fold)
            for seed in CV_SEEDS for fold in range(CV_K) for size in CV_SIZES]


def choose_budget(records: Dict[str, Dict], stage: str = "scratch_pilot", lr_mult: Optional[float] = None) -> Dict:
    """Apply the budget rule to finished scratch pilot records (validation only)."""
    st = {e: [DP.final_stats(records[GRun(stage, "random", SIZE, e, s, lr_mult=lr_mult).name]) for s in PILOT_SEEDS]
          for e in SCRATCH_BUDGETS}
    ber = {e: float(np.mean([x["ber"] for x in st[e]])) for e in SCRATCH_BUDGETS}
    ap = {e: float(np.mean([x["ap"] for x in st[e]])) for e in SCRATCH_BUDGETS}
    failed = {e: any(x["ap"] < FAIL_AP for x in st[e]) for e in SCRATCH_BUDGETS}
    steps = []
    valid = [e for e in SCRATCH_BUDGETS if not failed[e]]
    chosen = valid[0] if valid else None
    for e in valid[1:]:
        need = max(float(np.ptp([x["ber"] for x in st[chosen]])), MIN_GAIN)
        gain = ber[chosen] - ber[e]
        ok = gain >= need
        steps.append(f"{e} against {chosen} epochs: BER {ber[chosen]:.4f} -> {ber[e]:.4f}, gain {gain:+.4f}, "
                     f"needed {need:.4f}: {'taken' if ok else 'not taken'}")
        if ok:
            chosen = e
    return {"epochs": chosen, "reason": "every budget failed (validation AP below 0.5)" if chosen is None else
            "; ".join(steps) or f"only {chosen} epochs did not fail",
            "failed": {str(e): failed[e] for e in SCRATCH_BUDGETS}, "ber": {str(e): ber[e] for e in SCRATCH_BUDGETS},
            "ap": {str(e): ap[e] for e in SCRATCH_BUDGETS},
            "per_seed": {str(e): st[e] for e in SCRATCH_BUDGETS}}


def make_cv_folds(samples: Sequence, k: int = CV_K, seed: int = CV_SPLIT_SEED) -> Dict[str, Dict[str, int]]:
    """{ClassN: {image name: fold}} over the official Train side, stratified by class and defect flag.

    Each stratum is shuffled with its own generator and dealt round-robin, continuing where the previous
    stratum stopped, so fold sizes differ by at most one image.
    """
    train = [s for s in samples if s.split == "Train"]
    out: Dict[str, Dict[str, int]] = {}
    offset = 0
    for c in sorted({s.cls for s in train}):
        for flag in (False, True):
            stratum = sorted((s for s in train if s.cls == c and bool(s.defective) == flag), key=lambda s: s.name)
            perm = np.random.default_rng([seed, c, int(flag)]).permutation(len(stratum))
            for j, i in enumerate(perm):
                out.setdefault(f"Class{c}", {})[stratum[i].name] = int((offset + j) % k)
            offset += len(stratum)
    return out


def cv_fold_file(samples: Sequence, path: str | Path = CV_FILE) -> Dict[str, Dict[str, int]]:
    """Write the fold file if it is missing; otherwise it must equal a fresh computation."""
    path = Path(path)
    folds = make_cv_folds(samples)
    doc = {"description": "5-fold cross-validation of the DAGM official Train side, stratified by class and defect "
                          "flag (Phase 4-4, input-size study); the official Test side is not in it",
           "k": CV_K, "seed": CV_SPLIT_SEED, "folds": folds}
    if path.exists():
        old = json.loads(path.read_text())
        if old != doc:
            raise ValueError(f"{path} differs from a fresh computation of the folds")
    else:
        path.write_text(json.dumps(doc, indent=1))
    return folds


def fold_of(samples: Sequence, folds: Dict[str, Dict[str, int]]) -> np.ndarray:
    return np.array([folds[f"Class{s.cls}"][s.name] for s in samples])


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: b and c are the discordant counts (wrong only by A, wrong only by B)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_misses(wrong_a: np.ndarray, wrong_b: np.ndarray) -> Dict:
    """Paired comparison of two error indicators on the same images."""
    wrong_a, wrong_b = wrong_a.astype(bool), wrong_b.astype(bool)
    b = int((wrong_a & ~wrong_b).sum())
    c = int((~wrong_a & wrong_b).sum())
    return {"n": int(len(wrong_a)), "wrong_a": int(wrong_a.sum()), "wrong_b": int(wrong_b.sum()),
            "only_a": b, "only_b": c, "p": mcnemar_exact(b, c)}


def welch(a: Sequence[float], b: Sequence[float]) -> Dict:
    from scipy import stats

    a, b = np.asarray(a, float), np.asarray(b, float)
    t = stats.ttest_ind(a, b, equal_var=False)
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()), "diff": float(a.mean() - b.mean()),
            "t": float(t.statistic), "p": float(t.pvalue),
            "every_a_below_every_b": bool(a.max() < b.min()), "every_a_above_every_b": bool(a.min() > b.max())}
