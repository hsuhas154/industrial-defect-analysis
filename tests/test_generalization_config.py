"""configs/generalization.yaml must describe exactly what the code runs."""

from pathlib import Path

import yaml

from idefect.training import dagm_protocol as DP
from idefect.training import generalization_protocol as G
from idefect.training.linear_probe import C_GRID, PROBE_SEED

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "generalization.yaml").read_text())


def test_starting_weights_match_the_protocol():
    s = CFG["starting_weights"]
    assert CFG["network"]["arch"] == G.ARCH and CFG["network"]["finetune"] == G.FINETUNE
    assert s["size"] == G.SIZE and tuple(s["inits"]) == G.INITS and s["backbone_lr_mult"] == G.BACKBONE_MULT
    assert s["neu_checkpoint"] == G.NEU_CHECKPOINT and s["neu_sha256"] == G.NEU_SHA256
    assert s["pretrained_epochs"] == G.PRETRAINED_EPOCHS == DP.EPOCHS and tuple(s["main_seeds"]) == G.MAIN_SEEDS


def test_pilot_rules_match_the_protocol():
    p = CFG["random_weights_pilot"]
    assert tuple(p["budgets"]) == G.SCRATCH_BUDGETS and tuple(p["seeds"]) == G.PILOT_SEEDS
    assert p["min_gain"] == G.MIN_GAIN and p["failed_below_ap"] == G.FAIL_AP
    assert p["pilot_2_backbone_lr_mult"] == G.PILOT2_MULT
    # both pilots failed: the plan then holds NEU runs only
    failed = {"epochs": None}
    assert p["decided"] == {"pilot_1": "failed", "pilot_2": "failed"}
    assert G.random_arm(failed, failed) is None and {r.init for r in G.init_plan(failed, failed)} == {"neu"}


def test_probe_and_cross_validation_settings():
    assert tuple(CFG["linear_probes"]["C_grid"]) == C_GRID and CFG["linear_probes"]["random_backbone_seed"] == PROBE_SEED
    c = CFG["input_size"]
    assert c["folds"] == G.CV_K and c["fold_seed"] == G.CV_SPLIT_SEED and c["fold_file"] == G.CV_FILE
    assert tuple(c["sizes"]) == G.CV_SIZES and tuple(c["seeds"]) == G.CV_SEEDS
    assert tuple(c["hypothesis_classes"]) == G.HYPOTHESIS_CLASSES and c["alpha"] == G.ALPHA
    runs = G.cv_runs()
    assert {r.init for r in runs} == {c["init"]} and {r.epochs for r in runs} == {c["epochs"]}
