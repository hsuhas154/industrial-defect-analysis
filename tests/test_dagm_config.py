"""configs/dagm.yaml must describe exactly what the code runs."""

from pathlib import Path

import yaml

from idefect.evaluation import segmentation as SE
from idefect.models.custom_cnn import count_parameters
from idefect.training import dagm_protocol as P
from idefect.training.train_dagm import DagmTrainConfig, build_model

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "dagm.yaml").read_text())


def test_training_settings_match_the_trainer():
    t, d = CFG["training"], DagmTrainConfig()
    assert t["epochs"] == P.EPOCHS == d.epochs and t["batch"] == d.batch and t["batch"] in P.BATCHES
    assert t["lr"] == d.lr and t["backbone_lr_mult"] == d.backbone_lr_mult and t["weight_decay"] == d.weight_decay
    assert t["warmup_frac"] == d.warmup_frac and t["dropout"] == d.dropout and d.augment
    assert t["compile_main"] == P.MAIN_COMPILE


def test_models_and_sizes():
    assert [(m["arch"], m["finetune"]) for m in CFG["models"]] == list(P.MODELS)
    sizes = {"custom_cnn": 93_154, "resnet18_imagenet": 11_177_538}
    for m in CFG["models"]:
        net = build_model(DagmTrainConfig(arch=m["arch"], finetune=m["finetune"]), pretrained=False)
        assert count_parameters(net) == sizes[m["arch"]]


def test_protocol_and_rules_match_the_code():
    p = CFG["protocol"]
    assert tuple(p["sizes"]) == P.SIZES and tuple(p["pilot_seeds"]) == P.PILOT_SEEDS
    assert tuple(p["main_seeds"]) == P.MAIN_SEEDS and tuple(p["batches"]) == P.BATCHES
    assert p["size_rule_min_gain"] == P.MIN_GAIN and p["failed_below_ap"] == P.FAIL_AP
    r = CFG["threshold_rule"]
    assert r["tie"] == SE.TIE and r["default"] == SE.DEFAULT
    assert SE.GRID == tuple(round(r["grid_step"] * k, 2) for k in range(1, round(1 / r["grid_step"])))


def test_reported_decision_is_consistent():
    # the pilot decision lives in the run folder; the main runs it implies are the reported ones
    d = CFG["protocol"]["decided"]
    sizes = {m: (None if v == "failed" else v) for m, v in d.items()}
    runs = P.main_runs(sizes)
    assert {r.model for r in runs} == {"resnet18_imagenet_full"} and {r.size for r in runs} == {256}
    assert len(runs) == len(P.MAIN_SEEDS)
