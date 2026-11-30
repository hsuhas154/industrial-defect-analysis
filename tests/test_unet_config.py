"""configs/unet.yaml must describe exactly what the code runs."""

from pathlib import Path

import yaml

from idefect.evaluation import segmentation as SE
from idefect.models.unet import UNet, count_parameters
from idefect.training import unet_protocol as P
from idefect.training.train_unet import UNetTrainConfig

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "unet.yaml").read_text())


def test_training_settings_match_the_trainer():
    t, d = CFG["training"], UNetTrainConfig()
    assert t["mode"] == d.mode and t["batch"] == d.batch == P.BATCH and t["epochs"] == P.EPOCHS
    assert t["lr"] == d.lr and t["weight_decay"] == d.weight_decay and t["warmup_frac"] == d.warmup_frac
    assert t["grad_clip"] == d.grad_clip and t["patience"] == d.patience and t["threshold"] == d.threshold
    assert CFG["model"]["base"] == d.base


def test_model_size():
    m = CFG["model"]
    assert count_parameters(UNet(m["in_channels"], m["base"], m["depth"])) == 7_762_465


def test_protocol_and_rules_match_the_code():
    p = CFG["protocol"]
    assert tuple(p["lambdas"]) == P.LAMBDAS and p["default_lambda"] == P.DEFAULT_LAMBDA
    assert p["seed_study"] == P.SEED_STUDY and tuple(p["seeds_main"]) == P.SEEDS_MAIN and tuple(p["folds"]) == P.FOLDS
    assert p["lambda_rule_margin"] == P.MARGIN and p["lambda_rule_fp_slack"] == P.FP_SLACK
    r = CFG["threshold_rule"]
    assert r["tie"] == SE.TIE and r["default"] == SE.DEFAULT
    assert SE.GRID == tuple(round(r["grid_step"] * k, 2) for k in range(1, round(1 / r["grid_step"])))


def test_reported_lambda_is_in_the_config():
    # the stage 1 study chose lambda 0 (BCE only); the record lives in the run folder, the value here
    assert CFG["training"]["dice_weight"] == 0.0 and 0.0 in P.LAMBDAS
