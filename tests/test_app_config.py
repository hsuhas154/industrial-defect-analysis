"""configs/app.yaml must describe exactly the models scripts/app_models.py exports."""

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import app_models as A  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs" / "app.yaml").read_text())


def test_dagm_choice_matches_the_script():
    d = CFG["dagm_detector"]
    assert d["run"] == A.DAGM_RUN.name and d["size"] == A.DAGM_RUN.size and d["seed"] == A.DAGM_RUN.seed
    assert A.DAGM_RUN.stage == "pilot" and A.DAGM_RUN.model == "resnet18_imagenet_full"


def test_unet_choice_matches_the_script():
    k = CFG["kolektor_segmenter"]
    assert k["fold"] == A.UNET_FOLD and k["seed"] == A.UNET_SEED
    assert str(A.OUT) == CFG["outputs"]["folder"]


def test_agreement_quantile_matches_the_script():
    src = (ROOT / "scripts" / "app_models.py").read_text()
    q = CFG["neu"]["disagreement_quantile"]
    assert f"np.quantile(shares, {q})" in src
