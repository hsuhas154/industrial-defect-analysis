"""Shared pytest fixtures.

Adds ``src/`` to the path and provides a tiny synthetic dataset so the tests run
without the real NEU database and without installing the package.
"""

import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from idefect.config import Config  # noqa: E402
from idefect.data.synthetic import generate_dummy_dataset  # noqa: E402


@pytest.fixture(scope="session")
def dummy_dataset(tmp_path_factory) -> Path:
    """A small synthetic NEU-style dataset (6 classes × 8 images)."""
    root = tmp_path_factory.mktemp("neu_dummy")
    generate_dummy_dataset(root, per_class=8, size=64, seed=1)
    return root


# Tiny NEU models trained on the synthetic dataset; shared by the app and API smoke tests.
@pytest.fixture(scope="session")
def tiny_cfg(dummy_dataset, tmp_path_factory) -> Config:
    out = tmp_path_factory.mktemp("runs")
    cfg = Config()
    cfg.data.root = str(dummy_dataset)
    cfg.data.manifest = ""
    cfg.data.image_size = 32
    cfg.data.train_frac, cfg.data.val_frac, cfg.data.test_frac = 0.5, 0.25, 0.25
    cfg.hog.pixels_per_cell = [8, 8]
    cfg.cnn.epochs = 2
    cfg.cnn.batch_size = 8
    cfg.cnn.num_workers = 0
    cfg.cnn.base_channels = 8
    cfg.cnn.device = "cpu"
    cfg.classical_ml.feature_sets = ["hog", "lbp+glcm"]
    cfg.classical_ml.models = ["decision_tree", "svm"]
    cfg.classical_ml.cv_folds = 3
    cfg.classical_ml.n_jobs = 2  # a tiny test needs no more than two worker processes
    cfg.cnn.seeds = [0, 1]
    cfg.data.duplicates.cache_dir = str(out / "cache")
    cfg.data.duplicates.review_file = ""
    cfg.data.duplicates.top_k = 3
    cfg.output.results_dir = str(out / "results")
    cfg.output.figures_dir = str(out / "figures")
    cfg.output.logs_dir = str(out / "logs")
    return cfg


@pytest.fixture(scope="session")
def trained(tiny_cfg):
    from idefect.training.train_classical_ml import train_classical_ml

    metrics = train_classical_ml(tiny_cfg)
    return tiny_cfg, metrics
