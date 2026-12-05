"""Decision Tree with the untuned Phase 1 settings (``classical_ml.decision_tree`` in the config).

Not used by the current pipeline: the classical grid builds and tunes every
classifier, the decision tree included, in :mod:`idefect.classical_ml.models`.
"""

from __future__ import annotations

from sklearn.tree import DecisionTreeClassifier

from idefect.config import DecisionTreeConfig


def build_decision_tree(cfg: DecisionTreeConfig, seed: int = 42) -> DecisionTreeClassifier:
    """Construct a configured :class:`DecisionTreeClassifier`."""
    return DecisionTreeClassifier(
        max_depth=cfg.max_depth,
        min_samples_leaf=cfg.min_samples_leaf,
        criterion=cfg.criterion,
        random_state=seed,
    )
