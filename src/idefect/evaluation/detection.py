"""Image-level defect detection metrics (defective = positive class).

Threshold-free: ROC-AUC and average precision (area under the precision-recall
curve, the more informative of the two when defective images are rare; 13
percent of DAGM). At a threshold: counts, sensitivity (defective images found),
specificity (normal images passed), balanced error rate (mean of the two miss
rates, insensitive to the class ratio), F1 of the defective class, accuracy, and
the errors per DAGM class.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def counts(p: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
    """[TP, FP, FN, TN] with prediction ``p > t`` (strictly greater, as for segmentation)."""
    pred = p > t
    y = y.astype(bool)
    return np.array([(pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum(), (~pred & ~y).sum()], np.int64)


def at_threshold(p: np.ndarray, y: np.ndarray, t: float) -> Dict[str, float]:
    tp, fp, fn, tn = (int(x) for x in counts(p, y, t))
    sens = tp / (tp + fn) if tp + fn else 1.0
    spec = tn / (tn + fp) if tn + fp else 1.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
    return {"threshold": t, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "errors": fp + fn,
            "sensitivity": sens, "specificity": spec, "ber": 1 - (sens + spec) / 2, "f1": f1,
            "accuracy": (tp + tn) / len(y)}


def threshold_free(p: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    if y.min() == y.max():
        return {"auroc": float("nan"), "ap": float("nan")}
    return {"auroc": float(roc_auc_score(y, p)), "ap": float(average_precision_score(y, p))}


def per_class_errors(p: np.ndarray, y: np.ndarray, cls: np.ndarray, t: float) -> Dict[str, Dict[str, int]]:
    """Errors per class. Keys are class numbers as strings, the form JSON stores, so a result reads the same
    in memory and after saving."""
    out = {}
    for c in np.unique(cls):
        m = cls == c
        tp, fp, fn, tn = (int(x) for x in counts(p[m], y[m], t))
        out[str(int(c))] = {"images": int(m.sum()), "defective": int(y[m].sum()), "missed": fn, "false_alarms": fp}
    return out


def report(p: np.ndarray, y: np.ndarray, cls: np.ndarray | None = None, thresholds: Sequence[float] = (0.5,)) -> Dict:
    out = {"n": int(len(y)), "defective": int(y.sum()), **threshold_free(p, y),
           "at": {f"{t:g}": at_threshold(p, y, t) for t in thresholds}}
    if cls is not None:
        out["per_class"] = {f"{t:g}": per_class_errors(p, y, cls, t) for t in thresholds}
    return out
