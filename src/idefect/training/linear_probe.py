"""Linear probes: what a set of starting weights knows about DAGM defects before any training on DAGM.

The ResNet-18 backbone is frozen (evaluation mode, its own BatchNorm
statistics), each image gives the 512 numbers after global average pooling, and
a logistic regression on standardized features is the only thing fitted. Its
regularization C is chosen by 5-fold cross-validation on the training split
(folds stratified by DAGM class and defect flag, balanced accuracy, as for the
Phase 4-3 classical baseline). Random weights are the floor: features of an
untrained network.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from idefect.data.dagm_cls import DagmSet
from idefect.training import generalization_protocol as G
from idefect.training.train_dagm import DagmTrainConfig, _inputs, build_model

C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)   # widened once: C hit 100, the first edge
PROBE_SEED = 0          # the random-weights backbone is the one torch.manual_seed(0) gives


def backbone(init: str, device: torch.device) -> nn.Module:
    """Frozen ResNet-18 with the given starting weights; its output is the 512-number pooled feature."""
    cfg = DagmTrainConfig(arch=G.ARCH, finetune=G.FINETUNE, size=G.SIZE, init=init,
                          init_path=G.NEU_CHECKPOINT if init == "neu" else "")
    torch.manual_seed(PROBE_SEED)
    m = build_model(cfg, pretrained=True)
    m.net.fc = nn.Identity()
    for p in m.parameters():
        p.requires_grad = False
    return m.to(device).eval()


@torch.no_grad()
def features(net: nn.Module, data: DagmSet, device: torch.device, batch: int = 128) -> np.ndarray:
    """Pooled features in float32 (no autocast: the probe sees the backbone at full precision)."""
    out = []
    for s0 in range(0, len(data), batch):
        x = data.images[s0:s0 + batch].to(device, non_blocking=True)
        out.append(net(_inputs(x).contiguous()).float().cpu())
    return torch.cat(out).numpy()


def fit_probe(X: np.ndarray, y: np.ndarray, cls: np.ndarray, n_jobs: int = 8):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=10000))])
    strata = cls * 2 + y
    cv = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, strata))
    search = GridSearchCV(pipe, {"clf__C": list(C_GRID)}, scoring="balanced_accuracy", cv=cv, n_jobs=n_jobs,
                          refit=True)
    search.fit(X, y)
    return search
