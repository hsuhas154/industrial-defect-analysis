"""DAGM 2007 for image-level detection (normal versus defective): splits and in-memory image sets.

The split is the leakage-safe one written in Phase 4-1
(``data/splits/dagm_split.json``): the official Test side is the test set;
validation images come from the official Train side (20 percent per class and
defect flag); the rest of Train is the training set. All ten classes are
pooled into one detector; the class is kept for per-class reporting only.

Images (512 x 512 grayscale) are decoded in parallel and kept as one uint8
tensor in CPU memory (2.1 GB for training plus validation at 512 px); batches
are gathered there and copied to the GPU, so no data-loader workers are needed.
When ``size`` is below 512 every image is reduced once with area interpolation
(each output pixel is the mean of the input pixels it covers).
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import numpy as np
import torch

from idefect.data.dagm import DAGMSample
from idefect.data.kolektor import DatasetError

NATIVE = 512


@dataclass
class DagmSet:
    ids: List[str]
    cls: np.ndarray          # DAGM class 1..10 per image
    y: np.ndarray            # 1 = defective
    images: torch.Tensor     # N x 1 x S x S uint8 (CPU)

    def __len__(self) -> int:
        return len(self.ids)


def split_samples(samples: Sequence[DAGMSample], split_file: str | Path) -> Dict[str, List[DAGMSample]]:
    """{"train", "val", "test"} -> samples, from the Phase 4-1 split file; every image is assigned exactly once."""
    sp = json.loads(Path(split_file).read_text())
    val = {(int(c.replace("Class", "")), n) for c, names in sp["val"].items() for n in names}
    out: Dict[str, List[DAGMSample]] = {"train": [], "val": [], "test": []}
    for s in samples:
        if s.split == "Test":
            out["test"].append(s)
        elif (s.cls, s.name) in val:
            out["val"].append(s)
        else:
            out["train"].append(s)
    found = {(s.cls, s.name) for s in out["val"]}
    if found != val:
        raise DatasetError(f"split file names {len(val - found)} validation images that are not on the Train side")
    for k in out:
        out[k].sort(key=lambda s: (s.cls, s.split, s.name))
    return out


def _read(path: str, size: int, native: int = NATIVE) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise DatasetError(f"cannot read {path}")
    if img.shape != (native, native):
        raise DatasetError(f"{path}: expected {native} x {native}, got {img.shape}")
    if size != native:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def load_set(samples: Sequence[DAGMSample], size: int = NATIVE, threads: int = 16, native: int = NATIVE) -> DagmSet:
    """Decode ``samples`` into one uint8 tensor (N x 1 x size x size); every image must be native x native."""
    n = len(samples)
    images = torch.empty((n, 1, size, size), dtype=torch.uint8)
    arr = images.numpy()

    def fill(i):
        arr[i, 0] = _read(samples[i].image, size, native)

    with ThreadPoolExecutor(threads) as ex:          # OpenCV releases the GIL while decoding
        list(ex.map(fill, range(n)))
    return DagmSet([s.id for s in samples], np.array([s.cls for s in samples]),
                   np.array([int(s.defective) for s in samples]), images)


def subset(data: DagmSet, keep: np.ndarray) -> DagmSet:
    """The images where ``keep`` is true, in their original order (a copy)."""
    idx = np.flatnonzero(keep)
    return DagmSet([data.ids[i] for i in idx], data.cls[idx], data.y[idx],
                   data.images.index_select(0, torch.from_numpy(idx)))


def augment(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Per-image horizontal flip, vertical flip and 90-degree rotation, each with probability 0.5 (square images)."""
    n = x.shape[0]
    for dims, p in (((-1,), rng.random(n) < 0.5), ((-2,), rng.random(n) < 0.5)):
        m = torch.from_numpy(p).to(x.device)[:, None, None, None]
        x = torch.where(m, x.flip(dims), x)
    m = torch.from_numpy(rng.random(n) < 0.5).to(x.device)[:, None, None, None]
    return torch.where(m, x.rot90(1, (-2, -1)), x)
