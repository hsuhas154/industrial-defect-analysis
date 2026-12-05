"""Has the model already seen this image? An exact pixel match against the local datasets.

A result on an image the model trained on is not a fair test of it. Uploads
are decoded exactly as the training code decodes files (OpenCV, grayscale), so
an uploaded copy of a dataset file has the same pixels; the key is the SHA-256
of its shape and pixels. The index stores, for every KolektorSDD and DAGM
image, the role it played for the app's model of that dataset: ``training``,
``validation`` or ``test``. Any re-encoding, crop or resize changes the pixels
and is reported as not found (the NEU tab's near-duplicate search covers those
for NEU; KolektorSDD and DAGM need exact copies here).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import cv2
import numpy as np


def pixel_key(gray: np.ndarray) -> str:
    """SHA-256 of a grayscale image's shape and pixels."""
    g = np.ascontiguousarray(gray, dtype=np.uint8)
    h = hashlib.sha256(f"{g.shape[0]}x{g.shape[1]}:".encode())
    h.update(g.tobytes())
    return h.hexdigest()


def decode_gray(data: bytes) -> Optional[np.ndarray]:
    """Decode uploaded file bytes the way the training code reads files (OpenCV grayscale); None if unreadable."""
    try:
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    except cv2.error:               # for example more pixels than OpenCV's decoding limit
        return None


def build_index(entries: Iterable[Tuple[str, str, str, str, str]]) -> Dict[str, Dict[str, str]]:
    """entries: (path, dataset, image id, role, label path or ""). Returns {pixel key: {dataset, id, role, label}}."""
    index: Dict[str, Dict[str, str]] = {}
    for path, dataset, image_id, role, label in entries:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"cannot read {path}")
        key = pixel_key(img)
        if key in index and index[key]["role"] != role:
            raise ValueError(f"{image_id} has the same pixels as {index[key]['id']} but a different role")
        index.setdefault(key, {"dataset": dataset, "id": image_id, "role": role, "label": str(label or "")})
    return index


def save_index(index: Dict[str, Dict[str, str]], path: str | Path) -> None:
    Path(path).write_text(json.dumps(index))


def load_index(path: str | Path) -> Optional[Dict[str, Dict[str, str]]]:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def lookup(index: Optional[Dict[str, Dict[str, str]]], gray: np.ndarray) -> Optional[Dict[str, str]]:
    """The dataset entry with exactly these pixels, or None."""
    if not index:
        return None
    return index.get(pixel_key(gray))
