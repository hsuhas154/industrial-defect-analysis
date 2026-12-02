"""DAGM defect detection for one image: probability of 'defective', a decision, and where the network looked.

The app model is a ResNet-18 trained on DAGM at 512 px (scripts/app_models.py
exports it with its validation threshold). DAGM images are 512 x 512 grayscale;
other sizes are resized by pixel-area averaging (the training resize), which
changes the scale of the texture, so the caller is told.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch


@dataclass
class Detection:
    probability: float          # of 'defective'
    defective: bool             # probability above the threshold
    threshold: float
    resized: bool               # the input was not size x size and was resized
    warnings: List[str]


class DagmDetector:
    """Loads an exported app model (``experiments/app/dagm_detector.pt``)."""

    def __init__(self, path: str | Path, device: str | torch.device = "cpu"):
        from idefect.training.train_dagm import DagmTrainConfig, build_model

        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.meta: Dict = {k: v for k, v in ck.items() if k != "state_dict"}
        self.size: int = int(ck["size"])
        self.threshold: float = float(ck["threshold"])
        self.device = torch.device(device)
        net = build_model(DagmTrainConfig(**ck["config"]), pretrained=False)
        net.load_state_dict(ck["state_dict"])
        self.net = net.to(self.device).eval()

    def prepare(self, gray: np.ndarray) -> np.ndarray:
        """uint8 size x size image as the network sees it."""
        g = np.asarray(gray, dtype=np.uint8)
        if g.shape != (self.size, self.size):
            g = cv2.resize(g, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return g

    def _tensor(self, prepared: np.ndarray) -> torch.Tensor:
        from idefect.training.train_dagm import _inputs

        return _inputs(torch.from_numpy(prepared)[None, None].to(self.device))

    @torch.no_grad()
    def probability(self, gray: np.ndarray) -> float:
        logits = self.net(self._tensor(self.prepare(gray)))
        return float(torch.softmax(logits.float(), 1)[0, 1])

    def detect(self, gray: np.ndarray) -> Detection:
        g = np.asarray(gray)
        resized = g.shape != (self.size, self.size)
        p = self.probability(g)
        warnings = []
        if resized:
            warnings.append(f"DAGM images are {self.size} x {self.size}; this one ({g.shape[1]} x {g.shape[0]}) "
                            "was resized, which changes the scale of its texture.")
        warnings += reference_warnings(g, self.meta.get("reference"))
        return Detection(p, p > self.threshold, self.threshold, resized, warnings)

    def gradcam(self, gray: np.ndarray) -> np.ndarray:
        """Grad-CAM map (size x size, values 0 to 1) for the 'defective' score."""
        from idefect.evaluation.gradcam import GradCAM

        cams, _ = GradCAM(self.net)(self._tensor(self.prepare(gray)), class_idx=[1])
        return cams[0]


def reference_warnings(gray: np.ndarray, reference: Optional[Dict]) -> List[str]:
    """Brightness or contrast outside the range of the model's training images."""
    out: List[str] = []
    if not reference:
        return out
    x = np.asarray(gray, dtype=np.float32)
    for key, label, value in (("mean", "brightness", float(x.mean())), ("std", "contrast", float(x.std()))):
        lo, hi = reference[key]["min"], reference[key]["max"]
        if not lo <= value <= hi:
            out.append(f"Unusual {label} for this model ({value:.0f}; its training images range from "
                       f"{lo:.0f} to {hi:.0f}).")
    return out
