"""KolektorSDD defect segmentation for one image: a probability per pixel and a mask.

The app model is a U-Net trained at native resolution (scripts/app_models.py
exports it with its threshold and its training normalization). As in training,
the image sits at the top left of a zero canvas (at least 1296 x 512, rounded up
to a multiple of 16 for the four down-sampling stages); padding is set to the
training mean and cut away from the output. Images are never resized: thin
cracks a few pixels wide would be blurred.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from idefect.inference.detect import reference_warnings

TRAIN_CANVAS = (1296, 512)          # (height, width) of the training canvas
NATIVE_WIDTH = 500                  # KolektorSDD images are 500 px wide and 1,235 to 1,285 px high
NATIVE_HEIGHTS = (1235, 1285)


@dataclass
class Segmentation:
    probability: np.ndarray         # H x W, the input's size
    mask: np.ndarray                # H x W bool: probability above the threshold
    threshold: float
    defect_pixels: int
    defective: bool                 # at least one pixel above the threshold (the Phase 4-2 image decision)
    warnings: List[str]


def canvas_for(shape: Tuple[int, int], multiple: int = 16) -> Tuple[int, int]:
    h, w = shape
    up = lambda v: -(-v // multiple) * multiple  # noqa: E731
    return max(TRAIN_CANVAS[0], up(h)), max(TRAIN_CANVAS[1], up(w))


class KolektorSegmenter:
    """Loads an exported app model (``experiments/app/kolektor_unet.pt``)."""

    def __init__(self, path: str | Path, device: str | torch.device = "cpu"):
        from idefect.models.unet import UNet

        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.meta: Dict = {k: v for k, v in ck.items() if k != "state_dict"}
        self.threshold: float = float(ck["threshold"])
        self.norm: Tuple[float, float] = tuple(ck["norm"])
        self.device = torch.device(device)
        net = UNet(1, int(ck["config"]["base"]))
        net.load_state_dict(ck["state_dict"])
        self.net = net.to(self.device).eval()

    @torch.no_grad()
    def probability(self, gray: np.ndarray) -> np.ndarray:
        from idefect.data.kolektor_seg import to_input

        g = np.asarray(gray, dtype=np.uint8)
        h, w = g.shape
        H, W = canvas_for((h, w))
        x = torch.zeros((1, 1, H, W), dtype=torch.uint8)
        v = torch.zeros((1, 1, H, W), dtype=torch.uint8)
        x[0, 0, :h, :w] = torch.from_numpy(g)
        v[0, 0, :h, :w] = 1
        logits = self.net(to_input(x.to(self.device), v.to(self.device), self.norm))
        return torch.sigmoid(logits.float())[0, 0, :h, :w].cpu().numpy()

    def segment(self, gray: np.ndarray) -> Segmentation:
        g = np.asarray(gray)
        prob = self.probability(g)
        mask = prob > self.threshold
        warnings: List[str] = []
        h, w = g.shape
        if w != NATIVE_WIDTH or not NATIVE_HEIGHTS[0] <= h <= NATIVE_HEIGHTS[1]:
            warnings.append(f"KolektorSDD images are {NATIVE_WIDTH} px wide and {NATIVE_HEIGHTS[0]} to "
                            f"{NATIVE_HEIGHTS[1]} px high; this one is {w} x {h}. The model was trained at "
                            "native resolution, so a different scale changes how cracks look to it.")
        warnings += reference_warnings(g, self.meta.get("reference"))
        n = int(mask.sum())
        return Segmentation(prob, mask, self.threshold, n, n > 0, warnings)
