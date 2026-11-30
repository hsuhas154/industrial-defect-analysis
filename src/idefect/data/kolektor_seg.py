"""KolektorSDD for segmentation: native-resolution tensors on the GPU, tile sampling, augmentation.

Images are never resized. Each image (500 px wide, 1,235 to 1,285 px tall) is
placed at the top left of a fixed canvas (1296 x 512 by default) and the rest
of the canvas is zero; a ``valid`` mask marks the real pixels, and padding
never counts in a loss or a metric. Everything for one fold (images, masks,
valid masks) is kept on the GPU as uint8, so no data loader ever waits.

Normalization uses the mean and standard deviation of the valid pixels of the
fold's training images only.

Two ways to draw training batches:

* ``full``: whole canvases, every training image once per epoch.
* ``tiles``: full-width tiles of ``tile_h`` rows cut from the canvas at native
  resolution. Per epoch, one tile per defective training image is placed so
  that the defect's centre lies inside it (random position), and
  ``bg_per_fg`` tiles are drawn at random rows of random training images
  (normal or defective). With ``bg_per_fg = 2`` one tile in three is centred
  on a defect, as in nnU-Net's foreground oversampling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from idefect.data.kolektor import KolektorSample, read_image, read_mask


@dataclass
class SegData:
    ids: List[str]
    image: torch.Tensor      # N x 1 x H x W uint8
    mask: torch.Tensor       # N x 1 x H x W uint8 (0/1)
    valid: torch.Tensor      # N x 1 x H x W uint8 (0/1)
    heights: np.ndarray      # real image heights
    defective: np.ndarray    # bool per image
    centres: np.ndarray      # defect centre row per image (-1 if none)
    stats: Tuple[float, float] | None = None   # normalization (mean, std), set by norm_stats

    def __len__(self) -> int:
        return len(self.ids)


def load_seg(samples: Sequence[KolektorSample], canvas: Tuple[int, int], device) -> SegData:
    H, W = canvas
    n = len(samples)
    img = np.zeros((n, 1, H, W), np.uint8)
    msk = np.zeros((n, 1, H, W), np.uint8)
    val = np.zeros((n, 1, H, W), np.uint8)
    heights, centres = np.zeros(n, int), np.full(n, -1)
    for i, s in enumerate(samples):
        a, m = read_image(s.image), read_mask(s.mask)
        h, w = a.shape
        if h > H or w > W or m.shape != a.shape:
            raise ValueError(f"{s.id}: {a.shape} does not fit the canvas {canvas} or its mask {m.shape}")
        img[i, 0, :h, :w] = a
        msk[i, 0, :h, :w] = m
        val[i, 0, :h, :w] = 1
        heights[i] = h
        if m.any():
            rows = np.nonzero(m.any(1))[0]
            centres[i] = int(round((rows[0] + rows[-1]) / 2))
    t = lambda x: torch.from_numpy(x).to(device)
    return SegData([s.id for s in samples], t(img), t(msk), t(val), heights,
                   np.array([s.defective for s in samples]), centres)


def norm_stats(train: SegData) -> Tuple[float, float]:
    """Mean and standard deviation of the valid training pixels (0..1 scale)."""
    # Computed once per fold and kept: the selection temporarily needs about 4 GiB of GPU memory
    # (an index list plus float64 copies of ~120 million pixels), which a later run may not find
    # in one piece. Same computation as always, so the values are bit-identical.
    if train.stats is None:
        v = train.valid.bool()
        x = train.image[v].double() / 255.0
        train.stats = (float(x.mean()), float(x.std()))
        del x, v
        if train.image.is_cuda:
            torch.cuda.empty_cache()
    return train.stats


def tile_plan(data: SegData, tile_h: int, bg_per_fg: int, rng: np.random.Generator) -> List[Tuple[int, int]]:
    """(image index, top row) for one epoch of tiles."""
    H = data.image.shape[-2]
    plan = []
    fg = np.nonzero(data.defective)[0]
    for i in fg:
        c = int(data.centres[i])
        lo = max(0, c - tile_h + 1)
        hi = min(c, H - tile_h)
        plan.append((int(i), int(rng.integers(lo, hi + 1))))
    for _ in range(bg_per_fg * len(fg)):
        i = int(rng.integers(len(data)))
        top_max = max(0, min(int(data.heights[i]), H) - tile_h)
        plan.append((i, int(rng.integers(0, top_max + 1))))
    order = rng.permutation(len(plan))
    return [plan[k] for k in order]


def gather(data: SegData, items: Sequence[Tuple[int, int]], tile_h: int | None):
    """Batch of (image, mask, valid) as uint8 tensors; whole canvases when ``tile_h`` is None."""
    idx = torch.tensor([i for i, _ in items], device=data.image.device)
    if tile_h is None:
        return data.image[idx], data.mask[idx], data.valid[idx]
    tops = [t for _, t in items]
    cut = lambda x: torch.stack([x[i, :, t:t + tile_h] for i, t in zip(idx.tolist(), tops)])
    return cut(data.image), cut(data.mask), cut(data.valid)


def augment(x: torch.Tensor, y: torch.Tensor, v: torch.Tensor, rng: np.random.Generator):
    """Per-sample horizontal and vertical flips plus brightness and contrast jitter (on the GPU).

    Image, mask and valid mask are flipped together, so padding rows stay
    marked invalid wherever they end up.
    """
    n = x.shape[0]
    hf = torch.from_numpy(rng.random(n) < 0.5).to(x.device)[:, None, None, None]
    vf = torch.from_numpy(rng.random(n) < 0.5).to(x.device)[:, None, None, None]
    x, y, v = (torch.where(hf, t.flip(-1), t) for t in (x, y, v))
    x, y, v = (torch.where(vf, t.flip(-2), t) for t in (x, y, v))
    gain = torch.from_numpy(rng.uniform(0.9, 1.1, n).astype(np.float32)).to(x.device)[:, None, None, None]
    bias = torch.from_numpy(rng.uniform(-0.05, 0.05, n).astype(np.float32)).to(x.device)[:, None, None, None]
    return x, y, v, gain, bias


def to_input(x_u8: torch.Tensor, valid: torch.Tensor, stats: Tuple[float, float], gain=None,
             bias=None) -> torch.Tensor:
    """Normalized float input; padding is set to 0 (the training mean)."""
    x = x_u8.float() / 255.0
    if gain is not None:
        x = x * gain + bias
    x = torch.where(valid.bool(), (x - stats[0]) / stats[1], torch.zeros_like(x))
    return x.contiguous(memory_format=torch.channels_last)


def fold_samples(samples: Sequence[KolektorSample], fold: Dict) -> Dict[str, List[KolektorSample]]:
    by_part: Dict[str, List[KolektorSample]] = {}
    for s in samples:
        by_part.setdefault(s.part, []).append(s)
    return {k: [s for p in fold[k] for s in sorted(by_part[p], key=lambda s: s.index)]
            for k in ("train", "val", "test")}
