"""Segmentation evaluation: counts at thresholds and the Dice-optimal threshold rule."""

import numpy as np
import pytest
import torch

from idefect.evaluation.segmentation import DEFAULT, GRID, choose_threshold, counts_at_thresholds, dice, metrics


def test_grid_is_the_approved_one():
    assert GRID[0] == 0.05 and GRID[-1] == 0.95 and len(GRID) == 19 and DEFAULT in GRID


def test_counts_ignore_padding_and_match_strict_threshold():
    prob = torch.tensor([0.2, 0.5, 0.7, 0.9, 0.95]).view(1, 1, 1, 5)
    y = torch.tensor([0, 1, 1, 0, 1]).view(1, 1, 1, 5)
    v = torch.tensor([1, 1, 1, 1, 0]).view(1, 1, 1, 5)        # last pixel is padding
    c = counts_at_thresholds(prob, y, v, [0.5, 0.1])
    assert c[0, :3].tolist() == [1, 1, 1]                       # 0.5 is not > 0.5; padding ignored
    assert c[1, :3].tolist() == [2, 2, 0]
    assert c[0, 3] == 0 and c[0, 4] == 1                        # the image has a defect, so it is not normal


def test_false_positive_images_count_normal_images_only():
    prob = torch.zeros(3, 1, 2, 2)
    prob[0, 0, 0, 0] = prob[1, 0, 0, 0] = 0.9
    y = torch.zeros(3, 1, 2, 2)
    y[1, 0, 1, 1] = 1
    c = counts_at_thresholds(prob, y, torch.ones_like(y), [0.5])
    assert c[0, 3] == 1 and c[0, 4] == 2


def test_rule_picks_the_best_and_prefers_the_default_inside_the_tie():
    th = (0.3, 0.4, 0.5, 0.6)
    rows = lambda ds: np.array([[d * 100, (1 - d) * 100, 0, 0, 0] for d in ds])   # Dice = 2d / (1 + d)
    clear = choose_threshold(rows([0.60, 0.80, 0.70, 0.65]), th)
    assert clear["threshold"] == 0.4
    tight = rows([0.70, 0.7020, 0.7015, 0.60])                  # 0.4 best, 0.5 within the tie
    ch = choose_threshold(tight, th, tie=0.002)
    assert ch["threshold"] == 0.5 and 0.4 in ch["within_tie"]
    assert ch["best_dice"] == pytest.approx(dice(70.2, 29.8, 0))


def test_metrics():
    m = metrics(1, 1, 1)
    assert m["dice"] == pytest.approx(0.5) and m["iou"] == pytest.approx(1 / 3)
    assert m["precision"] == pytest.approx(0.5) and m["recall"] == pytest.approx(0.5)
