"""U-Net segmentation: model, native-resolution data, tiles, loss, metrics, trainer."""

import cv2
import numpy as np
import pytest
import torch

from idefect.data.kolektor import KolektorSample
from idefect.data.kolektor_seg import augment, gather, load_seg, norm_stats, tile_plan, to_input
from idefect.models.unet import UNet, count_parameters
from idefect.training.train_unet import UNetTrainConfig, counts, dice_iou, lr_factor, seg_loss, train_unet

CPU = torch.device("cpu")


def _samples(tmp_path, n=6, heights=(60, 58, 62, 61, 59, 60), width=30, defect_every=2):
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        h = heights[i % len(heights)]
        img = (rng.random((h, width)) * 255).astype(np.uint8)
        m = np.zeros((h, width), np.uint8)
        if i % defect_every == 0:
            m[20 + i:26 + i, 10:14] = 255
        ip, mp = tmp_path / f"img{i}.png", tmp_path / f"mask{i}.png"
        cv2.imwrite(str(ip), img)
        cv2.imwrite(str(mp), m)
        out.append(KolektorSample(f"kos{i:02d}", 0, str(ip), str(mp), bool(m.any()), int((m > 0).sum()), h, width))
    return out


def test_unet_shapes_and_parameters():
    m = UNet(1, 32)
    assert count_parameters(m) == 7_762_465
    assert m(torch.rand(1, 1, 64, 32)).shape == (1, 1, 64, 32)
    with pytest.raises(ValueError):
        m(torch.rand(1, 1, 60, 32))


def test_native_resolution_canvas_and_valid_mask(tmp_path):
    s = _samples(tmp_path)
    d = load_seg(s, (64, 32), CPU)
    assert d.image.shape == (6, 1, 64, 32)
    for i, smp in enumerate(s):
        img = cv2.imread(smp.image, cv2.IMREAD_GRAYSCALE)
        assert torch.equal(d.image[i, 0, :smp.height, :30], torch.from_numpy(img))   # pixels untouched
        assert int(d.valid[i].sum()) == smp.height * 30
        assert int(d.image[i, 0, smp.height:].sum()) == 0 and int(d.image[i, 0, :, 30:].sum()) == 0
    assert list(d.defective) == [True, False, True, False, True, False]
    with pytest.raises(ValueError):
        load_seg(s, (48, 32), CPU)


def test_norm_stats_use_valid_pixels_only(tmp_path):
    d = load_seg(_samples(tmp_path), (64, 32), CPU)
    x = torch.cat([d.image[i, 0][d.valid[i, 0].bool()] for i in range(len(d))]).double() / 255
    mean, std = norm_stats(d)
    assert abs(mean - float(x.mean())) < 1e-9 and abs(std - float(x.std())) < 1e-9
    inp = to_input(d.image, d.valid, (mean, std))
    assert float(inp[~d.valid.bool()].abs().max()) == 0.0


def test_tile_plan_centres_defects_and_stays_in_canvas(tmp_path):
    d = load_seg(_samples(tmp_path), (64, 32), CPU)
    rng = np.random.default_rng(1)
    plan = tile_plan(d, 32, 2, rng)
    fg = int(d.defective.sum())
    assert len(plan) == 3 * fg
    for _ in range(20):
        for i, top in tile_plan(d, 32, 2, rng):
            assert 0 <= top <= 64 - 32
    # every defect-centred tile contains its defect centre
    hits = {i: False for i in np.nonzero(d.defective)[0]}
    for _ in range(50):
        for i, top in tile_plan(d, 32, 2, np.random.default_rng(_)):
            if i in hits and top <= d.centres[i] < top + 32:
                hits[i] = True
    assert all(hits.values())
    x, y, v = gather(d, plan[:4], 32)
    assert x.shape == (4, 1, 32, 32)
    assert tile_plan(d, 32, 2, np.random.default_rng(5)) == tile_plan(d, 32, 2, np.random.default_rng(5))


def test_augment_keeps_image_mask_and_valid_aligned(tmp_path):
    d = load_seg(_samples(tmp_path), (64, 32), CPU)
    x, y, v = gather(d, [(i, 0) for i in range(6)], None)
    xa, ya, va, _, _ = augment(x, y, v, np.random.default_rng(3))
    for i in range(6):
        for fl in ((), (-1,), (-2,), (-2, -1)):
            if torch.equal(xa[i], x[i].flip(fl) if fl else x[i]):
                assert torch.equal(ya[i], y[i].flip(fl) if fl else y[i])
                assert torch.equal(va[i], v[i].flip(fl) if fl else v[i])
                break
        else:
            raise AssertionError("augmented image is not a flip of the original")


def test_loss_ignores_padding():
    torch.manual_seed(0)
    logits = torch.randn(2, 1, 8, 8)
    y = (torch.rand(2, 1, 8, 8) > 0.8).float()
    v = torch.ones(2, 1, 8, 8)
    v[:, :, 6:] = 0
    a = seg_loss(logits, y, v, 1.0)
    logits2 = logits.clone()
    logits2[:, :, 6:] = 50.0
    y2 = y.clone()
    y2[:, :, 6:] = 1 - y2[:, :, 6:]
    assert torch.allclose(a, seg_loss(logits2, y2, v, 1.0))
    assert float(seg_loss(logits, y, v, 0.0)) < float(a)


def test_counts_and_dice():
    pred = torch.tensor([[1, 1, 0, 0]])
    y = torch.tensor([[1, 0, 1, 0]])
    v = torch.tensor([[1, 1, 1, 0]])
    c = counts(pred, y, v)
    assert c.tolist() == [1, 1, 1]
    d, iou = dice_iou(c)
    assert abs(d - 0.5) < 1e-12 and abs(iou - 1 / 3) < 1e-12
    assert dice_iou([0, 0, 0]) == (1.0, 1.0)


def test_lr_schedule_warms_up_and_decays_to_zero():
    f = [lr_factor(t, 100, 10) for t in range(100)]
    assert f[0] == 0.1 and f[9] == 1.0 and f[10] == 1.0
    assert all(a >= b for a, b in zip(f[10:], f[11:])) and f[-1] == pytest.approx(1 / 90)
    assert lr_factor(100, 100, 10) == 0.0


@pytest.mark.parametrize("mode", ["full", "tiles"])
def test_trainer_runs_and_is_reproducible(tmp_path, mode):
    s = _samples(tmp_path)
    train, val = load_seg(s[:4], (64, 32), CPU), load_seg(s[4:], (64, 32), CPU)
    cfg = UNetTrainConfig(base=4, mode=mode, tile_h=32, batch=2, steps=6, val_every=3, compile=False, seed=7)
    a = train_unet(cfg, train, val, CPU, log=lambda m: None)
    b = train_unet(cfg, train, val, CPU, log=lambda m: None)
    assert [p["step"] for p in a["curve"]] == [3, 6]
    assert [p["train_loss"] for p in a["curve"]] == [p["train_loss"] for p in b["curve"]]
    assert a["best"]["dice"] == max(p["dice"] for p in a["curve"])
    assert all(torch.equal(a["best_state"][k], b["best_state"][k]) for k in a["best_state"])
    assert a["curve"][-1]["lr"] == 0.0 or cfg.steps == a["steps_run"]


def test_early_stopping(tmp_path):
    s = _samples(tmp_path)
    train, val = load_seg(s[:4], (64, 32), CPU), load_seg(s[4:], (64, 32), CPU)
    cfg = UNetTrainConfig(base=4, batch=2, steps=40, val_every=1, patience=2, lr=0.0, compile=False)
    r = train_unet(cfg, train, val, CPU, log=lambda m: None)
    assert r["steps_run"] == 3          # lr 0: nothing improves after the first validation


def test_dice_ignores_defect_free_samples_so_predicting_nothing_cannot_win():
    # the first pilot's failure: with batch-wide Dice, a defect-free batch cost ~1 unless every
    # probability was ~0, so "predict nothing" scored better than a working segmenter
    v = torch.ones(2, 1, 64, 64)
    y = torch.zeros(2, 1, 64, 64)
    y[0, :, 10:20, 10:20] = 1                          # sample 0 has a defect, sample 1 does not
    good = torch.full((2, 1, 64, 64), -4.0)            # p ~ 0.018 on background
    good[0, :, 10:20, 10:20] = 4.0                     # finds the defect
    nothing = torch.full((2, 1, 64, 64), -12.0)        # predicts nothing anywhere
    assert seg_loss(good, y, v, 1.0) < seg_loss(nothing, y, v, 1.0)
    # a batch without any defect: the Dice term is exactly 0, only the BCE remains
    empty = torch.zeros_like(y)
    assert torch.allclose(seg_loss(good, empty, v, 1.0), seg_loss(good, empty, v, 0.0))


def test_prior_weights_undo_the_tile_class_shift(tmp_path):
    from idefect.training.train_unet import prior_weights

    d = load_seg(_samples(tmp_path), (64, 32), CPU)
    cfg = UNetTrainConfig(mode="tiles", tile_h=32)
    pos_w, neg_w, pri = prior_weights(d, cfg, n_epochs=200)
    assert pri["pi_tiles"] > pri["pi_full"] > 0         # tiles over-represent defects
    assert pos_w == pytest.approx(pri["pi_full"] / pri["pi_tiles"])
    assert neg_w == pytest.approx((1 - pri["pi_full"]) / (1 - pri["pi_tiles"]))
    assert pos_w < 1 < neg_w
    # weighted expected share of defect pixels in tiles equals the whole-image share
    w_share = pos_w * pri["pi_tiles"] / (pos_w * pri["pi_tiles"] + neg_w * (1 - pri["pi_tiles"]))
    assert w_share == pytest.approx(pri["pi_full"])


def test_gradient_clipping_and_stop_at(tmp_path):
    s = _samples(tmp_path)
    train, val = load_seg(s[:4], (64, 32), CPU), load_seg(s[4:], (64, 32), CPU)
    base = dict(base=4, batch=2, steps=8, val_every=2, compile=False, seed=3)
    free = train_unet(UNetTrainConfig(**base), train, val, CPU, log=lambda m: None)
    clip = train_unet(UNetTrainConfig(**base, grad_clip=1e-3), train, val, CPU, log=lambda m: None)
    # the logged norm is the raw one (before clipping), far above the 1e-3 limit
    assert clip["curve"][0]["grad_norm_max"] > 1e-3
    assert clip["curve"][-1]["train_loss"] != free["curve"][-1]["train_loss"]      # clipping changed training
    # an infinite limit and no limit are the same run
    inf = train_unet(UNetTrainConfig(**base, grad_clip=0.0), train, val, CPU, log=lambda m: None)
    assert [p["train_loss"] for p in inf["curve"]] == [p["train_loss"] for p in free["curve"]]
    # stop_at ends early but keeps the schedule of the full budget (same first points)
    part = train_unet(UNetTrainConfig(**base, stop_at=4), train, val, CPU, log=lambda m: None)
    assert [p["step"] for p in part["curve"]] == [2, 4]
    strip = lambda c: [{k: v for k, v in pt.items() if k != "wall_s"} for pt in c]
    assert strip(part["curve"]) == strip(free["curve"][:2])
