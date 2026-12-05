"""Phase 4-5 app: input helpers, the seen index, the DAGM detector, the KolektorSDD segmenter and the new tabs."""

import dataclasses
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from idefect.inference.detect import DagmDetector, reference_warnings
from idefect.inference.input_check import agreement, centre_square, percent
from idefect.inference.seen import build_index, decode_gray, load_index, lookup, pixel_key, save_index
from idefect.inference.segment import GRID, NATIVE_WIDTH, TRAIN_CANVAS, KolektorSegmenter, canvas_for, right_pad
from idefect.models.unet import UNet
from idefect.training.train_dagm import DagmTrainConfig, build_model

REPO_ROOT = Path(__file__).resolve().parents[1]
REF = {"mean": {"min": 20.0, "max": 230.0}, "std": {"min": 5.0, "max": 90.0}}


def test_percent_never_shows_100():
    assert percent(0.5) == "50.0%" and percent(1.0) == "above 99.999%" and percent(0.0) == "0.0%"
    for x in (0.9996, 0.99999, 0.9999999, 0.99951):
        s = percent(x)
        assert "100" not in s.split(".")[0] or s.startswith("above")
    assert percent(0.9996) == "99.96%" and percent(0.999999999) == "above 99.999%"


def test_size_problem_reads_the_header_only():
    from idefect.inference.service import MAX_SIDE, size_problem

    ok = cv2.imencode(".png", np.zeros((1250, 500), np.uint8))[1].tobytes()
    wide = cv2.imencode(".png", np.zeros((10, MAX_SIDE + 1), np.uint8))[1].tobytes()
    assert size_problem(ok) is None and size_problem(b"not an image") is None
    assert f"{MAX_SIDE + 1} x 10" in size_problem(wide) and size_problem(ok, max_side=400) is not None


def test_centre_square_and_agreement():
    img = np.arange(683 * 494).reshape(683, 494)
    sq = centre_square(img)
    assert sq.shape == (494, 494) and sq[0, 0] == img[(683 - 494) // 2, 0]
    assert centre_square(np.zeros((5, 5))).shape == (5, 5)
    a = agreement(["a", "b", "a", "c"])
    assert a == {"majority": "a", "share": 0.5, "distinct": 3}
    assert agreement([])["majority"] is None


def _png(path, arr):
    assert cv2.imwrite(str(path), arr)
    return path


def test_seen_index_exact_pixels_and_roles(tmp_path):
    rng = np.random.default_rng(0)
    a = _png(tmp_path / "a.png", rng.integers(0, 255, (32, 40), dtype=np.uint8))
    b = _png(tmp_path / "b.png", rng.integers(0, 255, (32, 40), dtype=np.uint8))
    idx = build_index([(a, "DAGM 2007", "A", "training", "lab_a.png"), (b, "DAGM 2007", "B", "test", "")])
    save_index(idx, tmp_path / "i.json")
    idx = load_index(tmp_path / "i.json")
    up = decode_gray(Path(a).read_bytes())                     # an uploaded copy decodes to the same pixels
    hit = lookup(idx, up)
    assert hit == {"dataset": "DAGM 2007", "id": "A", "role": "training", "label": "lab_a.png"}
    assert lookup(idx, decode_gray(Path(b).read_bytes()))["role"] == "test"
    changed = up.copy()
    changed[0, 0] ^= 1                                        # one pixel differs: not the same image
    assert lookup(idx, changed) is None and lookup(None, up) is None
    assert pixel_key(up[:, :32]) != pixel_key(up[:, 8:])
    assert decode_gray(b"not an image") is None
    c = _png(tmp_path / "c.png", cv2.imread(str(a), cv2.IMREAD_GRAYSCALE))
    with pytest.raises(ValueError):                           # the same pixels may not have two roles
        build_index([(a, "D", "A", "training", ""), (c, "D", "C", "test", "")])


def _detector_file(tmp_path, size=64, threshold=0.3):
    torch.manual_seed(0)
    cfg = DagmTrainConfig(arch="resnet18_imagenet")
    net = build_model(cfg, pretrained=False)
    path = tmp_path / "dagm_detector.pt"
    torch.save({"state_dict": net.state_dict(), "config": dataclasses.asdict(cfg), "size": size, "threshold": threshold,
                "source": {"run": "tiny", "weights": "final", "trained_on": "nothing"},
                "validation": {"n": 10, "at": {f"{threshold:g}": {"errors": 1}}}, "reference": REF}, path)
    return path


def _unet_file(tmp_path, threshold=0.5):
    torch.manual_seed(0)
    net = UNet(1, 4)
    path = tmp_path / "kolektor_unet.pt"
    torch.save({"state_dict": net.state_dict(), "config": {"base": 4}, "norm": [0.5, 0.2], "threshold": threshold,
                "source": {"run": "tiny", "weights": "best validation", "trained_on": "nothing"},
                "test": {"dice": 0.5, "images": 3, "fp_images": 1, "normal_images": 2}, "reference": REF}, path)
    return path


def test_dagm_detector(tmp_path):
    det = DagmDetector(_detector_file(tmp_path), "cpu")
    rng = np.random.default_rng(1)
    img = rng.integers(30, 200, (64, 64), dtype=np.uint8)
    r = det.detect(img)
    assert 0.0 <= r.probability <= 1.0 and r.defective == (r.probability > 0.3) and not r.resized
    assert r.warnings == []
    big = cv2.resize(img, (100, 80))
    r2 = det.detect(big)
    assert r2.resized and any("was resized" in w for w in r2.warnings)
    assert det.prepare(big).shape == (64, 64)
    np.testing.assert_allclose(det.probability(big), det.probability(cv2.resize(big, (64, 64), interpolation=cv2.INTER_AREA)))
    cam = det.gradcam(img)
    assert cam.shape == (64, 64) and cam.min() >= 0 and cam.max() <= 1
    dark = np.full((64, 64), 5, np.uint8)
    assert any("brightness" in w for w in det.detect(dark).warnings)
    assert reference_warnings(dark, None) == []


def test_kolektor_segmenter(tmp_path):
    assert canvas_for((1250, 500)) == TRAIN_CANVAS and canvas_for((1300, 530)) == (1312, 544)
    seg = KolektorSegmenter(_unet_file(tmp_path, threshold=0.5), "cpu")
    rng = np.random.default_rng(2)
    img = rng.integers(40, 220, (1250, 500), dtype=np.uint8)
    r = seg.segment(img)
    assert r.probability.shape == img.shape and r.mask.shape == img.shape
    assert (r.mask == (r.probability > 0.5)).all() and r.defect_pixels == int(r.mask.sum())
    assert r.defective == (r.defect_pixels > 0) and r.warnings == []
    small = img[:300, :200]
    rs = seg.segment(small)
    assert rs.probability.shape == small.shape and any("native resolution" in w for w in rs.warnings)


def test_kolektor_width_alignment(tmp_path):
    """The right edge lands where 500 px training images ended on the 16 px grid; native images are untouched."""
    assert right_pad(NATIVE_WIDTH) == 0
    for w in range(1, 1300):
        assert 0 <= right_pad(w) < GRID and (w + right_pad(w)) % GRID == NATIVE_WIDTH % GRID
    seg = KolektorSegmenter(_unet_file(tmp_path, threshold=0.5), "cpu")
    rng = np.random.default_rng(3)
    img = rng.integers(40, 220, (1250, 500), dtype=np.uint8)
    np.testing.assert_array_equal(seg.probability(img), seg.probability(img, align=False))
    for h, w in ((256, 363), (300, 299), (40, 1), (1300, 530)):
        crop = np.ascontiguousarray(np.tile(img, (2, 2))[:h, :w])
        p = seg.probability(crop)
        assert p.shape == (h, w) and np.isfinite(p).all()
    narrow = img[:256, :363]                    # the aligned path is what the app uses
    np.testing.assert_allclose(seg.segment(narrow).probability, seg.probability(narrow))
    np.testing.assert_allclose(seg.probability(narrow), seg.probability(
        np.pad(narrow, ((0, 0), (0, right_pad(363))), mode="symmetric"), align=False)[:, :363], atol=1e-6)


def test_app_tabs_detect_segment_and_seen(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app_dir = tmp_path / "app"
    app_dir.mkdir()
    _detector_file(app_dir)
    _unet_file(app_dir)
    rng = np.random.default_rng(3)
    dagm_img = _png(tmp_path / "0001.PNG", rng.integers(40, 200, (64, 64), dtype=np.uint8))
    lab = np.zeros((64, 64), np.uint8)
    lab[20:30, 20:40] = 255
    dagm_lab = _png(tmp_path / "0001_label.PNG", lab)
    kos_img = _png(tmp_path / "Part0.png", rng.integers(40, 220, (1250, 500), dtype=np.uint8))
    save_index(build_index([(dagm_img, "DAGM 2007", "Class1/Train/0001.PNG", "training", str(dagm_lab)),
                            (kos_img, "KolektorSDD", "kos01/Part0", "test", "")]), app_dir / "seen_index.json")
    monkeypatch.setenv("IDEFECT_APP_DIR", str(app_dir))
    monkeypatch.setenv("IDEFECT_RESULTS_DIR", str(tmp_path / "no_neu_models"))
    at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"), default_timeout=180)
    at.run()
    assert not at.exception
    at.file_uploader(key="dagm_upload").upload(dagm_img.name, dagm_img.read_bytes(), "image/png")
    at.file_uploader(key="kos_upload").upload(kos_img.name, kos_img.read_bytes(), "image/png")
    at.run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Verdict"] in ("defective", "normal") and "Probability of a defect" in metrics
    assert metrics["Defect found"] in ("yes", "no") and "Defect pixels" in metrics
    assert any("training" in w.value for w in at.warning)          # the DAGM upload is a training image
    assert any("held-out test image" in s.value for s in at.success)
    big = cv2.imencode(".png", np.zeros((5000, 5000), np.uint8))[1].tobytes()   # about 30 KB
    at.file_uploader(key="dagm_upload").upload("big.png", big, "image/png")
    at.file_uploader(key="kos_upload").upload("big.png", big, "image/png")
    at.run()
    assert not at.exception
    assert sum("4096 px" in e.value for e in at.error) == 2      # refused from the header, in both tabs
    assert not at.metric
