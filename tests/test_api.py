"""Phase 4-6 HTTP API: it answers like the Streamlit app, reports problems clearly and is safe under concurrency.

Runs with tiny models (randomly initialised DAGM and KolektorSDD networks, NEU
models trained on the synthetic dataset), so it needs no dataset and no
trained model from the project.
"""

import base64
import copy
import importlib.util
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from idefect.inference.detect import DagmDetector  # noqa: E402
from idefect.inference.input_check import percent  # noqa: E402
from idefect.inference.seen import build_index, save_index  # noqa: E402
from idefect.inference.segment import KolektorSegmenter  # noqa: E402
from test_app_phase4 import _detector_file, _png, _unet_file  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def _api_module():
    spec = importlib.util.spec_from_file_location("idefect_api", REPO_ROOT / "app" / "api.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


API = _api_module()


def _decode(b64: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_UNCHANGED)


@pytest.fixture(scope="module")
def neu_dir(trained, tmp_path_factory):
    """The tiny classical NEU models plus a tiny CNN, in a folder of their own."""
    from idefect.training.train_cnn import train_cnn

    cfg, _ = trained
    out = tmp_path_factory.mktemp("api_neu")
    for f in Path(cfg.output.results_dir).glob("*.joblib"):
        shutil.copy(f, out)
        m = f.with_name(f"{f.stem}_metrics.json")
        if m.exists():
            shutil.copy(m, out)
    c = copy.deepcopy(cfg)
    c.output.results_dir = str(out)
    c.cnn.seeds = [0]
    train_cnn(c)
    assert (out / "custom_cnn.pt").exists()
    return out


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """Tiny DAGM and KolektorSDD models, a seen index and the images it knows."""
    tmp = tmp_path_factory.mktemp("api")
    app_dir = tmp / "app"
    app_dir.mkdir()
    _detector_file(app_dir)
    _unet_file(app_dir)
    rng = np.random.default_rng(5)
    dagm = _png(tmp / "0001.PNG", rng.integers(40, 200, (64, 64), dtype=np.uint8))
    lab = np.zeros((64, 64), np.uint8)
    lab[20:30, 20:40] = 255
    dagm_lab = _png(tmp / "0001_label.PNG", lab)
    kos = _png(tmp / "Part0.png", rng.integers(40, 220, (1250, 500), dtype=np.uint8))
    kos_lab = _png(tmp / "Part0_label.png", np.zeros((1250, 500), np.uint8))
    save_index(build_index([(dagm, "DAGM 2007", "Class1/Train/0001.PNG", "training", str(dagm_lab)),
                            (kos, "KolektorSDD", "kos01/Part0", "test", str(kos_lab))]), app_dir / "seen_index.json")
    odd = _png(tmp / "odd.png", rng.integers(0, 255, (100, 363), dtype=np.uint8))   # not a dataset image
    return {"app_dir": app_dir, "dagm": dagm, "kos": kos, "odd": odd}


@pytest.fixture(scope="module")
def client(setup, neu_dir):
    return TestClient(API.create_app(results_dir=neu_dir, app_dir=setup["app_dir"], device="cpu"))


def _post(client, path, image: Path, **form):
    return client.post(path, files={"file": (image.name, image.read_bytes(), "image/png")},
                       data={k: str(v).lower() if isinstance(v, bool) else v for k, v in form.items()})


def test_health_and_models(client, neu_dir):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["kolektor_segmenter"] and h["dagm_detector"] and h["seen_index"]
    assert h["neu_models"] == len(list(neu_dir.glob("*.joblib"))) + 1
    import sklearn

    assert h["environment"]["sklearn"] == sklearn.__version__ and "python" in h["environment"]
    m = client.get("/models").json()
    assert m["kolektor_segmenter"]["available"] and m["dagm_detector"]["available"]
    assert m["dagm_detector"]["threshold"] == 0.3 and m["kolektor_segmenter"]["source"]["run"] == "tiny"
    assert {r["artifact"] for r in m["neu"]} == {p.name for p in neu_dir.iterdir() if p.suffix in (".joblib", ".pt")}
    assert client.get("/").json()["docs"] == "/docs"


def test_without_models_every_endpoint_says_what_is_missing(tmp_path, setup):
    c = TestClient(API.create_app(results_dir=tmp_path / "none", app_dir=tmp_path / "none", device="cpu"))
    h = c.get("/health").json()
    assert h["neu_models"] == 0 and not h["kolektor_segmenter"] and not h["dagm_detector"]
    m = c.get("/models").json()
    assert m["neu"] == [] and not m["kolektor_segmenter"]["available"] and not m["dagm_detector"]["available"]
    r = _post(c, "/kolektor/segment", setup["odd"])
    assert r.status_code == 503 and "app_models.py" in r.json()["detail"]
    assert _post(c, "/dagm/detect", setup["odd"]).status_code == 503
    r = _post(c, "/neu/classify", setup["odd"], model="x.pt")
    assert r.status_code == 404 and "none" in r.json()["detail"]


def test_dagm_answers_like_the_library(client, setup):
    det = DagmDetector(setup["app_dir"] / "dagm_detector.pt", "cpu")
    for name, role in (("dagm", "training"), ("odd", None)):
        gray = cv2.imread(str(setup[name]), cv2.IMREAD_GRAYSCALE)
        want = det.detect(gray)
        j = _post(client, "/dagm/detect", setup[name]).json()
        assert j["probability"] == pytest.approx(want.probability, abs=1e-6) and j["defective"] == want.defective
        assert j["probability_text"] == percent(want.probability) and j["warnings"] == want.warnings
        assert j["resized"] == want.resized and j["seen"]["role"] == role and j["gradcam_png"] is None
    j = _post(client, "/dagm/detect", setup["dagm"], gradcam=True).json()
    cam = _decode(j["gradcam_png"])
    assert cam.shape == (64, 64) and cam.dtype == np.uint8
    np.testing.assert_allclose(cam / 255.0, det.gradcam(cv2.imread(str(setup["dagm"]), 0)), atol=1 / 255 + 1e-6)
    assert j["annotation"]["defect_pixels"] == 200 and "training images" in j["seen"]["message"]


def test_kolektor_mask_and_map_match_the_library(client, setup):
    seg = KolektorSegmenter(setup["app_dir"] / "kolektor_unet.pt", "cpu")
    for name in ("kos", "odd"):
        gray = cv2.imread(str(setup[name]), cv2.IMREAD_GRAYSCALE)
        want = seg.segment(gray)
        j = _post(client, "/kolektor/segment", setup[name], probability_map=True).json()
        mask = _decode(j["mask_png"])
        assert mask.shape == gray.shape and np.array_equal(mask > 0, want.mask)
        assert j["defect_pixels"] == want.defect_pixels and j["defective"] == want.defective
        assert j["warnings"] == want.warnings and j["threshold"] == want.threshold
        prob = _decode(j["probability_png"])
        assert np.abs(prob / 255.0 - want.probability).max() <= 0.5 / 255 + 1e-6
    j = _post(client, "/kolektor/segment", setup["kos"]).json()
    assert j["probability_png"] is None and j["seen"]["role"] == "test"
    assert j["annotation"] == {"defect_pixels": 0, "dice": None}           # an annotation with no defect


def test_neu_answers_like_the_library_and_compares(client, neu_dir, dummy_dataset):
    from idefect.inference import service as SV
    from idefect.inference.predict import Predictor

    image = next(Path(dummy_dataset).rglob("*.png"))
    rgb, gray = SV.decode_neu(image.read_bytes())
    for art in sorted(neu_dir.glob("*.joblib")) + [neu_dir / "custom_cnn.pt"]:
        want = SV.neu_analyse(Predictor(art), rgb, gray)
        j = _post(client, "/neu/classify", image, model=art.name).json()
        assert j["prediction"] == want.result.label and j["warnings"] == want.warnings
        assert j["confidence"] == pytest.approx(want.result.confidence, abs=1e-6)
    j = _post(client, "/neu/classify", image, model="custom_cnn.pt", compare=True, gradcam=True).json()
    c = j["comparison"]
    assert c["total"] == len(list(neu_dir.glob("*.joblib"))) + 1 and 1 <= c["agreeing"] <= c["total"]
    assert c["message"].startswith(f"{c['agreeing']} of {c['total']} models say {c['majority']}")
    assert _decode(j["gradcam_png"]).shape == tuple(j["gradcam_size"][::-1])
    r = _post(client, "/neu/classify", image, model=next(neu_dir.glob("*.joblib")).name, gradcam=True)
    assert r.status_code == 422


def test_neu_crops_non_square_uploads(client, neu_dir, setup):
    j = _post(client, "/neu/classify", setup["odd"], model="custom_cnn.pt").json()
    assert j["cropped"] and j["width"] == 363 and j["height"] == 100 and "centred" in j["warnings"][0]
    j = _post(client, "/neu/classify", setup["odd"], model="custom_cnn.pt", crop=False).json()
    assert not j["cropped"] and "stretches" in j["warnings"][0]


def test_bad_uploads_are_refused_clearly(client, setup, monkeypatch):
    r = client.post("/dagm/detect", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert r.status_code == 400 and "could not be read" in r.json()["detail"]
    assert client.post("/dagm/detect", files={"file": ("e.png", b"", "image/png")}).status_code == 400
    assert client.post("/dagm/detect").status_code == 422                 # no file at all
    monkeypatch.setattr(API, "MAX_BYTES", 100)
    assert _post(client, "/dagm/detect", setup["dagm"]).status_code == 413
    monkeypatch.setattr(API, "MAX_BYTES", 20 * 1024 * 1024)
    monkeypatch.setattr(API, "MAX_SIDE", 300)
    r = _post(client, "/kolektor/segment", setup["kos"])
    assert r.status_code == 413 and "300 px" in r.json()["detail"]


def test_huge_images_in_small_files_are_refused_before_decoding(client, monkeypatch):
    """A 15,000 x 15,000 PNG is about 240 KB: it must get a 413 from its header, not be decoded (or crash)."""
    from idefect.inference import seen as seen_mod
    from idefect.inference import service as SV

    def never(*_a, **_k):
        raise AssertionError("decoded before the size check")

    monkeypatch.setattr(SV, "decode_neu", never)
    monkeypatch.setattr(seen_mod, "decode_gray", never)
    for side in (5000, 15000):              # 15,000: beyond Pillow's own decompression-bomb limit
        data = cv2.imencode(".png", np.zeros((side, side), np.uint8))[1].tobytes()
        assert len(data) < 1024 * 1024
        for path, form in (("/neu/classify", {"model": "any"}), ("/kolektor/segment", {}), ("/dagm/detect", {})):
            r = client.post(path, files={"file": ("big.png", data, "image/png")}, data=form)
            assert r.status_code == 413 and "4096 px" in r.json()["detail"], (side, path, r.text)


def test_concurrent_requests_give_the_sequential_answers(client, setup):
    """Grad-CAM hooks on a shared network must not mix between requests."""
    jobs = [("/dagm/detect", setup[n], {"gradcam": True}) for n in ("dagm", "odd")] * 4
    jobs += [("/kolektor/segment", setup["odd"], {})] * 2
    alone = [_post(client, p, f, **kw).json() for p, f, kw in jobs]
    with ThreadPoolExecutor(8) as pool:
        together = list(pool.map(lambda j: _post(client, j[0], j[1], **j[2]).json(), jobs))
    assert together == alone


def test_api_and_streamlit_app_say_the_same(client, setup, monkeypatch):
    """The two front ends: same verdicts, numbers, warnings and seen messages for the same uploads."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("IDEFECT_APP_DIR", str(setup["app_dir"]))
    monkeypatch.setenv("IDEFECT_RESULTS_DIR", str(setup["app_dir"] / "no_neu_models"))
    for dagm_img, kos_img in ((setup["dagm"], setup["kos"]), (setup["odd"], setup["odd"])):
        at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"), default_timeout=180)
        at.run()
        at.checkbox(key="dagm_gradcam").uncheck()
        at.file_uploader(key="dagm_upload").upload(dagm_img.name, dagm_img.read_bytes(), "image/png")
        at.file_uploader(key="kos_upload").upload(kos_img.name, kos_img.read_bytes(), "image/png")
        at.run()
        assert not at.exception
        shown = {m.label: m.value for m in at.metric}
        said = {e.value for kind in ("info", "warning", "success") for e in getattr(at, kind)}
        d = _post(client, "/dagm/detect", dagm_img).json()
        k = _post(client, "/kolektor/segment", kos_img).json()
        assert shown["Verdict"] == ("defective" if d["defective"] else "normal")
        assert shown["Probability of a defect"] == d["probability_text"]
        assert shown["Defect found"] == ("yes" if k["defective"] else "no")
        assert shown["Defect pixels"] == f"{k['defect_pixels']:,}"
        assert shown["Highest pixel probability"] == k["highest_probability_text"]
        for msg in [d["seen"]["message"], k["seen"]["message"], *d["warnings"], *k["warnings"]]:
            assert msg in said, msg
