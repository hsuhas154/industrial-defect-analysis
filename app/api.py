#!/usr/bin/env python3
"""HTTP API for the trained models (Phase 4-6): the Streamlit app's answers, for other programs.

A program sends an image and gets JSON back. Every prediction, warning and
"has the model seen this image" message comes from the same library code the
app uses (``idefect.inference``), so the API and the app always agree; a test
checks that.

    GET  /health            is the service up, which models are on disk, and the library versions
    GET  /models            each model's provenance, threshold and test result
    POST /neu/classify      which of the six NEU defects (one model, or all of them)
    POST /kolektor/segment  where the defect is: a mask as a PNG, plus counts
    POST /dagm/detect       is there a defect: verdict and probability

Images and maps travel as base64-encoded PNG text inside the JSON (a native
KolektorSDD probability map is 4 to 9 KB as a PNG and about 14 MB as a JSON
list). Grad-CAM and the probability map are off by default: Grad-CAM makes a
CPU request 4 to 5 times slower.

Run from the repository root (interactive docs at http://localhost:8000/docs):
    uvicorn api:app --app-dir app --port 8000

Settings (environment): IDEFECT_RESULTS_DIR (NEU models, default
experiments/results), IDEFECT_APP_DIR (KolektorSDD and DAGM models and the seen
index, default experiments/app), IDEFECT_DEVICE (cpu or cuda; default: cuda if
available).
"""

import base64
import os
import sys
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import idefect  # noqa: E402
from idefect.inference import service as SV  # noqa: E402
from idefect.inference.input_check import is_colour, percent  # noqa: E402

MAX_BYTES = 20 * 1024 * 1024        # largest upload accepted
MAX_SIDE = SV.MAX_SIDE              # largest image side accepted (the U-Net runs on the whole image)


# ------------------------------------------------------------------ responses
class Seen(BaseModel):
    role: Optional[str] = None          # training, validation, test, or null: not a dataset image
    dataset: Optional[str] = None
    id: Optional[str] = None
    message: str


class Annotation(BaseModel):
    defect_pixels: int                  # pixels the dataset's annotation marks as defect
    dice: Optional[float] = None        # KolektorSDD: Dice of the predicted mask with it (null: both empty)


class NeuRow(BaseModel):
    artifact: str
    model: str
    prediction: str
    confidence: Optional[float] = None
    confidence_text: Optional[str] = None
    test_macro_f1: Optional[float] = None


class NeuComparison(BaseModel):
    rows: List[NeuRow]
    majority: Optional[str]
    agreeing: int
    total: int
    distinct: int
    validation_floor: Optional[float]   # on 95% of NEU validation images at least this share of models agree
    unusual: bool                       # disagreement beyond that: the image is probably unlike NEU data
    message: str


class NeuResponse(BaseModel):
    artifact: str
    model: str
    prediction: str
    confidence: Optional[float] = None  # as computed (float32 for CNNs); confidence_text never shows 100%
    confidence_text: Optional[str] = None
    probabilities: Optional[Dict[str, float]] = None
    width: int
    height: int
    cropped: bool                       # a non-square upload was centre-cropped to a square
    colour: bool
    warnings: List[str]
    note: str
    comparison: Optional[NeuComparison] = None
    gradcam_png: Optional[str] = None   # Grad-CAM map (0 to 255) on the image the CNN sees, base64 PNG
    gradcam_size: Optional[List[int]] = None


class KolektorResponse(BaseModel):
    model: str
    defective: bool                     # at least one pixel above the threshold (the Phase 4-2 image decision)
    defect_pixels: int
    highest_probability: float
    highest_probability_text: str
    threshold: float
    width: int
    height: int
    warnings: List[str]
    seen: Optional[Seen] = None         # null when the seen index has not been built
    annotation: Optional[Annotation] = None
    mask_png: str                       # 255 where the probability is above the threshold, base64 PNG
    probability_png: Optional[str] = None  # probability x 255, rounded, base64 PNG (on request)
    note: str


class DagmResponse(BaseModel):
    model: str
    defective: bool
    probability: float                  # as computed in float32; probability_text never shows 100%
    probability_text: str
    threshold: float
    width: int
    height: int
    resized: bool
    warnings: List[str]
    seen: Optional[Seen] = None
    annotation: Optional[Annotation] = None
    gradcam_png: Optional[str] = None   # Grad-CAM map (0 to 255) on the 512 x 512 image the network sees
    note: str


# ------------------------------------------------------------------ helpers
def png_b64(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(image))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def to_u8(values: np.ndarray) -> np.ndarray:
    """A map in [0, 1] as 8-bit levels (steps of 1/255)."""
    return np.round(np.clip(values, 0, 1) * 255).astype(np.uint8)


def read_bytes(file: UploadFile) -> bytes:
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    if not data:
        raise HTTPException(400, "The file is empty.")
    problem = SV.size_problem(data, MAX_SIDE)       # from the header, before the pixels are decoded
    if problem:
        raise HTTPException(413, problem)
    return data


def check_size(shape) -> None:
    if max(shape[:2]) > MAX_SIDE:
        raise HTTPException(413, f"The image is {shape[1]} x {shape[0]}; the largest side accepted is {MAX_SIDE} px.")


def unreadable() -> HTTPException:
    return HTTPException(400, "The file could not be read as an image.")


class Models:
    """Loads each model once, on first use, and runs one model call at a time.

    One lock serializes the model calls: Grad-CAM attaches hooks to a shared
    network, so two requests must not interleave inside it, and one laptop GPU
    or CPU gains little from running two at once.
    """

    def __init__(self, results_dir: Path, app_dir: Path, device: str):
        self.results_dir, self.app_dir, self.device = Path(results_dir), Path(app_dir), device
        self._cache: Dict[str, object] = {}
        self.lock = threading.Lock()

    def _get(self, key: str, load: Callable[[], object]):
        if key not in self._cache:
            self._cache[key] = load()
        return self._cache[key]

    def artifacts(self) -> Dict[str, Path]:
        return {a.name: a for a in SV.find_artifacts(self.results_dir)}

    def neu(self, name: str):
        from idefect.inference.predict import Predictor

        arts = self.artifacts()
        if name not in arts:
            raise HTTPException(404, f"No NEU model '{name}'. Available: {', '.join(arts) or 'none'} (GET /models).")
        return self._get(f"neu:{name}", lambda: Predictor(arts[name]))

    def segmenter(self):
        from idefect.inference.segment import KolektorSegmenter

        path = self.app_dir / "kolektor_unet.pt"
        if not path.exists():
            raise HTTPException(503, "The KolektorSDD U-Net has not been exported: run python scripts/app_models.py.")
        return self._get("kolektor", lambda: KolektorSegmenter(path, self.device))

    def detector(self):
        from idefect.inference.detect import DagmDetector

        path = self.app_dir / "dagm_detector.pt"
        if not path.exists():
            raise HTTPException(503, "The DAGM detector has not been exported: run python scripts/app_models.py.")
        return self._get("dagm", lambda: DagmDetector(path, self.device))

    def seen(self, gray: np.ndarray, model_name: str):
        """(report for the response or None if there is no index, the index entry or None)."""
        from idefect.inference.seen import load_index, lookup

        idx = self._get("seen", lambda: load_index(self.app_dir / "seen_index.json"))
        if idx is None:
            return None, None
        hit = lookup(idx, gray)
        report = SV.seen_report(hit, model_name)
        return Seen(**{k: report[k] for k in ("role", "dataset", "id", "message")}), hit


def default_device() -> str:
    import torch

    return os.environ.get("IDEFECT_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ the app
def create_app(results_dir: Optional[Path] = None, app_dir: Optional[Path] = None,
               device: Optional[str] = None) -> FastAPI:
    results_dir = Path(results_dir or os.environ.get("IDEFECT_RESULTS_DIR", _ROOT / "experiments" / "results"))
    app_dir = Path(app_dir or os.environ.get("IDEFECT_APP_DIR", _ROOT / "experiments" / "app"))
    models = Models(results_dir, app_dir, device or default_device())

    api = FastAPI(
        title="Industrial Surface Defect Analysis API",
        version=idefect.__version__,
        description="The trained models of the project behind an HTTP API: NEU defect classification, "
                    "KolektorSDD defect segmentation and DAGM 2007 defect detection. The answers, warnings and "
                    "seen-image checks are the Streamlit app's (one shared implementation). Images go in as file "
                    "uploads; masks and maps come back as base64-encoded PNG.",
    )
    api.state.models = models

    @api.get("/", summary="Where to start")
    def root():
        return {"service": api.title, "version": api.version, "docs": "/docs", "health": "/health"}

    @api.get("/health", summary="Is the service up, which models are on disk, and which library versions")
    def health():
        from idefect.experiment_log import environment_info

        try:
            import xgboost

            xgb = xgboost.__version__
        except ImportError:
            xgb = None
        return {
            "status": "ok",
            "device": models.device,
            "neu_models": len(models.artifacts()),
            "neu_agreement_reference": (app_dir / "neu_agreement.json").exists(),
            "kolektor_segmenter": (app_dir / "kolektor_unet.pt").exists(),
            "dagm_detector": (app_dir / "dagm_detector.pt").exists(),
            "seen_index": (app_dir / "seen_index.json").exists(),
            # the same keys as the "environment" of every metrics file, so a deployment can be compared
            # with the training environment (scripts/docker_check.py does)
            "environment": {**environment_info(), "xgboost": xgb},
        }

    @api.get("/models", summary="Each model's provenance, threshold and test result")
    def model_list():
        out: Dict[str, object] = {"neu": []}
        for name, art in models.artifacts().items():
            m = SV.load_test_metrics(art) or {}
            out["neu"].append({"artifact": name, "test_accuracy": m.get("accuracy"),
                               "test_macro_f1": m.get("macro_f1")})
        with models.lock:
            for key, getter in (("kolektor_segmenter", models.segmenter), ("dagm_detector", models.detector)):
                try:
                    model = getter()
                except HTTPException as err:
                    out[key] = {"available": False, "detail": err.detail}
                    continue
                meta = model.meta
                out[key] = {"available": True, "threshold": model.threshold, "source": meta.get("source"),
                            **{k: meta[k] for k in ("test", "validation", "threshold_rule", "threshold_evidence")
                               if k in meta}}
        test_path = app_dir / "dagm_detector_test.json"
        if out["dagm_detector"].get("available") and test_path.exists():
            import json

            out["dagm_detector"]["test_check"] = json.loads(test_path.read_text())
        return out

    @api.post("/neu/classify", response_model=NeuResponse, summary="Which NEU defect class")
    def neu_classify(
        file: UploadFile = File(..., description="A steel-surface image (NEU images are 200 x 200 grayscale)"),
        model: str = Form(..., description="An artifact name from GET /models, for example resnet18_imagenet_full.pt"),
        crop: bool = Form(True, description="Centre-crop a non-square image to a square (else it is stretched)"),
        compare: bool = Form(False, description="Also run every NEU model and report how far they agree"),
        gradcam: bool = Form(False, description="Add the Grad-CAM map (CNN models only; slower)"),
    ):
        decoded = SV.decode_neu(read_bytes(file))
        if decoded is None:
            raise unreadable()
        rgb, gray = decoded
        check_size(gray.shape)
        with models.lock:
            predictor = models.neu(model)
            if gradcam and predictor._backend != "cnn":
                raise HTTPException(422, "Grad-CAM applies to CNN models (.pt) only.")
            a = SV.neu_analyse(predictor, rgb, gray, crop)
            r = a.result
            comparison = None
            if compare:
                arts = models.artifacts()
                c = SV.neu_compare([(n, models.neu(n), SV.load_test_metrics(p)) for n, p in arts.items()], a.image,
                                   SV.agreement_reference(app_dir / "neu_agreement.json", list(arts)))
                rows = [NeuRow(artifact=n, model=row["model"], prediction=row["prediction"],
                               confidence=row["confidence"],
                               confidence_text=None if row["confidence"] is None else percent(row["confidence"]),
                               test_macro_f1=row["test macro F1"]) for n, row in zip(arts, c.rows)]
                comparison = NeuComparison(rows=rows, majority=c.majority, agreeing=c.agreeing, total=c.total,
                                           distinct=c.distinct, validation_floor=c.floor, unusual=c.unusual,
                                           message=c.message)
            cam_png = cam_size = None
            if gradcam:
                _proc, cam = SV.neu_gradcam(predictor, a.image)
                cam_png, cam_size = png_b64(to_u8(cam)), [int(cam.shape[1]), int(cam.shape[0])]
        return NeuResponse(
            artifact=model, model=r.model_kind, prediction=r.label, confidence=r.confidence,
            confidence_text=None if r.confidence is None else percent(r.confidence), probabilities=r.probabilities,
            width=a.width, height=a.height, cropped=a.cropped, colour=bool(is_colour(rgb)), warnings=a.warnings,
            note=SV.CLOSED_SET_NEU, comparison=comparison, gradcam_png=cam_png, gradcam_size=cam_size)

    @api.post("/kolektor/segment", response_model=KolektorResponse, summary="Where the defect is (KolektorSDD)")
    def kolektor_segment(
        file: UploadFile = File(..., description="A KolektorSDD image (500 px wide, 1,235 to 1,285 px high)"),
        probability_map: bool = Form(False, description="Also return the per-pixel probability as an 8-bit PNG"),
    ):
        from idefect.inference.seen import decode_gray

        gray = decode_gray(read_bytes(file))
        if gray is None:
            raise unreadable()
        check_size(gray.shape)
        with models.lock:
            seg = models.segmenter()
            seen, hit = models.seen(gray, "U-Net")
            res = seg.segment(gray)
        truth = SV.annotation(hit, gray.shape)
        ann = None if truth is None else Annotation(defect_pixels=int(truth.sum()),
                                                    dice=SV.dice(res.mask, truth) if truth.any() else None)
        top = float(res.probability.max())
        return KolektorResponse(
            model=seg.meta["source"]["run"], defective=res.defective, defect_pixels=res.defect_pixels,
            highest_probability=top, highest_probability_text=percent(top), threshold=res.threshold,
            width=int(gray.shape[1]), height=int(gray.shape[0]), warnings=res.warnings, seen=seen, annotation=ann,
            mask_png=png_b64(res.mask.astype(np.uint8) * 255),
            probability_png=png_b64(to_u8(res.probability)) if probability_map else None,
            note="The U-Net finds where a defect is, not what kind. A defect counts as found when at least one "
                 "pixel is above the threshold (the Phase 4-2 image decision).")

    @api.post("/dagm/detect", response_model=DagmResponse, summary="Is there a defect (DAGM 2007)")
    def dagm_detect(
        file: UploadFile = File(..., description="A DAGM texture image (512 x 512 grayscale)"),
        gradcam: bool = Form(False, description="Add the Grad-CAM map (slower: about 4 times on a CPU)"),
    ):
        from idefect.inference.seen import decode_gray

        gray = decode_gray(read_bytes(file))
        if gray is None:
            raise unreadable()
        check_size(gray.shape)
        with models.lock:
            det = models.detector()
            seen, hit = models.seen(gray, "detector")
            res = det.detect(gray)
            cam = det.gradcam(gray) if gradcam else None
        truth = SV.annotation(hit, gray.shape)
        return DagmResponse(
            model=det.meta["source"]["run"], defective=res.defective, probability=res.probability,
            probability_text=percent(res.probability), threshold=res.threshold, width=int(gray.shape[1]),
            height=int(gray.shape[0]), resized=res.resized, warnings=res.warnings, seen=seen,
            annotation=None if truth is None else Annotation(defect_pixels=int(truth.sum())),
            gradcam_png=None if cam is None else png_b64(to_u8(cam)),
            note="The detector is closed-set: it always answers normal or defective, even for an image that is "
                 "not a DAGM texture.")

    return api


app = create_app()
