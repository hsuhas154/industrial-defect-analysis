"""What the app and the API say about an upload, written once so the two always agree.

The Streamlit app (``app/streamlit_app.py``) and the HTTP API (``app/api.py``)
are two front ends for the same answers: they decode an upload, crop it, run
the model, add the same warnings and the same "has the model seen this image"
message through the functions here. Neither front end computes a prediction or
a warning on its own; a test drives both with the same images and compares.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from idefect.inference.input_check import agreement, centre_square, check_input, percent

UPLOAD_TYPES = ["bmp", "png", "jpg", "jpeg", "tif", "tiff"]
MAX_SIDE = 4096                     # largest image side accepted (the U-Net runs on the whole image)
CLOSED_SET_NEU = ("All models are closed-set: they always pick one of the six NEU classes, "
                  "even for images that show none of them.")


# ------------------------------------------------------------------ decoding
def size_problem(data: bytes, max_side: int = MAX_SIDE) -> Optional[str]:
    """Why an upload is too large, read from its header before any pixel is decoded; None if it is not.

    A small file can hold a huge image (a 240 KB PNG of 15,000 x 15,000 pixels),
    so the size is checked before decoding. If Pillow cannot read the header,
    decoding decides whether the file is an image at all.
    """
    import warnings

    from PIL import Image, UnidentifiedImageError

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as img:
                w, h = img.size
    except Image.DecompressionBombError:
        return f"The image has more pixels than Pillow will open; the largest side accepted is {max_side} px."
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return None
    if max(w, h) > max_side:
        return f"The image is {w} x {h}; the largest side accepted is {max_side} px."
    return None


def decode_neu(data: bytes) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(RGB, grayscale) arrays of an uploaded file, read as the NEU app always read it (Pillow); None if unreadable."""
    from PIL import Image, UnidentifiedImageError

    try:
        img = Image.open(io.BytesIO(data))
        return np.array(img.convert("RGB")), np.array(img.convert("L"))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        return None


# ------------------------------------------------------------------ seen check
def seen_report(hit: Optional[Dict[str, str]], model_name: str) -> Dict[str, Optional[str]]:
    """What to tell the user about an exact-pixel index hit (``None``: not a dataset image).

    ``level`` is how the app shows it: info, warning (training image) or success (test image).
    """
    if hit is None:
        return {"role": None, "dataset": None, "id": None, "level": "info",
                "message": "Not a dataset image (no exact pixel match): the model has not seen it."}
    base = {"role": hit["role"], "dataset": hit["dataset"], "id": hit["id"]}
    name = f"{hit['dataset']} image {hit['id']}"
    if hit["role"] == "training":
        return {**base, "level": "warning",
                "message": f"This is {name}, one of the {model_name}'s training images: the result shows what it "
                           "learned, not how well it generalizes."}
    if hit["role"] == "validation":
        return {**base, "level": "info",
                "message": f"This is {name}, a validation image: it was not trained on, but it helped choose the "
                           "model's threshold, so the result is slightly optimistic."}
    return {**base, "level": "success", "message": f"This is {name}, a held-out test image: a fair test."}


def annotation(hit: Optional[Dict[str, str]], shape: Tuple[int, int]) -> Optional[np.ndarray]:
    """The ground-truth mask of a matched dataset image (bool array), if it is on disk and fits the upload."""
    import cv2

    if not hit or not hit.get("label") or not Path(hit["label"]).exists():
        return None
    m = cv2.imread(hit["label"], cv2.IMREAD_GRAYSCALE)
    if m is None or m.shape != tuple(shape):
        return None
    return m > 0


def dice(pred: np.ndarray, truth: np.ndarray) -> Optional[float]:
    """Dice of two masks; None when both are empty."""
    denom = int(pred.sum() + truth.sum())
    return 2 * int((pred & truth).sum()) / denom if denom else None


# ------------------------------------------------------------------ NEU
def find_artifacts(results_dir: str | Path) -> List[Path]:
    d = Path(results_dir)
    if not d.exists():
        return []
    return sorted(d.glob("*.joblib")) + sorted(d.glob("*.pt"))


def load_test_metrics(artifact: Path) -> Optional[Dict]:
    """Test-split metrics saved next to the artifact by the training script."""
    path = artifact.with_name(f"{artifact.stem}_metrics.json")
    return json.loads(path.read_text()) if path.exists() else None


def agreement_reference(path: str | Path, names: Sequence[str]) -> Optional[Dict]:
    """The NEU validation agreement reference, if it was computed for exactly these models."""
    p = Path(path)
    if not p.exists():
        return None
    ref = json.loads(p.read_text())
    return ref if sorted(ref["models"]) == sorted(names) else None


@dataclass
class NeuAnalysis:
    image: np.ndarray                   # what the model is given (centre-cropped if asked)
    result: object                      # idefect.inference.predict.PredictionResult
    warnings: List[str]
    width: int
    height: int
    cropped: bool


def neu_analyse(predictor, rgb: np.ndarray, gray: np.ndarray, crop: bool = True) -> NeuAnalysis:
    """Predict a NEU class with the app's input handling and warnings."""
    h, w = gray.shape
    square = h == w
    image = centre_square(gray) if (crop and not square) else gray
    result = predictor.predict(image)
    warnings = check_input(rgb, predictor.reference, result.confidence, predictor.kind,
                           n_neighbors=predictor.n_neighbors)
    if not square:
        warnings.insert(0, f"The image is not square ({w} x {h}); the models see its centred "
                           f"{min(h, w)} x {min(h, w)} square." if crop else
                        f"The image is not square ({w} x {h}) and is resized to a square, which stretches its "
                        "texture more in one direction than the other; centre-cropping keeps its proportions.")
    return NeuAnalysis(image, result, warnings, w, h, crop and not square)


@dataclass
class Comparison:
    rows: List[Dict]                    # model, prediction, confidence (float or None), test macro F1
    majority: Optional[str]
    agreeing: int
    total: int
    distinct: int
    floor: Optional[float]              # validation reference (None if not available for these models)
    unusual: bool                       # disagreement beyond the validation reference
    message: str = field(default="")


def neu_compare(entries: Sequence[Tuple[str, object, Optional[Dict]]], image: np.ndarray,
                reference: Optional[Dict]) -> Comparison:
    """Every model on one image. ``entries``: (artifact name, predictor, its test metrics or None)."""
    rows = []
    for _name, predictor, metrics in entries:
        r = predictor.predict(image)
        rows.append({"model": r.model_kind, "prediction": r.label, "confidence": r.confidence,
                     "test macro F1": (metrics or {}).get("macro_f1")})
    ag = agreement([r["prediction"] for r in rows])
    n = len(rows)
    agreeing = round(ag["share"] * n) if n else 0
    floor = reference["floor"] if reference is not None else None
    unusual = floor is not None and ag["share"] < floor
    msg = (f"{agreeing} of {n} models say {ag['majority']} "
           f"({ag['distinct']} different class{'es' if ag['distinct'] != 1 else ''} in total).")
    if unusual:
        msg += (f" On 95% of NEU validation images at least {percent(floor)} of these models agree: disagreement "
                "this large suggests the image is unlike the NEU training data, so no single prediction should "
                "be trusted.")
    return Comparison(rows, ag["majority"], agreeing, n, ag["distinct"], floor, unusual, msg)


def neu_gradcam(predictor, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(the image the CNN sees, its Grad-CAM map for the predicted class in [0, 1]). CNN models only."""
    import torch

    from idefect.evaluation.gradcam import GradCAM

    if predictor.model is None or predictor._backend != "cnn":
        raise ValueError("Grad-CAM applies to CNN models (.pt) only")
    proc = predictor.preprocess(image)
    cams, _ = GradCAM(predictor.model)(torch.from_numpy(proc)[None, None].float())
    return proc, cams[0]
