#!/usr/bin/env python3
"""Streamlit inference UI for the Industrial Surface Defect Analysis project.

Three tabs, one per question the project answers:

* NEU, which defect? Upload a steel-surface image, pick a trained model (a CNN
  or a classical model on HOG / LBP / GLCM features) and see the predicted
  class with per-class confidences, warnings for unusual inputs, Grad-CAM, a
  comparison of every model (with a warning when they disagree unusually) and
  a check whether the upload is a copy of a NEU image.
* KolektorSDD, where is the defect? A U-Net marks the defect pixels.
* DAGM 2007, is there a defect? A ResNet-18 at 512 px gives the probability
  that the texture has a defect, and where it looked.

The KolektorSDD and DAGM tabs also say when the upload is an image the model
trained on (an exact pixel match against the local datasets).

Run with:
    streamlit run app/streamlit_app.py
"""

from pathlib import Path
import json
import os
import sys

# Make src/ importable when launched via `streamlit run` from the repo root.
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
# Work from the repo root, so dataset paths are spelled exactly as the scripts
# spell them (relative); the cached near-duplicate result is keyed on them.
if Path.cwd() != _ROOT:
    os.chdir(_ROOT)

import altair as alt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from idefect.inference.input_check import agreement, centre_square, check_input, is_colour, percent  # noqa: E402
from idefect.inference.predict import Predictor  # noqa: E402

# Trained NEU artifacts are read from here; IDEFECT_RESULTS_DIR overrides it.
RESULTS_DIR = Path(os.environ.get("IDEFECT_RESULTS_DIR", _ROOT / "experiments" / "results"))
# The KolektorSDD and DAGM app models (scripts/app_models.py); IDEFECT_APP_DIR overrides it.
APP_DIR = Path(os.environ.get("IDEFECT_APP_DIR", _ROOT / "experiments" / "app"))
UPLOAD_TYPES = ["bmp", "png", "jpg", "jpeg", "tif", "tiff"]

st.set_page_config(page_title="Industrial Surface Defect Analysis", layout="wide")


# ------------------------------------------------------------------ shared
def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource(show_spinner=False)
def load_predictor(artifact_path: str) -> Predictor:
    return Predictor(artifact_path)


@st.cache_resource(show_spinner="Loading the U-Net...")
def load_segmenter(path: str):
    from idefect.inference.segment import KolektorSegmenter

    return KolektorSegmenter(path, device())


@st.cache_resource(show_spinner="Loading the DAGM detector...")
def load_detector(path: str):
    from idefect.inference.detect import DagmDetector

    return DagmDetector(path, device())


@st.cache_resource(show_spinner="Loading the index of dataset images (once per session)...")
def seen_index(path: str):
    from idefect.inference.seen import load_index

    return load_index(path)


def read_upload(uploaded):
    """Grayscale pixels decoded as the training code decodes files (None if unreadable)."""
    from idefect.inference.seen import decode_gray

    return decode_gray(uploaded.getvalue())


def show_seen(gray: np.ndarray, model_name: str):
    """Tell the user whether the model has seen this exact image; returns the index entry or None."""
    from idefect.inference.seen import lookup

    idx = seen_index(str(APP_DIR / "seen_index.json"))
    if idx is None:
        st.caption("Seen check skipped: the index of dataset images has not been built "
                   "(python scripts/app_models.py).")
        return None
    hit = lookup(idx, gray)
    if hit is None:
        st.info("Not a dataset image (no exact pixel match): the model has not seen it.")
    elif hit["role"] == "training":
        st.warning(f"This is {hit['dataset']} image **{hit['id']}**, one of the {model_name}'s **training** "
                   "images: the result shows what it learned, not how well it generalizes.")
    elif hit["role"] == "validation":
        st.info(f"This is {hit['dataset']} image **{hit['id']}**, a **validation** image: it was not trained on, "
                "but it helped choose the model's threshold, so the result is slightly optimistic.")
    else:
        st.success(f"This is {hit['dataset']} image **{hit['id']}**, a held-out **test** image: a fair test.")
    return hit


def read_label(hit):
    """The ground-truth mask of a matched dataset image, if it is on disk (bool array) or None."""
    import cv2

    if not hit or not hit.get("label") or not Path(hit["label"]).exists():
        return None
    m = cv2.imread(hit["label"], cv2.IMREAD_GRAYSCALE)
    return None if m is None else m > 0


def overlay(gray: np.ndarray, layers) -> np.ndarray:
    """RGB image with coloured, semi-transparent layers: [(bool mask, (r, g, b), alpha), ...]."""
    out = np.repeat(gray[..., None].astype(np.float32) / 255.0, 3, axis=2)
    for mask, colour, alpha in layers:
        if mask is not None and mask.any():
            out[mask] = (1 - alpha) * out[mask] + alpha * np.asarray(colour, np.float32)
    return np.clip(out, 0, 1)


def outline(mask: np.ndarray, width: int = 2) -> np.ndarray:
    """The border of a mask, so a ground truth stays visible over a prediction."""
    import cv2

    m = mask.astype(np.uint8)
    k = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    return (cv2.dilate(m, k) > 0) & ~(cv2.erode(m, k) > 0)


def heat(gray: np.ndarray, values: np.ndarray, weight: float = 0.45) -> np.ndarray:
    from matplotlib import colormaps

    base = np.repeat(gray[..., None].astype(np.float32) / 255.0, 3, axis=2)
    return np.clip((1 - weight) * base + weight * colormaps["jet"](values)[..., :3], 0, 1)


# ------------------------------------------------------------------ NEU tab
def find_artifacts():
    if not RESULTS_DIR.exists():
        return []
    return sorted(RESULTS_DIR.glob("*.joblib")) + sorted(RESULTS_DIR.glob("*.pt"))


def load_test_metrics(artifact: Path):
    """Test-split metrics saved next to the artifact by the training script."""
    path = artifact.with_name(f"{artifact.stem}_metrics.json")
    if not path.exists():
        return None
    with open(path) as fh:
        return json.load(fh)


@st.cache_resource(show_spinner="Loading the dataset index (once per session)...")
def dataset_index(config_path: str = "configs/neu_baseline.yaml"):
    """Dataset paths and the split each image belongs to (None if no data).

    Uses the cached near-duplicate result only: if it is missing, the cached
    call raises ``DuplicateCacheMissing`` (exceptions are not cached, so the
    next attempt checks again) instead of running a detection for minutes.
    """
    from idefect.config import load_config
    from idefect.data.datasets import build_split

    cfg = load_config(config_path)
    if not Path(cfg.data.root).exists():
        return None
    _, _, split, _ = build_split(cfg, cache_only=True)
    where = {p: name for name in ("train", "val", "test") for p, _ in getattr(split, name)}
    return cfg, where


def show_copy_check(image: np.ndarray) -> None:
    from idefect.data.duplicates import DuplicateCacheMissing, match_against

    st.subheader("Is this a copy of a NEU image?")
    try:
        idx = dataset_index()
    except DuplicateCacheMissing:
        st.info("The near-duplicate index has not been built yet. Run "
                "`python scripts/dataset_report.py` once, then try again.")
        return
    except RuntimeError as err:  # for example the dataset no longer matches its manifest
        st.error(str(err))
        return
    if idx is None:
        st.info("NEU dataset not found locally (data/raw/NEU-CLS), so the copy check is skipped.")
        return
    cfg, where = idx
    with st.spinner("Searching the dataset: whole copies at any size and crops at their "
                    "original scale, under all flips, rotations and shifts..."):
        top = match_against(image, list(where), cfg.data.duplicates, top_n=1)
    if not top:
        st.info("The image has too little texture to compare.")
        return
    m = top[0]
    name = Path(m.b).name
    split = where.get(m.b, "?")
    if m.kind == "same":
        detail = f"{m.evidence} evidence, {m.transform}"
        if m.evidence == "pixel-identical":
            detail += f", {m.overlap_px:,} identical pixels"
        st.error(f"This image is a copy of **{name}** (or of part of it) from the **{split}** "
                 f"split ({detail}). If it is in train or val, the model has effectively seen "
                 "it, so this is not an independent test.")
    elif m.kind == "review":
        st.warning(f"Possible copy of **{name}** ({split} split): the evidence is borderline.")
    elif m.kind == "unverified":
        st.info(f"No copy could be verified. The closest NEU image is {name} ({split} split), but "
                "the upload has too little fine texture to confirm or rule out a copy.")
    else:
        st.success(f"No copy found. Closest NEU image is {name}, judged distinct.")


def gradcam_overlay(predictor: Predictor, image: np.ndarray) -> np.ndarray:
    """RGB overlay of the Grad-CAM heat map (predicted class) on the image the CNN sees."""
    import torch
    from matplotlib import colormaps

    from idefect.evaluation.gradcam import GradCAM

    proc = predictor.preprocess(image)
    cams, _ = GradCAM(predictor.model)(torch.from_numpy(proc)[None, None].float())
    heat_ = colormaps["jet"](cams[0])[..., :3]
    base = np.repeat(np.clip(proc, 0, 1)[..., None], 3, axis=2)
    return np.clip(0.55 * base + 0.45 * heat_, 0, 1)


def probability_chart(probabilities: dict) -> alt.Chart:
    """Horizontal bars in the fixed class order, one band per class."""
    df = pd.DataFrame({"class": list(probabilities), "probability": list(probabilities.values())})
    return alt.Chart(df).mark_bar().encode(
        x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), title="probability"),
        y=alt.Y("class:N", sort=list(probabilities), title=None),
        tooltip=["class", alt.Tooltip("probability:Q", format=".4f")],
    )


def agreement_reference(names):
    """The NEU validation agreement reference, if it was computed for exactly these models."""
    path = APP_DIR / "neu_agreement.json"
    if not path.exists():
        return None
    ref = json.loads(path.read_text())
    return ref if sorted(ref["models"]) == sorted(names) else None


def neu_tab() -> None:
    st.caption("Classical computer vision (HOG / LBP / GLCM features with classical classifiers) "
               "versus CNNs on the NEU Surface Defect Database (six defect classes).")
    artifacts = find_artifacts()
    if not artifacts:
        st.warning(
            "No trained models found in `experiments/results/`.\n\n"
            "Train at least one model first, for example:\n"
            "```\n"
            "python scripts/train_classical.py\n"
            "python scripts/train_cnn.py\n"
            "```"
        )
        return

    labels = {a.name: a for a in artifacts}
    c_model, c_opts = st.columns([1, 1.4])
    with c_model:
        choice = st.selectbox("Trained model", list(labels.keys()), key="neu_model")
        predictor = load_predictor(str(labels[choice]))
        metrics = load_test_metrics(labels[choice])
        info = f"**Kind:** {predictor.kind} | **Input:** {predictor.image_size} x {predictor.image_size} px"
        if metrics:
            info += f" | **Test** accuracy {metrics['accuracy']:.4f}, macro F1 {metrics['macro_f1']:.4f}"
            if metrics.get("roc_auc_ovr_macro") is not None:
                info += f", ROC-AUC {metrics['roc_auc_ovr_macro']:.4f}"
        st.write(info)
        st.caption("**Classes:** " + ", ".join(predictor.class_names))
    with c_opts:
        crop = st.checkbox("Centre-crop non-square images to a square (recommended)", value=True, key="neu_crop",
                           help="NEU images are square. Resizing a non-square image to a square stretches its "
                                "texture more in one direction than the other; cropping keeps its proportions.")
        compare_all = st.checkbox("Compare all trained models", value=False, key="neu_compare")
        show_cam = st.checkbox("Show where a CNN looked (Grad-CAM)", value=False, key="neu_gradcam",
                               help="Heat map of the image regions that raised the predicted class "
                                    "score. CNN models (.pt) only.")
        check_copy = st.checkbox(
            "Check whether the upload is a copy of a NEU image", value=False, key="neu_copy",
            help="Searches the local NEU dataset for whole-image copies (any size, flip, "
                 "rotation or brightness change) and for crops at their original scale. "
                 "Needs data/raw/NEU-CLS and the index built by scripts/dataset_report.py; "
                 "takes a few seconds.")

    uploaded = st.file_uploader("Upload a steel-surface image", type=UPLOAD_TYPES, key="neu_upload")
    if uploaded is None:
        st.info("Upload an image to run inference.")
        return

    original = np.array(Image.open(uploaded).convert("RGB"))
    pil = Image.open(uploaded).convert("L")
    full = np.array(pil)
    h, w = full.shape
    square = h == w
    image = centre_square(full) if (crop and not square) else full
    result = predictor.predict(image)
    warnings = check_input(original, predictor.reference, result.confidence, predictor.kind,
                           n_neighbors=predictor.n_neighbors)
    if not square:
        warnings.insert(0, f"The image is not square ({w} x {h}); the models see its centred "
                           f"{min(h, w)} x {min(h, w)} square." if crop else
                        f"The image is not square ({w} x {h}) and is resized to a square, which stretches its "
                        "texture more in one direction than the other; centre-cropping keeps its proportions.")

    col1, col2, col3 = st.columns([1, 1, 1.3])
    with col1:
        st.subheader("Input")
        size = f"{w}x{h}"
        if is_colour(original):
            st.image(original, caption=f"Uploaded ({size}, colour; the models see it in grayscale)",
                     width="stretch")
        else:
            st.image(pil, caption=f"Uploaded ({size}, grayscale)", width="stretch")
    with col2:
        st.subheader("What the model sees")
        st.image(predictor.preprocess(image), clamp=True, width="stretch",
                 caption="After " + ("centre crop, " if crop and not square else "") + "resize and preprocessing")
    with col3:
        st.subheader("Prediction")
        st.metric("Predicted class", result.label)
        if result.confidence is not None:
            st.metric("Confidence", percent(result.confidence))
        if result.probabilities:
            st.altair_chart(probability_chart(result.probabilities))

    for wmsg in warnings:
        st.warning(wmsg)
    st.caption("All models are closed-set: they always pick one of the six NEU classes, "
               "even for images that show none of them.")

    if show_cam:
        st.subheader("Where the model looked (Grad-CAM)")
        if predictor.model is not None and labels[choice].suffix == ".pt":
            c1, _ = st.columns([1, 1.3])
            with c1:
                st.image(gradcam_overlay(predictor, image), clamp=True, width="stretch",
                         caption=f"Red: regions that raised the score of '{result.label}'. "
                                 "Grad-CAM shows where evidence was found, not why.")
        else:
            st.info("Grad-CAM applies to CNNs. Choose a .pt model above.")

    if check_copy:
        show_copy_check(image)

    if compare_all and len(artifacts) > 1:
        st.subheader("All models on this image")
        rows = []
        for art in artifacts:
            r = load_predictor(str(art)).predict(image)
            m = load_test_metrics(art) or {}
            rows.append({
                "model": r.model_kind,
                "prediction": r.label,
                "confidence": r.confidence,
                "test macro F1": m.get("macro_f1"),
            })
        ag = agreement([r["prediction"] for r in rows])
        n = len(rows)
        line = (f"{round(ag['share'] * n)} of {n} models say **{ag['majority']}** "
                f"({ag['distinct']} different class{'es' if ag['distinct'] > 1 else ''} in total).")
        ref = agreement_reference([a.name for a in artifacts])
        if ref is not None and ag["share"] < ref["floor"]:
            st.warning(line + f" On 95% of NEU validation images at least {percent(ref['floor'])} of these models "
                       "agree: disagreement this large suggests the image is unlike the NEU training data, "
                       "so no single prediction should be trusted.")
        else:
            st.write(line)
        st.dataframe(
            pd.DataFrame(rows), hide_index=True,
            column_config={
                "confidence": st.column_config.NumberColumn(format="%.4f"),
                "test macro F1": st.column_config.NumberColumn(format="%.4f"),
            },
        )


# ------------------------------------------------------------ KolektorSDD tab
def kolektor_tab() -> None:
    path = APP_DIR / "kolektor_unet.pt"
    st.caption("KolektorSDD: images of electrical commutators, a few with a crack. A U-Net (Phase 4-2) "
               "gives every pixel a probability of being defect; pixels above its threshold are marked.")
    if not path.exists():
        st.info("The U-Net for the app has not been exported yet: run `python scripts/app_models.py`.")
        return
    seg = load_segmenter(str(path))
    m = seg.meta
    t = m.get("test") or {}
    st.write(f"**Model:** {m['source']['run']} ({m['source']['weights']} weights, trained on "
             f"{m['source']['trained_on']}); threshold **{seg.threshold:g}**. "
             + (f"Phase 4-2 test: Dice {t['dice']:.3f} on {t['images']} images, "
                f"{t['fp_images']} of {t['normal_images']} normal images with a false detection." if t else ""))
    uploaded = st.file_uploader("Upload a KolektorSDD image", type=UPLOAD_TYPES, key="kos_upload")
    if uploaded is None:
        st.info("Upload an image (500 px wide, about 1,250 px high) to mark its defect pixels.")
        return
    gray = read_upload(uploaded)
    if gray is None:
        st.error("The file could not be read as an image.")
        return
    hit = show_seen(gray, "U-Net")
    with st.spinner("Segmenting..."):
        res = seg.segment(gray)
    truth = read_label(hit)
    if truth is not None and truth.shape != gray.shape:
        truth = None
    c1, c2, c3, c4 = st.columns([1, 1, 1, 1.2])
    with c1:
        st.image(gray, caption=f"Uploaded ({gray.shape[1]} x {gray.shape[0]})", width="stretch")
    with c2:
        st.image(heat(gray, res.probability), caption="Probability of defect (blue 0, red 1)", width="stretch")
    with c3:
        layers = [(res.mask, (1.0, 0.1, 0.1), 0.6)]
        if truth is not None:
            layers.append((outline(truth), (0.1, 1.0, 0.1), 1.0))
        st.image(overlay(gray, layers), width="stretch",
                 caption=f"Red: pixels above {res.threshold:g}" + ("; green: annotated defect" if truth is not None else ""))
    with c4:
        st.metric("Defect found", "yes" if res.defective else "no")
        st.metric("Defect pixels", f"{res.defect_pixels:,}")
        st.metric("Highest pixel probability", percent(float(res.probability.max())))
        if truth is not None:
            tp = int((res.mask & truth).sum())
            denom = int(res.mask.sum() + truth.sum())
            if truth.any():
                st.metric("Dice with the annotation", f"{2 * tp / denom:.3f}" if denom else "n/a")
            else:
                st.caption("The annotation marks no defect in this image.")
    for wmsg in res.warnings:
        st.warning(wmsg)
    st.caption("The U-Net finds where a defect is, not what kind. A defect counts as found when at least one "
               "pixel is above the threshold (the Phase 4-2 image decision).")


# ------------------------------------------------------------------ DAGM tab
def dagm_tab() -> None:
    path = APP_DIR / "dagm_detector.pt"
    st.caption("DAGM 2007: ten synthetic textures, some with a small defect. One ResNet-18 for all ten, "
               "at 512 px (the input size the Phase 4-4 cross-validation favoured).")
    if not path.exists():
        st.info("The DAGM detector for the app has not been exported yet: run `python scripts/app_models.py`.")
        return
    det = load_detector(str(path))
    m = det.meta
    v = m["validation"]["at"][f"{det.threshold:g}"]
    line = (f"**Model:** {m['source']['run']} ({m['source']['weights']} weights, trained on "
            f"{m['source']['trained_on']}); threshold **{det.threshold:g}**, chosen on validation "
            f"({v['errors']} wrong of {m['validation']['n']}).")
    test_path = APP_DIR / "dagm_detector_test.json"
    if test_path.exists():
        tr = json.loads(test_path.read_text())
        a = tr["at"][f"{det.threshold:g}"]
        line += f" Test (checked once): {a['errors']} wrong of {tr['n']:,} (missed {a['fn']}, false alarms {a['fp']})."
    st.write(line)
    show_cam = st.checkbox("Show where the network looked (Grad-CAM)", value=True, key="dagm_gradcam")
    uploaded = st.file_uploader("Upload a DAGM texture image", type=UPLOAD_TYPES, key="dagm_upload")
    if uploaded is None:
        st.info("Upload a texture image (DAGM images are 512 x 512 grayscale).")
        return
    gray = read_upload(uploaded)
    if gray is None:
        st.error("The file could not be read as an image.")
        return
    hit = show_seen(gray, "detector")
    res = det.detect(gray)
    truth = read_label(hit)
    if truth is not None and truth.shape != gray.shape:
        truth = None
    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        layers = [(outline(truth), (0.1, 1.0, 0.1), 1.0)] if truth is not None else []
        st.image(overlay(gray, layers), width="stretch",
                 caption=f"Uploaded ({gray.shape[1]} x {gray.shape[0]})"
                         + ("; green: annotated defect region (a coarse ellipse)" if truth is not None else ""))
    with c2:
        if show_cam:
            cam = det.gradcam(gray)
            st.image(heat(det.prepare(gray), cam), width="stretch",
                     caption="Grad-CAM: regions that raised the 'defective' score. It shows where evidence "
                             "was found, not a defect outline.")
    with c3:
        st.metric("Verdict", "defective" if res.defective else "normal")
        st.metric("Probability of a defect", percent(res.probability))
        ev = m.get("threshold_evidence")
        st.caption(f"Defective when the probability is above {res.threshold:g}, a threshold chosen on validation "
                   "images." + (f" Across {ev['images']:,} out-of-fold Train-side images, 512 px models gave no normal "
                                f"image more than {ev['highest_normal_probability']:.3f}, so on DAGM textures a low "
                                "threshold costs almost no false alarms." if ev else ""))
    for wmsg in res.warnings:
        st.warning(wmsg)
    st.caption("The detector is closed-set: it always answers normal or defective, even for an image that is "
               "not a DAGM texture.")


def main() -> None:
    st.title("Automated Industrial Surface Defect Analysis")
    tab_neu, tab_kos, tab_dagm = st.tabs(["NEU: which defect?", "KolektorSDD: where is the defect?",
                                          "DAGM 2007: is there a defect?"])
    with tab_neu:
        neu_tab()
    with tab_kos:
        kolektor_tab()
    with tab_dagm:
        dagm_tab()


if __name__ == "__main__":
    main()
