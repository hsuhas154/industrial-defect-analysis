#!/usr/bin/env python3
"""Does the Docker container give the same answers as this machine? (Phase 4-7)

Sends the same uploads to a running container (``docker compose up``) and to
the API run in this process on the CPU, with the same mounted models, and
compares every field of every answer:

* text, verdicts, counts, warnings and seen messages must be identical;
* the libraries that read the saved models or compute their inputs must be the
  versions recorded in the training metrics files (GET /health reports them);
* probabilities are compared numerically (the container may have other
  library versions than this machine), and the largest difference is reported;
* masks and maps (PNG) are decoded and compared pixel by pixel.

Uploads: held-out test images only (NEU, KolektorSDD, DAGM), plus one
non-square crop that is no dataset image, to exercise the warnings, the NEU
centre crop and the KolektorSDD width alignment. It also times each request to
the container.

    docker compose up -d
    python scripts/docker_check.py            # --url http://localhost:8000
"""

from __future__ import annotations

import argparse
import base64
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def local_client():
    from fastapi.testclient import TestClient

    spec = importlib.util.spec_from_file_location("idefect_api_local", ROOT / "app" / "api.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return TestClient(mod.create_app(device="cpu"))


def uploads():
    """(endpoint, label, file bytes, form fields) for every request, in a fixed order."""
    out = []
    index = json.loads((ROOT / "experiments" / "app" / "seen_index.json").read_text())
    tests = [v for v in index.values() if v["role"] == "test"]

    # NEU: the first test image of each class (the test predictions list the test split).
    seen_cls = set()
    with open(ROOT / "experiments" / "results" / "resnet18_imagenet_full_test_predictions.csv") as f:
        for row in csv.DictReader(f):
            if row["true"] in seen_cls:
                continue
            seen_cls.add(row["true"])
            data = (ROOT / row["path"]).read_bytes()
            out.append(("/neu/classify", Path(row["path"]).name, data,
                        {"model": "resnet18_imagenet_full.pt", "compare": "true", "gradcam": "true"}))

    # KolektorSDD: three defective and three normal test images.
    kol = sorted((v for v in tests if v["dataset"] == "KolektorSDD"), key=lambda v: v["id"])
    defective = [v for v in kol if cv2.imread(str(ROOT / v["label"]), cv2.IMREAD_GRAYSCALE).any()][:3]
    normal = [v for v in kol if not cv2.imread(str(ROOT / v["label"]), cv2.IMREAD_GRAYSCALE).any()][:3]
    for v in defective + normal:
        path = ROOT / "data" / "raw" / "KolektorSDD" / f"{v['id']}.jpg"
        out.append(("/kolektor/segment", v["id"], path.read_bytes(), {"probability_map": "true"}))

    # DAGM: one defective and one normal test image of every class.
    for c in range(1, 11):
        cls = sorted((v for v in tests if v["dataset"] == "DAGM 2007" and v["id"].startswith(f"Class{c}/")),
                     key=lambda v: v["id"])
        for v in [next(x for x in cls if x["label"]), next(x for x in cls if not x["label"])]:
            path = ROOT / "data" / "raw" / "DAGM" / v["id"]
            out.append(("/dagm/detect", v["id"], path.read_bytes(), {"gradcam": "true"}))

    # No dataset image: a 363 x 256 crop of a KolektorSDD test image, saved as PNG.
    img = cv2.imread(str(ROOT / "data" / "raw" / "KolektorSDD" / f"{defective[0]['id']}.jpg"), cv2.IMREAD_GRAYSCALE)
    crop = img[400:656, 60:423]
    ok, png = cv2.imencode(".png", crop)
    for endpoint, form in (("/neu/classify", {"model": "lbp+glcm+svm.joblib", "compare": "true"}),
                           ("/kolektor/segment", {"probability_map": "true"}),
                           ("/dagm/detect", {"gradcam": "true"})):
        out.append((endpoint, "crop 363x256", png.tobytes(), form))
    return out


# Libraries whose version must equal the training environment: they unpickle the classical models
# (scikit-learn), compute their features (scikit-image, OpenCV, NumPy), or decode the uploads.
# PyTorch weights are plain tensors and load in any version, so torch is reported, not required.
MUST_MATCH = ("python", "numpy", "sklearn", "skimage", "cv2")


def training_environment() -> dict:
    """Every library version recorded in the metrics files of the NEU models the API serves."""
    seen = {}
    for path in sorted((ROOT / "experiments" / "results").glob("*_metrics.json")):
        env = json.loads(path.read_text()).get("environment") or {}
        for key, value in env.items():
            seen.setdefault(key, set()).add(value)
    return seen


def check_environment(container: dict) -> list:
    problems = []
    recorded = training_environment()
    print(f"\n{'library':10s} {'training (metrics files)':32s} container")
    for key in MUST_MATCH + ("torch", "xgboost"):
        rec = ", ".join(sorted(recorded.get(key, {"not recorded"})))
        print(f"{key:10s} {rec:32s} {container.get(key)}")
        if key in MUST_MATCH and recorded.get(key) != {container.get(key)}:
            problems.append(f"environment: {key} {container.get(key)} in the container, {rec} in training")
    return problems


def decode_png(text: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(text), np.uint8), cv2.IMREAD_UNCHANGED)


def compare(a, b, path, report):
    """Walk two JSON answers; record exact mismatches, float and pixel differences."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            report["exact"].append(f"{path}: keys {sorted(set(a) ^ set(b))}")
        for k in set(a) & set(b):
            compare(a[k], b[k], f"{path}.{k}", report)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            report["exact"].append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]", report)
    elif isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            report["exact"].append(f"{path}: {a} vs {b}")
        else:
            report["float"] = max(report["float"], abs(float(a) - float(b)))
    elif isinstance(a, str) and isinstance(b, str) and path.endswith("_png"):
        pa, pb = decode_png(a), decode_png(b)
        if pa.shape != pb.shape:
            report["exact"].append(f"{path}: shape {pa.shape} vs {pb.shape}")
        else:
            d = np.abs(pa.astype(int) - pb.astype(int))
            report["png_max"] = max(report["png_max"], int(d.max()))
            if path.endswith("mask_png"):
                report["mask_pixels"] += int((d > 0).sum())
    elif a != b:
        report["exact"].append(f"{path}: {a!r} vs {b!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--out", default=str(ROOT / "experiments" / "app" / "docker_check.json"))
    args = ap.parse_args()

    import httpx

    remote = httpx.Client(base_url=args.url, timeout=120)
    local = local_client()
    health = remote.get("/health").json()
    print("container /health:", {k: v for k, v in health.items() if k != "environment"})
    env_problems = check_environment(health.get("environment") or {})

    reqs = uploads()
    # Warm-up: the first request to an endpoint loads its models (not timed).
    first = {}
    for r in reqs:
        first.setdefault(r[0], r)
    for endpoint, _label, data, form in first.values():
        remote.post(endpoint, files={"file": ("upload", data)}, data=form)

    rows, problems = [], list(env_problems)
    for endpoint, label, data, form in reqs:
        t0 = time.perf_counter()
        r = remote.post(endpoint, files={"file": ("upload", data)}, data=form)
        ms = (time.perf_counter() - t0) * 1000
        lo = local.post(endpoint, files={"file": ("upload", data)}, data=form)
        report = {"exact": [], "float": 0.0, "png_max": 0, "mask_pixels": 0}
        if r.status_code != 200 or lo.status_code != 200:
            report["exact"].append(f"status {r.status_code} vs {lo.status_code}")
        else:
            compare(r.json(), lo.json(), "", report)
        rows.append({"endpoint": endpoint, "upload": label, "ms": round(ms, 1), **report})
        problems += [f"{endpoint} {label}: {e}" for e in report["exact"]]
        print(f"{endpoint:18s} {label:28s} {ms:8.1f} ms  exact diffs {len(report['exact'])}  "
              f"max prob diff {report['float']:.2e}  max PNG diff {report['png_max']}  "
              f"mask pixels differing {report['mask_pixels']}")

    summary = {}
    for endpoint in sorted({r["endpoint"] for r in rows}):
        rs = [r for r in rows if r["endpoint"] == endpoint]
        summary[endpoint] = {
            "requests": len(rs),
            "requests_with_exact_differences": sum(bool(r["exact"]) for r in rs),
            "max_probability_difference": max(r["float"] for r in rs),
            "max_png_difference": max(r["png_max"] for r in rs),
            "mask_pixels_differing": sum(r["mask_pixels"] for r in rs),
            "median_ms": float(np.median([r["ms"] for r in rs])),
        }
    print(json.dumps(summary, indent=1))
    Path(args.out).write_text(json.dumps({"health": health, "summary": summary, "rows": rows}, indent=1))
    print("written:", args.out)
    if problems:
        print("\nDIFFERENCES:\n" + "\n".join(problems))
        return 1
    print("\nThe container runs the training versions, and every verdict, count, warning and message is identical.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
