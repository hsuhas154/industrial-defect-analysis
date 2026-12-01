#!/usr/bin/env python3
"""Classical baseline for DAGM detection: LBP + GLCM texture features with three classifiers (validation only).

The NEU winner (multi-scale rotation-invariant LBP histograms + GLCM statistics,
102 numbers per image, configs/neu_baseline.yaml) computed on the full 512 x 512
image, with logistic regression, an SVM and a random forest. Hyperparameters
are chosen by 5-fold cross-validation on the training split (folds stratified
by DAGM class and defect flag; scoring: balanced accuracy), the chosen model is
refitted on the whole training split and scored on validation. The test split
is not touched here (scripts/dagm_test_eval.py scores it once, with the CNNs).

Question: global texture histograms won on NEU, where a defect fills most of
the image; on DAGM a defect is a small local change in a large texture, which a
histogram of the whole image may average away.

Writes experiments/logs/dagm/classical/ (models, validation results, cached features).

Usage:
    python scripts/dagm_classical.py --n-jobs 16     # a few minutes on 32 threads
"""

import _bootstrap  # noqa: F401

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from idefect.classical_ml.models import build_model, with_probabilities
from idefect.config import load_config
from idefect.data.dagm import load_dagm
from idefect.data.dagm_cls import load_set, split_samples
from idefect.evaluation import detection as D
from idefect.features.registry import extract_many

OUT = Path("experiments/logs/dagm/classical")
FEATURES = "lbp+glcm"
MODELS = ("logreg", "svm", "random_forest")


def features(cfg, samples, part, n_jobs):
    path = OUT / f"features_{part}.npz"
    ids = [s.id for s in samples]
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if list(z["ids"]) == ids:
            return z["X"]
    t0 = time.perf_counter()
    data = load_set(samples, 512)
    imgs = np.ascontiguousarray(data.images.numpy()[:, 0])    # uint8 (2.1 GB at 512 px; float32 would be 8.4 GB)
    del data
    X = extract_many(imgs, FEATURES, cfg, n_jobs=n_jobs)
    np.savez_compressed(path, X=X, ids=np.array(ids))
    print(f"{part}: {X.shape[1]} features for {len(ids)} images in {time.perf_counter() - t0:.0f} s", flush=True)
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=16)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/neu_baseline.yaml")
    parts = split_samples(load_dagm(cfg.dagm.root, cfg.dagm.classes), "data/splits/dagm_split.json")
    tr, va = parts["train"], parts["val"]                     # the test split is not used here
    Xtr, Xva = features(cfg, tr, "train", a.n_jobs), features(cfg, va, "val", a.n_jobs)
    ytr, yva = np.array([int(s.defective) for s in tr]), np.array([int(s.defective) for s in va])
    ctr, cva = np.array([s.cls for s in tr]), np.array([s.cls for s in va])
    strata = ctr * 2 + ytr
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    results = {}
    for name in MODELS:
        t0 = time.perf_counter()
        est, grid, parallel_ok = build_model(name, Xtr.shape[1], seed=0)
        search = GridSearchCV(est, grid, scoring="balanced_accuracy", cv=list(cv.split(Xtr, strata)),
                              n_jobs=a.n_jobs if parallel_ok else 1, refit=False)
        search.fit(Xtr, ytr)
        best = with_probabilities(est.set_params(**search.best_params_))
        best.fit(Xtr, ytr)
        p = best.predict_proba(Xva)[:, 1]
        rep = D.report(p, yva, cva)
        joblib.dump(best, OUT / f"{name}.joblib")
        results[name] = {"cv_balanced_accuracy": float(search.best_score_), "params": {k: (v if isinstance(v, (int, float, str)) else str(v))
                         for k, v in search.best_params_.items()}, "val": rep, "fit_s": time.perf_counter() - t0}
        r = rep["at"]["0.5"]
        print(f"{name:<14} CV balanced accuracy {search.best_score_:.4f} | val AP {rep['ap']:.4f} AUROC {rep['auroc']:.4f} "
              f"BER {r['ber']:.4f} errors {r['errors']} (missed {r['fn']} of {int(yva.sum())}, false {r['fp']}) "
              f"| {time.perf_counter() - t0:.0f} s", flush=True)
    (OUT / "results.json").write_text(json.dumps({"features": FEATURES, "models": results}, indent=1))
    print(f"saved {OUT / 'results.json'} and the fitted models")


if __name__ == "__main__":
    main()
