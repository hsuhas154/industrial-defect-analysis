#!/usr/bin/env python3
"""Linear probes on frozen ResNet-18 features (Phase 4-4, starting-weights study; validation only).

For random, ImageNet and NEU starting weights: pooled 512-number features of
every training and validation image at 256 px, a logistic regression tuned by
cross-validation on the training split, scored on validation. Test images are
not touched (scripts/generalization_test_eval.py scores them once).

Writes experiments/logs/generalization/probes/ (features, fitted probes, results.json).

Usage:
    python scripts/generalization_probes.py      # a few minutes
"""

import _bootstrap  # noqa: F401

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch

from idefect.config import load_config
from idefect.data.dagm import load_dagm
from idefect.data.dagm_cls import load_set, split_samples
from idefect.evaluation import detection as D
from idefect.training import generalization_protocol as G
from idefect.training.linear_probe import backbone, features, fit_probe

OUT = Path("experiments/logs/generalization/probes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=8)
    a = ap.parse_args()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if G.sha256(G.NEU_CHECKPOINT) != G.NEU_SHA256:
        print(f"STOP: {G.NEU_CHECKPOINT} is not the NEU checkpoint the protocol names (SHA-256 differs)")
        return 2
    dev = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/neu_baseline.yaml")
    parts = split_samples(load_dagm(cfg.dagm.root, cfg.dagm.classes), "data/splits/dagm_split.json")
    del parts["test"]
    sets = {k: load_set(v, G.SIZE) for k, v in parts.items()}
    results = {}
    for init in G.INITS:
        t0 = time.perf_counter()
        net = backbone(init, dev)
        X = {}
        for k, d in sets.items():
            path = OUT / f"features_{init}_{k}.npz"
            X[k] = features(net, d, dev)
            if path.exists():
                old = np.load(path)["X"]
                if not np.array_equal(old, X[k]):
                    print(f"STOP: recomputed {init} {k} features differ from {path}")
                    return 3
            else:
                np.savez_compressed(path, X=X[k], ids=np.array(d.ids))
        del net
        torch.cuda.empty_cache()
        tr, va = sets["train"], sets["val"]
        search = fit_probe(X["train"], tr.y, tr.cls, a.n_jobs)
        joblib.dump(search.best_estimator_, OUT / f"probe_{init}.joblib")
        p = search.best_estimator_.predict_proba(X["val"])[:, 1]
        rep = D.report(p, va.y, va.cls, (0.5,))
        results[init] = {"C": search.best_params_["clf__C"], "cv_balanced_accuracy": float(search.best_score_),
                         "val": rep, "seconds": time.perf_counter() - t0}
        r = rep["at"]["0.5"]
        print(f"probe {init:<9} C {search.best_params_['clf__C']:<7g} CV balanced accuracy {search.best_score_:.4f} | "
              f"val AP {rep['ap']:.4f} AUROC {rep['auroc']:.4f} BER@0.5 {r['ber']:.4f} errors {r['errors']} "
              f"(missed {r['fn']}, false {r['fp']}) ({time.perf_counter() - t0:.0f} s)", flush=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    print(f"saved {OUT / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
