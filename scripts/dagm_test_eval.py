#!/usr/bin/env python3
"""DAGM detection: thresholds from validation, then the one-time test evaluation (official Test side, 8,050 images).

Order (enforced): every main run and the classical baseline must be finished.
1. Thresholds, from validation only, written to thresholds.json before any
   test image is read: per model, validation counts of its five seeds summed,
   thresholds 0.05 to 0.95, the highest F1 of the defective class; among
   thresholds within 0.002 of it, the one closest to 0.5 (the KolektorSDD
   rule). Classical models: their own validation predictions.
2. Test: every CNN run (final weights = primary; lowest-validation-BER
   checkpoint = secondary) and every classical model; ROC-AUC, average
   precision, and at 0.5 and at the chosen threshold: balanced error rate,
   sensitivity, specificity, F1, errors, errors per DAGM class. Mean and
   standard deviation over seeds.
The first test evaluation is kept: a later run recomputes and must match.

Writes experiments/logs/dagm/test/{thresholds.json, test_results.json, test_probs.npz}.

Usage:
    python scripts/dagm_test_eval.py --dry-run   # the same code on the validation images; nothing written
    python scripts/dagm_test_eval.py             # the one-time test evaluation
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
from idefect.evaluation import segmentation as SE
from idefect.features.registry import extract_many
from idefect.training import dagm_protocol as P
from idefect.training.train_dagm import DagmTrainConfig, build_model, predict

ROOT = Path("experiments/logs/dagm")
OUT = ROOT / "test"
CLASSICAL = ("logreg", "svm", "random_forest")


def load_net(store, run, state, dev):
    ck = torch.load(store.pt(run), map_location=dev)
    cfg = DagmTrainConfig(**ck["config"])
    m = build_model(cfg, pretrained=False).to(dev).to(memory_format=torch.channels_last)
    m.load_state_dict(ck[state])
    m.eval()
    return m, cfg            # eager: reproducible across processes (compiled ResNet-18 is not; dagm_protocol.py)


def choose(p_by_seed, y_by_seed):
    rows = np.array([sum(D.counts(p, y, t)[:3] for p, y in zip(p_by_seed, y_by_seed)) for t in SE.GRID])
    rows = np.c_[rows, np.zeros((len(rows), 2), np.int64)]
    return SE.choose_threshold(rows, SE.GRID)       # F1 = 2TP / (2TP + FP + FN), the same formula as Dice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=16)
    a = ap.parse_args()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda")
    decision = P.Store(ROOT / "pilot").read_json("decision.json")
    main_store = P.Store(ROOT / "main")
    if decision is None:
        print("STOP: the pilot is not complete")
        return 2
    sizes = {m: d["size"] for m, d in decision.items() if d["size"] is not None}   # failed models have no runs
    runs = P.main_runs(sizes)
    if not all(main_store.done(r) for r in runs):
        print("STOP: the main runs are not complete")
        return 2
    if not (ROOT / "classical" / "results.json").exists():
        print("STOP: run scripts/dagm_classical.py first")
        return 2
    cfg_all = load_config("configs/neu_baseline.yaml")
    parts = split_samples(load_dagm(cfg_all.dagm.root, cfg_all.dagm.classes), "data/splits/dagm_split.json")
    target = "val" if a.dry_run else "test"
    print("DRY RUN on validation: test not loaded, nothing written" if a.dry_run else "TEST EVALUATION", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    models = sorted({r.model for r in runs})

    # ---- 1. thresholds from validation (always computed first; written before any test image is read)
    val_probs = {}
    for size in sorted(set(sizes.values())):
        val = load_set(parts["val"], size)
        for r in [r for r in runs if r.size == size]:
            for state in ("final_state", "best_state"):
                net, _ = load_net(main_store, r, state, dev)
                val_probs[(r.name, state)] = predict(net, val, dev)
                del net
                torch.cuda.empty_cache()
        yv = val.y
        del val
    th = {}
    for m in models:
        rs = [r for r in runs if r.model == m]
        for state in ("final_state", "best_state"):
            th[f"{m}:{state}"] = choose([val_probs[(r.name, state)] for r in rs], [yv] * len(rs))
    cls_val = {}
    for name in CLASSICAL:
        est = joblib.load(ROOT / "classical" / f"{name}.joblib")
        Xv = np.load(ROOT / "classical" / "features_val.npz")["X"]
        cls_val[name] = est.predict_proba(Xv)[:, 1]
        th[f"classical:{name}"] = choose([cls_val[name]], [yv])
    th_path = OUT / "thresholds.json"
    if not a.dry_run:
        if th_path.exists():
            old = json.loads(th_path.read_text())
            if {k: v["threshold"] for k, v in old.items()} != {k: v["threshold"] for k, v in th.items()}:
                print("STOP: recomputed thresholds differ from thresholds.json")
                return 2
        else:
            th_path.write_text(json.dumps(th, indent=1))
    for k, v in th.items():
        print(f"threshold {k:<40} {v['threshold']:.2f} (validation F1 {v['dice']:.4f}; at 0.5 {v['dice_at_default']:.4f})")

    # ---- 2. evaluation on the target split
    results, probs = {"models": {}, "classical": {}}, {}
    t0 = time.perf_counter()
    for size in sorted(set(sizes.values())):
        data = load_set(parts[target], size)
        y, cls = data.y, data.cls
        for m in [m for m in models if sizes[m] == size]:
            rows = []
            for r in [r for r in runs if r.model == m]:
                row = {"seed": r.seed}
                for state, tag in (("final_state", "primary"), ("best_state", "secondary")):
                    net, _ = load_net(main_store, r, state, dev)
                    p = predict(net, data, dev)
                    del net
                    torch.cuda.empty_cache()
                    t = th[f"{m}:{state}"]["threshold"]
                    row[tag] = D.report(p, y, cls, sorted({0.5, t}))
                    probs[f"{r.name}_{tag}"] = p
                rows.append(row)
                pr = row["primary"]
                print(f"{r.name:<40} primary: AP {pr['ap']:.4f} AUROC {pr['auroc']:.4f} BER@0.5 {pr['at']['0.5']['ber']:.4f} "
                      f"errors {pr['at']['0.5']['errors']} (missed {pr['at']['0.5']['fn']}, false {pr['at']['0.5']['fp']})",
                      flush=True)
            results["models"][m] = {"size": size, "thresholds": {s: th[f"{m}:{s}"]["threshold"] for s in ("final_state", "best_state")},
                                    "seeds": rows}
        del data
    data = load_set(parts[target], 512)
    y, cls = data.y, data.cls
    X = extract_many(np.ascontiguousarray(data.images.numpy()[:, 0]), "lbp+glcm", cfg_all, n_jobs=a.n_jobs)
    del data
    for name in CLASSICAL:
        est = joblib.load(ROOT / "classical" / f"{name}.joblib")
        p = est.predict_proba(X)[:, 1]
        t = th[f"classical:{name}"]["threshold"]
        results["classical"][name] = {"threshold": t, "report": D.report(p, y, cls, sorted({0.5, t}))}
        probs[f"classical_{name}"] = p
        r = results["classical"][name]["report"]
        print(f"classical {name:<29} AP {r['ap']:.4f} AUROC {r['auroc']:.4f} BER@0.5 {r['at']['0.5']['ber']:.4f} "
              f"errors {r['at']['0.5']['errors']} (missed {r['at']['0.5']['fn']}, false {r['at']['0.5']['fp']})", flush=True)

    # ---- summary
    print(f"\n{'DRY RUN, VALIDATION' if a.dry_run else 'TEST RESULT'} (mean +- sd over 5 seeds; {int(y.sum())} defective of {len(y)})")
    summary = {}
    for m, r in results["models"].items():
        for tag in ("primary", "secondary"):
            t = r["thresholds"]["final_state" if tag == "primary" else "best_state"]
            for key in sorted({"0.5", f"{t:g}"}):
                v = lambda f: np.array([f(s[tag]) for s in r["seeds"]])  # noqa: E731
                ap_, ber, err, sens, spec = (v(lambda s: s["ap"]), v(lambda s: s["at"][key]["ber"]),
                                             v(lambda s: s["at"][key]["errors"]), v(lambda s: s["at"][key]["sensitivity"]),
                                             v(lambda s: s["at"][key]["specificity"]))
                summary[f"{m} {tag} @{key}"] = {"ap": [ap_.mean(), ap_.std(ddof=1)], "ber": [ber.mean(), ber.std(ddof=1)],
                                               "errors": [err.mean(), err.std(ddof=1)], "sensitivity": sens.mean(),
                                               "specificity": spec.mean()}
                print(f"{m + ' ' + tag + ' @' + key:<44} AP {ap_.mean():.4f} +- {ap_.std(ddof=1):.4f}  BER {ber.mean():.4f} "
                      f"+- {ber.std(ddof=1):.4f}  errors {err.mean():.1f}  sensitivity {sens.mean():.4f}  "
                      f"specificity {spec.mean():.4f}")
    results["summary"] = {k: {kk: (list(map(float, vv)) if isinstance(vv, list) else float(vv)) for kk, vv in v.items()}
                          for k, v in summary.items()}
    print(f"({time.perf_counter() - t0:.0f} s)")
    if a.dry_run:
        print("dry run complete; nothing written")
        return 0
    results["evaluated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path = OUT / "test_results.json"
    if path.exists():
        old = json.loads(path.read_text())
        same = old["models"] == json.loads(json.dumps(results["models"]))
        print(f"test_results.json exists (first evaluated {old['evaluated']}); recomputed values "
              f"{'identical' if same else 'DIFFERENT'}; file kept as first written")
        return 0 if same else 2
    path.write_text(json.dumps(results, indent=1))
    np.savez_compressed(OUT / "test_probs.npz", y=y, cls=cls, **probs)
    print(f"saved {path} and {OUT / 'test_probs.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
