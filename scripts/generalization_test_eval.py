#!/usr/bin/env python3
"""Generalization study (Phase 4-4): thresholds from validation, then the one-time test evaluation.

Order (enforced): the starting-weights runs, the probes and the cross-validation runs must be finished.
1. Thresholds, from validation only, written before any test image is read:
   random weights (if a pilot chose a budget; see the protocol's amendment)
   and NEU weights (final weights = primary, best-validation checkpoint
   = secondary), five seeds pooled, the Phase 4-3 rule; each probe from its own
   validation predictions. ImageNet weights keep their Phase 4-3 thresholds.
2. Test (official Test side, 8,050 images):
   * starting weights: random and NEU runs; the Phase 4-3 ImageNet runs are
     scored again and must reproduce the saved Phase 4-3 test probabilities bit
     for bit; Welch's t-test of random and of NEU against ImageNet (final
     weights: balanced error at 0.5 and at the chosen threshold, average
     precision); nothing is chosen from it;
   * probes on frozen features;
   * the cross-validation fold models at 256 and 512 px (final weights, 0.5): a
     check made after the 512 px hypothesis came from Phase 4-3 test errors, not
     an unbiased estimate.
The first test evaluation is kept: a later run recomputes and must match.

Writes experiments/logs/generalization/test/{thresholds.json, test_results.json, test_probs.npz}.

Usage:
    python scripts/generalization_test_eval.py --dry-run   # the same code on the validation images; nothing written
    python scripts/generalization_test_eval.py --dry-run --dry-out DIR   # also write the outputs to DIR (validation)
    python scripts/generalization_test_eval.py             # the one-time test evaluation

The dry run also checks that every final weights file reproduces its run's last
logged validation numbers (the validation counterpart of the bit-for-bit test
check), and both modes check that every Phase 4-3 test probability the
evaluation compares against exists before any image is read.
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
from idefect.training import dagm_protocol as DP
from idefect.training import generalization_protocol as G
from idefect.training.linear_probe import backbone, features
from idefect.training.train_dagm import DagmTrainConfig, build_model, predict

ROOT = Path("experiments/logs/generalization")
DAGM = Path("experiments/logs/dagm")
OUT = ROOT / "test"
HYP = G.HYPOTHESIS_CLASSES


def load_net(store, run, state, dev):
    ck = torch.load(store.pt(run), map_location=dev)
    m = build_model(DagmTrainConfig(**ck["config"]), pretrained=False).to(dev).to(memory_format=torch.channels_last)
    m.load_state_dict(ck[state])
    return m.eval()


def choose(ps, y):
    rows = np.array([sum(D.counts(p, y, t)[:3] for p in ps) for t in SE.GRID])
    rows = np.c_[rows, np.zeros((len(rows), 2), np.int64)]
    return SE.choose_threshold(rows, SE.GRID)       # F1 = 2TP / (2TP + FP + FN)


def stats(vals):
    v = np.asarray(vals, float)
    return [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dry-out", type=Path, default=None,
                    help="with --dry-run: write thresholds, results and probabilities here (validation images)")
    a = ap.parse_args()
    if a.dry_out is not None and not a.dry_run:
        ap.error("--dry-out needs --dry-run")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda")
    dec1 = DP.Store(ROOT / "scratch_pilot").read_json("decision.json")
    dec2 = DP.Store(ROOT / "scratch_pilot2").read_json("decision.json")
    try:
        arm = G.random_arm(dec1, dec2)
    except ValueError as e:
        print(f"STOP: {e}")
        return 2
    init_store, cv_store = DP.Store(ROOT / "init"), DP.Store(ROOT / "cv")
    init_runs, cv_runs = G.init_plan(dec1, dec2), G.cv_runs()
    for what, store, runs in (("starting-weights", init_store, init_runs), ("cross-validation", cv_store, cv_runs)):
        if not all(store.done(r) for r in runs):
            print(f"STOP: the {what} runs are not complete")
            return 2
    if not (ROOT / "probes" / "results.json").exists():
        print("STOP: run scripts/generalization_probes.py first")
        return 2
    if G.sha256(G.NEU_CHECKPOINT) != G.NEU_SHA256:
        print(f"STOP: {G.NEU_CHECKPOINT} is not the NEU checkpoint the protocol names")
        return 2
    imnet_store = DP.Store(DAGM / "main")
    imnet_runs = [DP.Run("main", "resnet18_imagenet", "full", G.SIZE, s) for s in G.MAIN_SEEDS]
    imnet_th = json.loads((DAGM / "test" / "thresholds.json").read_text())
    imnet_probs = np.load(DAGM / "test" / "test_probs.npz")
    missing = [f"{r.name}_{tag}" for r in imnet_runs for tag in ("primary", "secondary")
               if f"{r.name}_{tag}" not in imnet_probs.files]
    if missing or not all(f"resnet18_imagenet_full:{s}" in imnet_th for s in ("final_state", "best_state")):
        print(f"STOP: Phase 4-3 test probabilities or thresholds missing: {missing}")
        return 2
    cfg = load_config("configs/neu_baseline.yaml")
    parts = split_samples(load_dagm(cfg.dagm.root, cfg.dagm.classes), "data/splits/dagm_split.json")
    target = "val" if a.dry_run else "test"
    out = a.dry_out if a.dry_run else OUT
    print(("DRY RUN on validation: test not loaded, " + (f"outputs to {out}" if out else "nothing written"))
          if a.dry_run else "TEST EVALUATION", flush=True)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    inits = sorted({r.init for r in init_runs})

    # ---- 1. thresholds from validation
    val = load_set(parts["val"], G.SIZE)
    yv = val.y
    th, val_probe = {}, {}
    for init in inits:
        rs = [r for r in init_runs if r.init == init]
        for state in ("final_state", "best_state"):
            ps = []
            for r in rs:
                net = load_net(init_store, r, state, dev)
                ps.append(predict(net, val, dev))
                del net
            th[f"{init}:{state}"] = choose(ps, yv)
    for state in ("final_state", "best_state"):
        th[f"imagenet:{state}"] = imnet_th[f"resnet18_imagenet_full:{state}"]
    probes = {i: joblib.load(ROOT / "probes" / f"probe_{i}.joblib") for i in G.INITS}
    for i in G.INITS:
        Xv = np.load(ROOT / "probes" / f"features_{i}_val.npz")["X"]
        val_probe[i] = probes[i].predict_proba(Xv)[:, 1]
        th[f"probe:{i}"] = choose([val_probe[i]], yv)
    del val
    torch.cuda.empty_cache()
    th_path = out / "thresholds.json" if out is not None else None
    if a.dry_run and out is not None:
        th_path.write_text(json.dumps(th, indent=1))
    if not a.dry_run:
        if th_path.exists():
            old = json.loads(th_path.read_text())
            if {k: v["threshold"] for k, v in old.items()} != {k: v["threshold"] for k, v in th.items()}:
                print("STOP: recomputed thresholds differ from thresholds.json")
                return 2
        else:
            th_path.write_text(json.dumps(th, indent=1))
    for k, v in th.items():
        print(f"threshold {k:<22} {v['threshold']:.2f} (validation F1 {v['dice']:.4f}; at 0.5 {v['dice_at_default']:.4f})")

    # ---- 2. the target split
    t0 = time.perf_counter()
    results = {"inits": {}, "probes": {}, "cv": {}}
    probs = {}
    data = load_set(parts[target], G.SIZE)
    y, cls = data.y, data.cls
    groups = [("imagenet", imnet_store, imnet_runs)] + [(i, init_store, [r for r in init_runs if r.init == i])
                                                       for i in inits]
    for init, store, rs in groups:
        rows = []
        for r in rs:
            row = {"seed": r.seed}
            for state, tag in (("final_state", "primary"), ("best_state", "secondary")):
                net = load_net(store, r, state, dev)
                p = predict(net, data, dev)
                del net
                torch.cuda.empty_cache()
                if init == "imagenet" and not a.dry_run and not np.array_equal(p, imnet_probs[f"{r.name}_{tag}"]):
                    print(f"STOP: {r.name} {tag} no longer reproduces its Phase 4-3 test probabilities")
                    return 3
                if a.dry_run and tag == "primary":           # final weights = the last logged validation epoch
                    last = store.load(r)["curve"][-1]
                    now = {**D.threshold_free(p, y), **D.at_threshold(p, y, 0.5)}
                    bad = [k for k in ("ap", "auroc", "ber", "errors", "fn", "fp") if last[k] != now[k]]
                    if bad:
                        print(f"STOP: {r.name} final weights do not reproduce the logged validation {bad}")
                        return 3
                t = th[f"{init}:{state}"]["threshold"]
                row[tag] = D.report(p, y, cls, sorted({0.5, t}))
                probs[f"{init}_seed{r.seed}_{tag}"] = p
            rows.append(row)
            pr = row["primary"]["at"]["0.5"]
            print(f"{init:<9} seed {r.seed}: AP {row['primary']['ap']:.4f} BER@0.5 {pr['ber']:.4f} errors {pr['errors']} "
                  f"(missed {pr['fn']}, false {pr['fp']})", flush=True)
        results["inits"][init] = {"epochs": arm[0] if init == "random" else G.PRETRAINED_EPOCHS,
                                  "backbone_lr_mult": G.mult_of(rs[0]) if init != "imagenet" else 0.1,
                                  "thresholds": {s: th[f"{init}:{s}"]["threshold"] for s in ("final_state", "best_state")},
                                  "seeds": rows}
    print("imagenet: the Phase 4-3 runs reproduce their saved test probabilities bit for bit" if not a.dry_run else
          "every final weights file reproduces its last logged validation numbers")
    for i in G.INITS:
        net = backbone(i, dev)
        X = features(net, data, dev)
        del net
        torch.cuda.empty_cache()
        p = probes[i].predict_proba(X)[:, 1]
        t = th[f"probe:{i}"]["threshold"]
        results["probes"][i] = {"threshold": t, "report": D.report(p, y, cls, sorted({0.5, t}))}
        probs[f"probe_{i}"] = p
        r = results["probes"][i]["report"]
        print(f"probe {i:<9} AP {r['ap']:.4f} AUROC {r['auroc']:.4f} BER@0.5 {r['at']['0.5']['ber']:.4f} "
              f"at {t:g}: {r['at'][f'{t:g}']['ber']:.4f}", flush=True)
    for size in G.CV_SIZES:
        if size != G.SIZE:
            del data
            data = load_set(parts[target], size)
        rows = []
        for r in [r for r in cv_runs if r.size == size]:
            net = load_net(cv_store, r, "final_state", dev)
            p = predict(net, data, dev)
            del net
            torch.cuda.empty_cache()
            rep = D.report(p, y, cls, (0.5,))
            rows.append({"seed": r.seed, "fold": r.fold, "report": rep})
            probs[f"cv_{size}px_fold{r.fold}_seed{r.seed}"] = p
        results["cv"][str(size)] = rows
        print(f"cv {size} px: {len(rows)} fold models scored", flush=True)
    del data

    # ---- summary
    summ = {}
    print(f"\n{'DRY RUN, VALIDATION' if a.dry_run else 'TEST RESULT'} ({int(y.sum())} defective of {len(y)})")
    for init, r in results["inits"].items():
        t = f"{r['thresholds']['final_state']:g}"
        s = r["seeds"]
        summ[init] = {"ap": stats([x["primary"]["ap"] for x in s]),
                      "ber_0.5": stats([x["primary"]["at"]["0.5"]["ber"] for x in s]),
                      "ber_chosen": stats([x["primary"]["at"][t]["ber"] for x in s]), "threshold": float(t),
                      "errors_0.5": stats([x["primary"]["at"]["0.5"]["errors"] for x in s]),
                      "errors_chosen": stats([x["primary"]["at"][t]["errors"] for x in s]),
                      "missed_hyp_classes_0.5": stats([sum(x["primary"]["per_class"]["0.5"][str(c)]["missed"] for c in HYP)
                                                       for x in s]),
                      "secondary_ber_0.5": stats([x["secondary"]["at"]["0.5"]["ber"] for x in s])}
        m = summ[init]
        print(f"resnet18_{init:<9} ({r['epochs']} epochs) AP {m['ap'][0]:.4f} +- {m['ap'][1]:.4f}  BER@0.5 "
              f"{m['ber_0.5'][0]:.4f} +- {m['ber_0.5'][1]:.4f}  BER@{t} {m['ber_chosen'][0]:.4f}  errors@0.5 "
              f"{m['errors_0.5'][0]:.1f}  secondary BER@0.5 {m['secondary_ber_0.5'][0]:.4f}")
    tests = {}
    ref = results["inits"]["imagenet"]["seeds"]
    for init in [i for i in inits if i != "imagenet"]:
        s = results["inits"][init]["seeds"]
        t_i, t_r = (f"{results['inits'][k]['thresholds']['final_state']:g}" for k in (init, "imagenet"))
        tests[f"{init}_vs_imagenet"] = {
            "ber_0.5": G.welch([x["primary"]["at"]["0.5"]["ber"] for x in s], [x["primary"]["at"]["0.5"]["ber"] for x in ref]),
            "ber_chosen": G.welch([x["primary"]["at"][t_i]["ber"] for x in s], [x["primary"]["at"][t_r]["ber"] for x in ref]),
            "ap": G.welch([x["primary"]["ap"] for x in s], [x["primary"]["ap"] for x in ref])}
        w = tests[f"{init}_vs_imagenet"]["ber_0.5"]
        print(f"{init} against imagenet, BER@0.5: difference {w['diff']:+.4f}, Welch p = {w['p']:.3g}")
    cvs = {}
    for size, rows in results["cv"].items():
        cvs[size] = {"ber": stats([x["report"]["at"]["0.5"]["ber"] for x in rows]),
                     "ap": stats([x["report"]["ap"] for x in rows]),
                     "errors": stats([x["report"]["at"]["0.5"]["errors"] for x in rows]),
                     "missed_hyp_classes": stats([sum(x["report"]["per_class"]["0.5"][str(c)]["missed"] for c in HYP)
                                                  for x in rows])}
        c = cvs[size]
        print(f"cv fold models {size} px ({len(rows)}): AP {c['ap'][0]:.4f}  BER@0.5 {c['ber'][0]:.4f} +- {c['ber'][1]:.4f}  "
              f"errors {c['errors'][0]:.1f}  missed in classes 5 and 8 {c['missed_hyp_classes'][0]:.1f}")
    results.update(summary=summ, tests=tests, cv_summary=cvs)
    print(f"({time.perf_counter() - t0:.0f} s)")
    if a.dry_run and out is None:
        print("dry run complete; nothing written")
        return 0
    results["evaluated"] = time.strftime("%Y-%m-%d %H:%M:%S") + (" (DRY RUN, validation images)" if a.dry_run else "")
    path = out / "test_results.json"
    if path.exists():
        old = json.loads(path.read_text())
        same = {k: old[k] for k in ("inits", "probes", "cv")} == json.loads(json.dumps({k: results[k] for k in ("inits", "probes", "cv")}))
        print(f"test_results.json exists (first evaluated {old['evaluated']}); recomputed values "
              f"{'identical' if same else 'DIFFERENT'}; file kept as first written")
        return 0 if same else 2
    path.write_text(json.dumps(results, indent=1))
    np.savez_compressed(out / "test_probs.npz", y=y, cls=cls, **probs)
    print(f"saved {path} and {out / 'test_probs.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
