#!/usr/bin/env python3
"""Export the models the app uses for KolektorSDD and DAGM (Phase 4-5), plus its reference files.

Choices fixed before this script ran (recorded in docs/experiments.md, section 42):
* DAGM detector: the Phase 4-3 pilot ResNet-18 at 512 px, seed 0, final weights
  (trained on the Phase 4-3 training split; 512 px is favoured by the Phase 4-4
  cross-validation). Its threshold comes from its own validation predictions by
  the Phase 4-3 rule. It had never been scored on test; ``--test-check`` does
  that once, as a check (nothing is chosen from it).
* KolektorSDD segmenter: the Phase 4-2 U-Net of fold 2 (the fold with the most
  training images), seed 0, best-validation weights (the Phase 4-2 primary
  model), at fold 2's own validation threshold. Its test result is the one
  Phase 4-2 already measured.

Every model must first reproduce its logged validation numbers through the
training code path; the app's own code path (float32) is then compared with it.

Writes experiments/app/:
  dagm_detector.pt, kolektor_unet.pt   the models with threshold, provenance and reference statistics
  seen_index.json                      pixel key -> dataset, image and its role for the app model (test
                                       files are read only to hash them; no model sees them here)
  neu_agreement.json                   how much the NEU models agree on validation images
  dagm_detector_test.json              (--test-check) the one test check of the DAGM detector

Usage:
    python scripts/app_models.py                # validation only
    python scripts/app_models.py --test-check   # once, after the export: the DAGM detector on test
    python scripts/app_models.py --index-only   # rebuild seen_index.json only
"""

import _bootstrap  # noqa: F401

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from idefect.config import load_config
from idefect.data.dagm import load_dagm
from idefect.data.dagm_cls import load_set, split_samples
from idefect.data.kolektor import load_kolektorsdd
from idefect.data.kolektor_seg import fold_samples, load_seg
from idefect.evaluation import detection as D
from idefect.evaluation import segmentation as SE
from idefect.inference.detect import DagmDetector
from idefect.inference.input_check import reference_stats
from idefect.inference.segment import KolektorSegmenter
from idefect.inference.seen import build_index, save_index
from idefect.training import dagm_protocol as DP
from idefect.training import unet_protocol as UP
from idefect.training.train_dagm import DagmTrainConfig, build_model, predict

OUT = Path("experiments/app")
DAGM_RUN = DP.Run("pilot", "resnet18_imagenet", "full", 512, 0)
DAGM_STORE = Path("experiments/logs/dagm/pilot")
UNET_FOLD, UNET_SEED = 2, 0
UNET_STORE = Path("experiments/logs/unet_main")
CANVAS = (1296, 512)
KEYS = ("ap", "auroc", "ber", "errors", "fn", "fp")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def choose(p, y):
    """The Phase 4-3 threshold rule (best F1 of the defective class; within 0.002, closest to 0.5)."""
    rows = np.array([D.counts(p, y, t)[:3] for t in SE.GRID])
    rows = np.c_[rows, np.zeros((len(rows), 2), np.int64)]
    return SE.choose_threshold(rows, SE.GRID)


@torch.no_grad()
def app_probabilities(det: DagmDetector, data) -> np.ndarray:
    """The app's code path (float32, one image at a time)."""
    return np.array([det.probability(data.images[i, 0].numpy()) for i in range(len(data))])


def export_dagm(parts, dev):
    store = DP.Store(DAGM_STORE)
    ck = torch.load(store.pt(DAGM_RUN), map_location="cpu", weights_only=False)
    val = load_set(parts["val"], DAGM_RUN.size)
    net = build_model(DagmTrainConfig(**ck["config"]), pretrained=False).to(dev).to(memory_format=torch.channels_last)
    net.load_state_dict(ck["final_state"])
    p_train = predict(net, val, dev)                       # the training code path (bfloat16)
    last = store.load(DAGM_RUN)["curve"][-1]
    now = {**D.threshold_free(p_train, val.y), **D.at_threshold(p_train, val.y, 0.5)}
    same_counts = all(last[k] == now[k] for k in ("errors", "fn", "fp"))
    close = all(abs(last[k] - now[k]) < 1e-3 for k in ("ap", "auroc", "ber"))
    print(f"DAGM {DAGM_RUN.name}: logged validation {[last[k] for k in KEYS]}, now {[now[k] for k in KEYS]} "
          f"({'identical' if all(last[k] == now[k] for k in KEYS) else 'counts identical, scores within 0.001' if same_counts and close else 'DIFFERENT'})")
    if not (same_counts and close):
        raise SystemExit("STOP: the DAGM checkpoint does not reproduce its logged validation numbers")
    del net
    torch.cuda.empty_cache()

    payload = {"state_dict": ck["final_state"], "config": ck["config"], "size": DAGM_RUN.size, "threshold": 0.5}
    tmp = OUT / "dagm_detector.pt"
    torch.save(payload, tmp)
    det = DagmDetector(tmp, dev)
    p_app = app_probabilities(det, val)
    flips = int(((p_app > 0.5) != (p_train > 0.5)).sum())
    print(f"DAGM app path (float32) against the training path (bfloat16): largest probability difference "
          f"{np.abs(p_app - p_train).max():.2e}, decisions at 0.5 that differ: {flips} of {len(val)}")
    th = choose(p_app, val.y)
    t = th["threshold"]
    print(f"DAGM threshold (Phase 4-3 rule, its own validation predictions): {t:.2f} (F1 {th['dice']:.4f}; at 0.5 "
          f"{th['dice_at_default']:.4f}; within the tie {th['within_tie']})")
    ref = reference_stats([s.image for s in parts["train"]])
    oof = np.load("experiments/logs/generalization/cv/oof.npz")     # Phase 4-4, Train side only
    yo = oof["y"]
    evidence = {"source": "Phase 4-4 cross-validation, 512 px, out-of-fold (Train side, no test image)",
                "images": int(len(yo)), "normal": int((yo == 0).sum()),
                "highest_normal_probability": max(float(oof[f"p512_seed{s}"][yo == 0].max()) for s in (0, 1)),
                "at_threshold": {str(s): {"missed": int(((oof[f"p512_seed{s}"] <= t) & (yo == 1)).sum()),
                                          "false_alarms": int(((oof[f"p512_seed{s}"] > t) & (yo == 0)).sum())}
                                 for s in (0, 1)},
                "at_0.5": {str(s): {"missed": int(((oof[f"p512_seed{s}"] <= 0.5) & (yo == 1)).sum()),
                                    "false_alarms": int(((oof[f"p512_seed{s}"] > 0.5) & (yo == 0)).sum())}
                           for s in (0, 1)}}
    print(f"threshold evidence (out of fold, 512 px): highest normal probability {evidence['highest_normal_probability']:.4f}; "
          f"at {t:g} {evidence['at_threshold']}, at 0.5 {evidence['at_0.5']}")
    payload.update(
        threshold=t, threshold_rule=th, threshold_evidence=evidence,
        source={"run": DAGM_RUN.name, "checkpoint": str(store.pt(DAGM_RUN)), "sha256": sha256(store.pt(DAGM_RUN)),
                "weights": "final", "trained_on": f"Phase 4-3 training split ({len(parts['train'])} images)"},
        validation={"n": len(val), "defective": int(val.y.sum()), **D.report(p_app, val.y, val.cls, sorted({0.5, t}))},
        reference=ref, test=None, exported=time.strftime("%Y-%m-%d %H:%M:%S"))
    torch.save(payload, tmp)
    v = payload["validation"]["at"][f"{t:g}"]
    print(f"DAGM detector saved: validation at {t:g}: {v['errors']} wrong of {len(val)} (missed {v['fn']}, false {v['fp']})")
    return val


def export_unet(dev):
    samples = load_kolektorsdd(load_config("configs/neu_baseline.yaml").kolektorsdd.root)
    folds = json.loads(Path("data/splits/kolektorsdd_folds.json").read_text())["folds"]
    parts = fold_samples(samples, folds[UNET_FOLD])
    store = UP.Store(UNET_STORE)
    lam = store.lambda_choice()["lambda"]
    run = UP.Run(1 if UNET_SEED == UP.SEED_STUDY else 2, lam, UNET_FOLD, UNET_SEED)
    val = load_seg(parts["val"], CANVAS, dev)
    net, stats, ck = SE.load_unet(store.pt(run), dev)
    grid = list(SE.GRID)
    c = SE.data_counts(net, val, stats, grid, dev)
    logged = store.load(run)["best"]
    i05 = grid.index(0.5)
    ok = c[i05, :3].tolist() == logged["tp_fp_fn"] and int(c[i05, 3]) == logged["fp_images"]
    print(f"U-Net {run.name}: logged validation at 0.5 {logged['tp_fp_fn'] + [logged['fp_images']]}, now "
          f"{c[i05, :4].tolist()} ({'identical' if ok else 'DIFFERENT'})")
    if not ok:
        raise SystemExit("STOP: the U-Net checkpoint does not reproduce its logged validation numbers")
    del net
    torch.cuda.empty_cache()

    th = json.loads((UNET_STORE / "thresholds.json").read_text())["folds"][str(UNET_FOLD)]
    t = float(th["threshold"])
    payload = {"state_dict": ck["best_state"], "config": ck["config"], "norm": list(ck["norm"]), "threshold": t}
    path = OUT / "kolektor_unet.pt"
    torch.save(payload, path)
    seg = KolektorSegmenter(path, dev)
    tot = np.zeros(3, np.int64)
    fp_images = 0
    for i, s in enumerate(parts["val"]):
        h = int(val.heights[i])
        img = val.image[i, 0, :h, :500].cpu().numpy()
        gt = val.mask[i, 0, :h, :500].cpu().numpy().astype(bool)
        pred = seg.probability(img) > t
        tot += [int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())]
        fp_images += int(pred.any() and not gt.any())
    d_app = SE.metrics(*tot)["dice"]
    d_log = logged["dice"]
    print(f"U-Net app path (float32) on validation: Dice {d_app:.4f} at {t:g} (training path {d_log:.4f}), "
          f"false-alarm images {fp_images} (training path {logged['fp_images']})")
    test = json.loads((UNET_STORE / "test_results.json").read_text())["folds"][str(UNET_FOLD)]
    seed_test = next(x for x in test["seeds"] if x["seed"] == UNET_SEED)[f"primary@{t:g}"]
    payload.update(
        threshold_rule={k: th[k] for k in ("threshold", "dice", "best_dice", "dice_at_default", "within_tie")},
        source={"run": run.name, "checkpoint": str(store.pt(run)), "sha256": sha256(store.pt(run)), "weights": "best validation",
                "fold": UNET_FOLD, "trained_on": f"fold {UNET_FOLD} training parts ({len(parts['train'])} images)"},
        validation={"images": len(val), "dice_app_path": d_app, "dice_training_path": d_log, "tp_fp_fn": tot.tolist(),
                    "fp_images": fp_images},
        test={**seed_test, "images": test["test_images"], "evaluated": "Phase 4-2 (once)"},
        reference=reference_stats([s.image for s in parts["train"]]),
        exported=time.strftime("%Y-%m-%d %H:%M:%S"))
    torch.save(payload, path)
    print(f"U-Net saved: test (Phase 4-2) Dice {seed_test['dice']:.4f}, {seed_test['fp_images']} of "
          f"{seed_test['normal_images']} normal images with a false detection")
    return samples, parts


def neu_agreement():
    """How often the trained NEU models agree on a validation image (the reference for the app's warning)."""
    from idefect.data.datasets import build_split
    from idefect.inference.input_check import agreement
    from idefect.inference.predict import Predictor

    results = Path("experiments/results")
    arts = sorted(results.glob("*.joblib")) + sorted(results.glob("*.pt"))
    cfg = load_config("configs/neu_baseline.yaml")
    _, _, split, _ = build_split(cfg, cache_only=True)
    preds = {a.name: [Predictor(a).predict(p).label for p, _ in split.val] for a in arts}
    shares = np.array([agreement([preds[a][i] for a in preds])["share"] for i in range(len(split.val))])
    out = {"models": list(preds), "images": len(split.val), "all_agree": float(np.mean(shares == 1.0)),
           "share_quantiles": {q: float(np.quantile(shares, float(q))) for q in ("0.01", "0.05", "0.1", "0.5")},
           "floor": float(np.quantile(shares, 0.05)),
           "rule": "warn when the share of models that agree with the majority is below the 5th percentile "
                   "of that share over the NEU validation images"}
    (OUT / "neu_agreement.json").write_text(json.dumps(out, indent=1))
    print(f"NEU agreement over {len(arts)} models on {len(split.val)} validation images: all agree on "
          f"{out['all_agree']:.3f} of them; 5th percentile of the majority share {out['floor']:.3f}")


def seen(dagm_parts, kos_samples, kos_parts):
    role = {"train": "training", "val": "validation", "test": "test"}
    entries = [(s.image, "KolektorSDD", s.id, role[k], s.mask) for k, v in kos_parts.items() for s in v]
    entries += [(s.image, "DAGM 2007", s.id, role[k], s.label or "") for k, v in dagm_parts.items() for s in v]
    index = build_index(entries)
    save_index(index, OUT / "seen_index.json")
    left = len({s.id for s in kos_samples}) - sum(len(v) for v in kos_parts.values())
    print(f"seen index: {len(index)} distinct images ({len(entries)} files; {left} KolektorSDD images in no fold)")


def test_check(dev):
    path = OUT / "dagm_detector_test.json"
    det = DagmDetector(OUT / "dagm_detector.pt", dev)
    cfg = load_config("configs/neu_baseline.yaml")
    parts = split_samples(load_dagm(cfg.dagm.root, cfg.dagm.classes), "data/splits/dagm_split.json")
    test = load_set(parts["test"], det.size)
    p = app_probabilities(det, test)
    t = det.threshold
    res = {"model": det.meta["source"]["run"], "threshold": t, "n": len(test), "defective": int(test.y.sum()),
           **D.report(p, test.y, test.cls, sorted({0.5, t})), "evaluated": time.strftime("%Y-%m-%d %H:%M:%S")}
    if path.exists():
        old = json.loads(path.read_text())
        same = {k: old[k] for k in ("ap", "auroc", "at")} == json.loads(json.dumps({k: res[k] for k in ("ap", "auroc", "at")}))
        print(f"{path} exists (first evaluated {old['evaluated']}); recomputed values {'identical' if same else 'DIFFERENT'}")
        return 0 if same else 2
    path.write_text(json.dumps(res, indent=1))
    a = res["at"][f"{t:g}"]
    print(f"DAGM detector on test (once): AP {res['ap']:.4f}, ROC-AUC {res['auroc']:.4f}; at {t:g}: BER {a['ber']:.4f}, "
          f"{a['errors']} wrong of {len(test)} (missed {a['fn']} of {res['defective']}, false {a['fp']}); "
          f"at 0.5: {res['at']['0.5']['errors']} wrong")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-check", action="store_true")
    ap.add_argument("--index-only", action="store_true")
    a = ap.parse_args()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    if a.test_check:
        if not (OUT / "dagm_detector.pt").exists():
            print("STOP: export first (python scripts/app_models.py)")
            return 2
        return test_check(dev)
    cfg = load_config("configs/neu_baseline.yaml")
    dagm_parts = split_samples(load_dagm(cfg.dagm.root, cfg.dagm.classes), "data/splits/dagm_split.json")
    if a.index_only:
        kos = load_kolektorsdd(cfg.kolektorsdd.root)
        folds = json.loads(Path("data/splits/kolektorsdd_folds.json").read_text())["folds"]
        seen(dagm_parts, kos, fold_samples(kos, folds[UNET_FOLD]))
        return 0
    export_dagm({k: v for k, v in dagm_parts.items() if k != "test"}, dev)   # test images are not loaded here
    kos_samples, kos_parts = export_unet(dev)
    seen(dagm_parts, kos_samples, kos_parts)
    neu_agreement()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
