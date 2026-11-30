"""Main U-Net protocol: run plan, loss-weight rule, statistics, resumable storage."""

import json

import numpy as np
import pytest
import torch

from idefect.training import unet_protocol as P


def _curve(dice, fp=None, steps_per=10):
    fp = fp if fp is not None else [1] * len(dice)
    return [{"step": (i + 1) * steps_per, "wall_s": float(i), "epochs": float(i + 1), "train_loss": 0.1,
             "grad_norm_mean": 0.2, "grad_norm_max": 0.5, "dice": d, "iou": d / 2, "loss": 0.2,
             "tp_fp_fn": [1, 2, 3], "fp_images": f} for i, (d, f) in enumerate(zip(dice, fp))]


def _rec(dice, fp=None):
    c = _curve(dice, fp)
    return {"curve": c, "best": max(c, key=lambda p: p["dice"]), "config": {"steps": 10 * len(c)}, "wall_s": 1.0}


def _study(late_by_lam, fp_by_lam=None, collapse=()):
    recs = {}
    for lam in P.LAMBDAS:
        for f in P.FOLDS:
            d = [0.3] * 12 + [late_by_lam[lam]] * 4                 # last quarter = last 4 of 16 checks
            fp = [1] * 12 + [(fp_by_lam or {}).get(lam, 1)] * 4
            if lam in collapse:
                d[5:9] = [0.0] * 4
                fp[5:9] = [0] * 4
            recs[P.Run(1, lam, f, P.SEED_STUDY).name] = _rec(d, fp)
    return recs


def test_plan_has_the_study_then_the_main_seeds():
    study = P.plan_runs()
    assert len(study) == len(P.FOLDS) * len(P.LAMBDAS) == 12
    assert all(r.stage == 1 and r.seed == P.SEED_STUDY for r in study)
    full = P.plan_runs(1.0)
    assert len(full) == P.n_total() == 24 and full[:12] == study
    assert {(r.fold, r.seed) for r in full[12:]} == {(f, s) for f in P.FOLDS for s in P.SEEDS_MAIN}
    assert len({r.name for r in full}) == 24


def test_late_ma5_and_collapse():
    c = _curve([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], [5, 5, 5, 5, 5, 5, 2, 4])
    assert P.late(c) == {"dice": pytest.approx(0.75), "fp": pytest.approx(3.0)}
    assert P.ma5(c)["dice"] == pytest.approx(0.6)
    flat = _curve([0.5, 0.0, 0.0, 0.0, 0.5], [3, 0, 0, 0, 3])
    assert P.collapsed(flat, 50) and not P.collapsed(_curve([0.5, 0.0, 0.0, 0.5], [3, 0, 0, 3]), 40)


def test_lambda_rule_keeps_the_default_inside_the_noise():
    ch = P.choose_lambda(_study({0.0: 0.6, 0.5: 0.70, 1.0: 0.69, 2.0: 0.705}))
    assert ch["lambda"] == 1.0 and "inside the seed noise" in ch["reason"]


def test_lambda_rule_takes_a_clear_winner():
    ch = P.choose_lambda(_study({0.0: 0.6, 0.5: 0.70, 1.0: 0.68, 2.0: 0.71}))
    assert ch["lambda"] == 2.0


def test_lambda_rule_excludes_collapse_and_false_alarms():
    ch = P.choose_lambda(_study({0.0: 0.9, 0.5: 0.80, 1.0: 0.70, 2.0: 0.75}, fp_by_lam={0.5: 4.5}, collapse=(0.0,)))
    assert 0.0 not in ch["eligible"] and 0.5 not in ch["eligible"]          # FP 4.5 > 1 + 2
    assert ch["lambda"] == 2.0


def test_same_curve_ignores_timing_only():
    a = _curve([0.1, 0.2])
    b = [dict(p, wall_s=p["wall_s"] + 9) for p in a]
    assert P.same_curve(a, b) == []
    b[1]["dice"] = 0.2000001
    assert P.same_curve(a, b) and P.same_curve(a, a[:1], 2)


def test_store_marks_a_run_done_only_with_both_files(tmp_path):
    st = P.Store(tmp_path)
    run = P.Run(1, 0.5, 2, 0)
    w = {"w": torch.ones(2)}
    rec = _rec([0.1, 0.2])
    st.save(run, {**rec, "best_state": w, "final_state": w, "norm": [0.5, 0.1]})
    assert st.done(run) and st.load(run)["lam"] == 0.5 and "best_state" not in st.load(run)
    ck = torch.load(st.pt(run))
    assert torch.equal(ck["best_state"]["w"], w["w"]) and ck["norm"] == [0.5, 0.1]
    assert not list(tmp_path.rglob("*.tmp"))
    st.pt(run).unlink()
    assert not st.done(run)                               # a record alone is not a finished run


def test_runs_split_over_sessions_equal_one_session(tmp_path):
    """Two 'sessions' (fresh data objects, a fresh store) give the records of one continuous session."""
    import cv2

    from idefect.data.kolektor import KolektorSample
    from idefect.data.kolektor_seg import load_seg
    from idefect.training.train_unet import UNetTrainConfig, train_unet

    rng = np.random.default_rng(0)
    smp = []
    for i in range(6):
        img = (rng.random((60, 30)) * 255).astype(np.uint8)
        m = np.zeros((60, 30), np.uint8)
        if i % 2 == 0:
            m[20 + i:26 + i, 10:14] = 255
        ip, mp = tmp_path / f"i{i}.png", tmp_path / f"m{i}.png"
        cv2.imwrite(str(ip), img)
        cv2.imwrite(str(mp), m)
        smp.append(KolektorSample(f"kos{i:02d}", 0, str(ip), str(mp), bool(m.any()), int((m > 0).sum()), 60, 30))
    cpu = torch.device("cpu")
    runs = [P.Run(1, lam, 0, 0) for lam in (0.0, 1.0)] + [P.Run(2, 1.0, 0, s) for s in (1, 2)]

    def session(store, todo):
        tr, va = load_seg(smp[:4], (64, 32), cpu), load_seg(smp[4:], (64, 32), cpu)
        for r in todo:
            if not store.done(r):
                cfg = UNetTrainConfig(base=4, batch=2, steps=6, val_every=3, compile=False, dice_weight=r.lam, seed=r.seed)
                store.save(r, train_unet(cfg, tr, va, cpu, log=lambda m: None))

    one = P.Store(tmp_path / "one")
    session(one, runs)
    split = tmp_path / "split"
    session(P.Store(split), runs[:2])
    session(P.Store(split), runs)                         # second session skips the finished runs
    two = P.Store(split)
    for r in runs:
        assert P.same_curve(one.load(r)["curve"], two.load(r)["curve"]) == []
        a, b = torch.load(one.pt(r)), torch.load(two.pt(r))
        assert all(torch.equal(a["best_state"][k], b["best_state"][k]) for k in a["best_state"])
        assert all(torch.equal(a["final_state"][k], b["final_state"][k]) for k in a["final_state"])
