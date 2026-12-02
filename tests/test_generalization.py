"""Generalization study (Phase 4-4): budget rule, runs, cross-validation folds, statistics, starting weights."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import binomtest

from idefect.data.dagm import load_dagm
from idefect.data.dagm_cls import load_set
from idefect.training import dagm_protocol as DP
from idefect.training import generalization_protocol as G
from idefect.training.dagm_session import FoldData, Logger, run_session
from idefect.training.train_dagm import DagmTrainConfig, build_model, load_neu_backbone
from idefect.models.registry import build_cnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_dagm_detection import N, _make  # noqa: E402

CPU = torch.device("cpu")


def _rec(ber, ap=0.99):
    return {"curve": [{"ber": ber, "ap": ap, "auroc": 0.99, "errors": 3, "fn": 2, "fp": 1, "epoch": 30}],
            "best": {"ber": ber, "epoch": 30}, "wall_s": 1.0}


def _recs(bers, aps=None):
    """bers: {epochs: (seed 0, seed 1)}."""
    aps = aps or {}
    return {G.GRun("scratch_pilot", "random", G.SIZE, e, s).name: _rec(b[s], aps.get(e, 0.99))
            for e, b in bers.items() for s in G.PILOT_SEEDS}


def test_budget_rule():
    # 60 gains 0.01 over 30 (needed 0.005), 120 gains 0.002 over 60: 60
    d = G.choose_budget(_recs({30: (0.03, 0.032), 60: (0.02, 0.022), 120: (0.018, 0.02)}))
    assert d["epochs"] == 60
    # a large seed spread at 30 raises the margin: 60 is not taken, 120 is compared with 30
    # (30 epochs: mean 0.035, spread 0.03; 60 gains 0.0145, 120 gains 0.0335)
    d = G.choose_budget(_recs({30: (0.02, 0.05), 60: (0.02, 0.021), 120: (0.001, 0.002)}))
    assert d["epochs"] == 120
    d = G.choose_budget(_recs({30: (0.02, 0.05), 60: (0.02, 0.021), 120: (0.01, 0.011)}))   # 120 gains 0.0245
    assert d["epochs"] == 30
    # failed budgets are skipped; all failed: None
    d = G.choose_budget(_recs({30: (0.5, 0.5), 60: (0.05, 0.05), 120: (0.049, 0.049)}, {30: 0.2}))
    assert d["epochs"] == 60 and d["failed"]["30"]
    d = G.choose_budget(_recs({30: (0.5, 0.5), 60: (0.5, 0.5), 120: (0.5, 0.5)}, {30: 0.2, 60: 0.2, 120: 0.3}))
    assert d["epochs"] is None


def test_runs():
    assert len(G.scratch_pilot_runs()) == 6
    r = G.init_runs(60)
    assert [(x.init, x.epochs) for x in r] == [("random", 60)] * 5 + [("neu", 30)] * 5
    assert [x.init for x in G.init_runs(None)] == ["neu"] * 5
    cv = G.cv_runs()
    assert len(cv) == 20 and len({x.name for x in cv}) == 20
    assert all(x.seed == 0 for x in cv[:10]) and {(x.fold, x.size) for x in cv[:10]} == \
        {(k, s) for k in range(5) for s in (256, 512)}
    assert all(x.init == "imagenet" and x.epochs == 30 for x in cv)


def test_cv_folds(tmp_path):
    s = load_dagm(_make(tmp_path / "d", n_train=40), [1, 2])
    folds = G.make_cv_folds(s)
    train = [x for x in s if x.split == "Train"]
    assert sum(len(v) for v in folds.values()) == len(train)            # every Train-side image, no Test image
    f = G.fold_of(train, folds)
    sizes = np.bincount(f, minlength=G.CV_K)
    assert sizes.max() - sizes.min() <= 1
    for c in (1, 2):
        for flag in (False, True):
            m = np.array([x.cls == c and x.defective == flag for x in train])
            k = np.bincount(f[m], minlength=G.CV_K)
            assert k.max() - k.min() <= 1                                  # stratified
    assert G.make_cv_folds(s) == folds                                     # deterministic
    path = tmp_path / "cv.json"
    assert G.cv_fold_file(s, path) == folds and G.cv_fold_file(s, path) == folds
    doc = json.loads(path.read_text())
    name = next(iter(doc["folds"]["Class1"]))
    doc["folds"]["Class1"][name] = (doc["folds"]["Class1"][name] + 1) % G.CV_K
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        G.cv_fold_file(s, path)


def test_fold_data_holds_out_one_fold(tmp_path):
    s = [x for x in load_dagm(_make(tmp_path / "d", n_train=40), [1, 2]) if x.split == "Train"]
    fold = G.fold_of(s, G.make_cv_folds(s))
    fd = FoldData(s, fold, lambda smp, size: load_set(smp, size, native=N))
    for k in range(G.CV_K):
        tr, va = fd.get_for(G.GRun("cv", "imagenet", N, 1, 0, k))
        assert set(va.ids) == {x.id for x, f in zip(s, fold) if f == k}
        assert not set(tr.ids) & set(va.ids) and len(tr) + len(va) == len(s)
        full = {x.id: i for i, x in enumerate(s)}
        i = full[va.ids[0]]
        assert torch.equal(va.images[0], fd.full[N].images[i])


def test_mcnemar_and_paired():
    assert G.mcnemar_exact(0, 0) == 1.0 and G.mcnemar_exact(4, 4) == 1.0
    for b, c in ((0, 5), (3, 12), (20, 9)):
        assert G.mcnemar_exact(b, c) == pytest.approx(binomtest(b, b + c, 0.5).pvalue)
    a = np.array([1, 1, 0, 0, 1, 0], bool)
    b = np.array([1, 0, 0, 1, 0, 0], bool)
    r = G.paired_misses(a, b)
    assert (r["wrong_a"], r["wrong_b"], r["only_a"], r["only_b"]) == (3, 2, 2, 1)
    w = G.welch([1, 2, 3], [4, 5, 6])
    assert w["diff"] == -3 and w["every_a_below_every_b"] and 0 < w["p"] < 0.05


def test_neu_weights_load_backbone_and_replace_head(tmp_path):
    torch.manual_seed(1)
    neu = build_cnn("resnet18_imagenet", num_classes=6, finetune="full", pretrained=False)
    path = tmp_path / "neu.pt"
    torch.save({"arch": "resnet18_imagenet", "finetune": "full", "state_dict": neu.state_dict()}, path)
    cfg = DagmTrainConfig(arch="resnet18_imagenet", init="neu", init_path=str(path))
    torch.manual_seed(2)
    m = build_model(cfg, pretrained=True)
    sd, ns = m.state_dict(), neu.state_dict()
    body = [k for k in sd if not k.startswith(("head.", "net.fc."))]
    assert body and all(torch.equal(sd[k], ns[k]) for k in body)
    assert sd["head.1.weight"].shape == (2, 512)
    torch.manual_seed(2)
    rnd = build_model(DagmTrainConfig(arch="resnet18_imagenet", init="random"), pretrained=True)
    assert torch.equal(rnd.state_dict()["head.1.weight"], sd["head.1.weight"])   # same fresh head
    assert not torch.equal(rnd.state_dict()["net.conv1.weight"], sd["net.conv1.weight"])
    torch.save({"arch": "densenet121_imagenet", "state_dict": neu.state_dict()}, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        load_neu_backbone(rnd, str(tmp_path / "bad.pt"))
    with pytest.raises(ValueError):
        build_model(DagmTrainConfig(arch="custom_cnn", init="neu"), pretrained=True)


def test_session_over_folds_and_records(tmp_path):
    s = [x for x in load_dagm(_make(tmp_path / "d", n_train=40), [1, 2]) if x.split == "Train"]
    fold = G.fold_of(s, G.make_cv_folds(s))
    runs = [G.GRun("cv", "imagenet", N, 2, 0, k) for k in (0, 1)]

    def config_for(r):
        return DagmTrainConfig(arch="custom_cnn", size=r.size, batch=8, epochs=r.epochs, compile=False,
                               base_channels=8, seed=r.seed)

    def session(max_runs):
        fd = FoldData(s, fold, lambda smp, size: load_set(smp, size, native=N))
        st = DP.Store(tmp_path / "cv")
        assert run_session(st, lambda: runs, config_for, fd, Logger(tmp_path / "log.txt"), max_runs=max_runs,
                           probe_epochs=1, device=CPU, pretrained=False) == 0
        return st

    session(1)
    st = session(0)                                     # probe of fold 0, then fold 1
    assert "probe identical" in (tmp_path / "log.txt").read_text()
    rec = st.load(runs[1])
    assert rec["fold"] == 1 and rec["init"] == "imagenet" and rec["name"] == runs[1].name
    assert DP.Store(tmp_path / "cv").done(runs[0]) and DP.Store(tmp_path / "cv").done(runs[1])


def test_amendment_pilot2_and_random_arm():
    p2 = G.scratch_pilot2_runs()
    assert len(p2) == 6 and all(r.lr_mult == G.PILOT2_MULT and G.mult_of(r) == 0.1 for r in p2)
    assert {r.name for r in p2}.isdisjoint({r.name for r in G.scratch_pilot_runs()})
    assert all(G.mult_of(r) == 1.0 for r in G.scratch_pilot_runs())            # pilot 1 names and recipe unchanged
    assert G.scratch_pilot_runs()[0].name == "scratch_pilot_resnet18_random_256px_30ep_seed0"
    recs = {G.GRun("scratch_pilot2", "random", G.SIZE, e, s, lr_mult=0.1).name: _rec(b, 0.9)
            for e, b in ((30, 0.03), (60, 0.02), (120, 0.019)) for s in G.PILOT_SEEDS}
    assert G.choose_budget(recs, "scratch_pilot2", 0.1)["epochs"] == 60
    ok, failed = {"epochs": 60}, {"epochs": None}
    assert G.random_arm(ok, None) == (60, None)                    # pilot 1 decides when it succeeds
    assert G.random_arm(failed, ok) == (60, G.PILOT2_MULT)          # else pilot 2, with its recipe
    assert G.random_arm(failed, failed) is None
    for d1, d2 in ((None, None), (failed, None)):
        with pytest.raises(ValueError):
            G.random_arm(d1, d2)
    runs = G.init_plan(failed, ok)
    rnd = [r for r in runs if r.init == "random"]
    assert len(rnd) == 5 and all(r.epochs == 60 and G.mult_of(r) == 0.1 for r in rnd)
    assert [r.init for r in G.init_plan(failed, failed)] == ["neu"] * 5
    assert all(G.mult_of(r) == 0.1 for r in runs if r.init == "neu")
