"""DAGM detection (Phase 4-3): split use, image sets, augmentation, metrics, trainer, rules, resumable sessions."""

import json

import cv2
import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from idefect.data.dagm import load_dagm, validation_split
from idefect.data.dagm_cls import augment, load_set, split_samples
from idefect.data.kolektor import DatasetError
from idefect.evaluation import detection as D
from idefect.training import dagm_protocol as P
from idefect.training.dagm_session import Logger, SizedData, run_session
from idefect.training.train_dagm import DagmTrainConfig, train_dagm

CPU = torch.device("cpu")
N = 32          # synthetic native size


def _labels(path, rows):
    lines = ["1"] + [f"{rid}\t{flag}\t{rid}.PNG\t0\t{rid + '_label.PNG' if flag else '0'}\t" for rid, flag in rows]
    path.write_text("\r\n".join(lines) + "\r\n")


def _make(root, classes=(1, 2), n_train=24, n_test=12):
    """Synthetic DAGM: noise texture; defective images carry a bright square."""
    rng = np.random.default_rng(0)
    for c in classes:
        rid = 0
        for split, n in (("Train", n_train), ("Test", n_test)):
            d = root / f"Class{c}" / split
            (d / "Label").mkdir(parents=True)
            rows = []
            for _ in range(n):
                rid += 1
                name = f"{rid:04d}"
                flag = int(rid % 3 == 0)
                img = (rng.random((N, N)) * 120 + 40).astype(np.uint8)
                if flag:
                    img[10:16, 12:18] = 250
                    m = np.zeros((N, N), np.uint8)
                    m[8:18, 10:20] = 255
                    cv2.imwrite(str(d / "Label" / f"{name}_label.PNG"), m)
                cv2.imwrite(str(d / f"{name}.PNG"), img)
                rows.append((name, flag))
            _labels(d / "Label" / "Labels.txt", rows)
    return root


def _split_file(samples, path):
    assign = validation_split(samples, 0.25, 7)
    val = {}
    for s in samples:
        if assign[s.id] == "val":
            val.setdefault(f"Class{s.cls}", []).append(s.name)
    path.write_text(json.dumps({"val": val}))
    return assign


def test_split_samples_follow_the_split_file(tmp_path):
    s = load_dagm(_make(tmp_path / "d"), [1, 2])
    assign = _split_file(s, tmp_path / "split.json")
    parts = split_samples(s, tmp_path / "split.json")
    assert sum(len(v) for v in parts.values()) == len(s)
    for k, v in parts.items():
        assert all(assign[x.id] == k for x in v)
    assert all(x.split == "Test" for x in parts["test"]) and all(x.split == "Train" for x in parts["val"])
    bad = json.loads((tmp_path / "split.json").read_text())
    bad["val"]["Class1"].append("9999.PNG")
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(DatasetError):
        split_samples(s, tmp_path / "bad.json")


def test_load_set_resizes_by_area_and_checks_size(tmp_path):
    s = load_dagm(_make(tmp_path / "d"), [1, 2])
    full = load_set(s[:4], N, native=N)
    half = load_set(s[:4], N // 2, native=N)
    assert full.images.dtype == torch.uint8 and full.images.shape == (4, 1, N, N) and half.images.shape == (4, 1, 16, 16)
    a = full.images[0, 0].numpy()
    assert np.array_equal(a, cv2.imread(s[0].image, cv2.IMREAD_GRAYSCALE))
    assert np.array_equal(half.images[0, 0].numpy(), cv2.resize(a, (16, 16), interpolation=cv2.INTER_AREA))
    with pytest.raises(DatasetError):
        load_set(s[:1], 16, native=64)


def test_augment_is_a_flip_or_rotation_of_each_image():
    x = torch.arange(4 * 16, dtype=torch.uint8).view(4, 1, 4, 4).repeat(4, 1, 1, 1)
    out = augment(x, np.random.default_rng(1))
    for i in range(len(x)):
        cands = [x[i]]
        for h in (False, True):
            for v in (False, True):
                for r in (False, True):
                    t = x[i]
                    t = t.flip(-1) if h else t
                    t = t.flip(-2) if v else t
                    cands.append(t.rot90(1, (-2, -1)) if r else t)
        assert any(torch.equal(out[i], c) for c in cands)


def test_detection_metrics():
    y = np.array([1, 1, 0, 0, 0, 1])
    p = np.array([0.9, 0.4, 0.6, 0.1, 0.2, 0.7])
    assert D.counts(p, y, 0.5).tolist() == [2, 1, 1, 2]
    r = D.at_threshold(p, y, 0.5)
    assert r["ber"] == pytest.approx(1 - (2 / 3 + 2 / 3) / 2) and r["errors"] == 2 and r["f1"] == pytest.approx(4 / 6)
    tf = D.threshold_free(p, y)
    assert tf["auroc"] == pytest.approx(roc_auc_score(y, p)) and tf["ap"] == pytest.approx(average_precision_score(y, p))
    pc = D.per_class_errors(p, y, np.array([1, 1, 1, 2, 2, 2]), 0.5)
    assert pc["1"] == {"images": 3, "defective": 2, "missed": 1, "false_alarms": 1}
    assert pc["2"]["missed"] == 0 and pc["2"]["false_alarms"] == 0
    assert json.loads(json.dumps(pc)) == pc                     # the same keys in memory and after saving


def _sets(tmp_path):
    s = load_dagm(_make(tmp_path / "d"), [1, 2])
    _split_file(s, tmp_path / "split.json")
    parts = split_samples(s, tmp_path / "split.json")
    return parts, (lambda smp, size: load_set(smp, size, native=N))


def test_trainer_is_reproducible_and_keeps_both_models(tmp_path):
    parts, loader = _sets(tmp_path)
    tr, va = loader(parts["train"], N), loader(parts["val"], N)
    cfg = DagmTrainConfig(arch="custom_cnn", size=N, batch=8, epochs=3, compile=False, base_channels=8, seed=5)
    a = train_dagm(cfg, tr, va, CPU, log=lambda m: None, pretrained=False)
    b = train_dagm(cfg, tr, va, CPU, log=lambda m: None, pretrained=False)
    assert P.same_curve(a["curve"], b["curve"]) == [] and len(a["curve"]) == 3
    assert all(torch.equal(a["final_state"][k], b["final_state"][k]) for k in a["final_state"])
    assert a["best"]["ber"] == min(p["ber"] for p in a["curve"])
    assert a["curve"][-1]["lr"] == pytest.approx(0.0, abs=1e-9) or a["steps_run"] == a["steps"]
    # stopping early keeps the schedule of the full budget: the first epoch is identical
    part = train_dagm(DagmTrainConfig(**{**cfg.__dict__, "stop_after_steps": len(tr) // 8}), tr, va, CPU,
                      log=lambda m: None, pretrained=False)
    assert len(part["curve"]) == 1 and P.same_curve(part["curve"], a["curve"], 1) == []


def test_batch_and_size_rules():
    fits = {f"{P.Run('pilot', a, f, s, 0).model}_{s}px_b{b}": {"fits": not (b == 64 and s == 512 and a != "custom_cnn")}
            for a, f in P.MODELS for s in P.SIZES for b in P.BATCHES}
    assert P.choose_batch(fits) == 32
    fits = {k: {"fits": True} for k in fits}
    assert P.choose_batch(fits) == 64

    def rec(ber, ap=0.99):
        return {"curve": [{"ber": ber, "ap": ap, "auroc": 0.99, "errors": 3, "fn": 2, "fp": 1, "epoch": 30}],
                "best": {"ber": ber, "epoch": 30}, "wall_s": 1.0}

    def recs(b256, b512, ap512=0.99):
        out = {}
        for a, f in P.MODELS:
            for seed, (x, y) in enumerate(zip(b256, b512)):
                out[P.Run("pilot", a, f, 256, seed).name] = rec(x)
                out[P.Run("pilot", a, f, 512, seed).name] = rec(y, ap512)
        return out

    assert all(d["size"] == 256 for d in P.choose_sizes(recs((0.02, 0.022), (0.017, 0.018))).values())   # gain < 0.005
    assert all(d["size"] == 512 for d in P.choose_sizes(recs((0.02, 0.022), (0.010, 0.011))).values())   # gain >= 0.005
    assert all(d["size"] == 256 for d in P.choose_sizes(recs((0.02, 0.04), (0.012, 0.014))).values())    # spread 0.02
    assert all(d["size"] == 256 for d in P.choose_sizes(recs((0.02, 0.022), (0.001, 0.001), 0.4)).values())  # 512 failed


def test_failed_models_get_no_main_runs():
    runs = P.main_runs({"custom_cnn": None, "resnet18_imagenet_full": 256})
    assert {r.model for r in runs} == {"resnet18_imagenet_full"} and [r.seed for r in runs] == list(P.MAIN_SEEDS)
    assert all(r.size == 256 for r in runs) and P.main_runs({"custom_cnn": None}) == []


def test_sessions_split_over_runs_equal_one_session(tmp_path):
    parts, loader = _sets(tmp_path)
    runs = [P.Run("pilot", "custom_cnn", "full", N, seed) for seed in (0, 1, 2)]

    def config_for(r):
        return DagmTrainConfig(arch=r.arch, size=r.size, batch=8, epochs=2, compile=False, base_channels=8, seed=r.seed)

    def session(folder, max_runs):
        st = P.Store(folder)
        code = run_session(st, lambda: runs, config_for, SizedData(parts, loader), Logger(folder / "log.txt"),
                           max_runs=max_runs, probe_epochs=1, device=CPU, pretrained=False)
        assert code == 0
        return st

    one = session(tmp_path / "one", 0)
    session(tmp_path / "split", 1)
    two = session(tmp_path / "split", 0)                # probe, then the remaining runs
    for r in runs:
        assert P.same_curve(one.load(r)["curve"], two.load(r)["curve"]) == []
        a, b = torch.load(one.pt(r)), torch.load(two.pt(r))
        assert all(torch.equal(a["final_state"][k], b["final_state"][k]) for k in a["final_state"])
    assert "probe identical" in (tmp_path / "split" / "log.txt").read_text()
