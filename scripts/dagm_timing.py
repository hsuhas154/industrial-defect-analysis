#!/usr/bin/env python3
"""Timing test for DAGM detection (step 1 of Phase 4-3): speed, GPU memory and repeatability, before any long run.

For each pilot model (custom CNN, ResNet-18 from ImageNet), input size (256,
512 px) and batch (64, 32): whether training fits in GPU memory, seconds per
optimizer step, validation images per second, peak memory, and whether two
identical short runs give identical numbers (the resumable sessions rely on
it). Uses the real training code on the whole training split (an epoch is at
least 100 steps, so every timed run contains exactly one validation, on a
320-image subset of the validation split). From the measurements it projects
the time of the pilot and of the main runs.

Writes experiments/logs/dagm/timing.json, which the pilot reads to fix the batch.

Usage:
    python scripts/dagm_timing.py          # about 10 to 15 minutes
"""

import _bootstrap  # noqa: F401

import json
import time
from pathlib import Path

import numpy as np
import torch

from idefect.config import load_config
from idefect.data.dagm import load_dagm
from idefect.data.dagm_cls import load_set, split_samples
from idefect.training import dagm_protocol as P
from idefect.training.dagm_session import fmt
from idefect.training.train_dagm import DagmTrainConfig, build_model, predict, train_dagm
from idefect.training.train_unet import use_all_cpu_threads

OUT = Path("experiments/logs/dagm")
N_VAL = 320
SHORT, LONG = 20, 100          # steps: two identical short runs (repeatability), one long run (speed)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    threads = use_all_cpu_threads()
    cfg = load_config("configs/neu_baseline.yaml")
    parts = split_samples(load_dagm(cfg.dagm.root, cfg.dagm.classes), "data/splits/dagm_split.json")
    full = {k: len(v) for k, v in parts.items()}
    print(f"DAGM split: train {full['train']}, val {full['val']}, test {full['test']} (test not loaded); "
          f"{threads} CPU threads", flush=True)
    rng = np.random.default_rng(0)
    sub_va = [parts["val"][i] for i in sorted(rng.choice(len(parts["val"]), N_VAL, replace=False))]
    dev = torch.device("cuda")
    results = {}
    for size in P.SIZES:
        t0 = time.perf_counter()
        tr, va = load_set(parts["train"], size), load_set(sub_va, size)
        print(f"\n--- {size} px: loaded {len(tr) + len(va)} images in {time.perf_counter() - t0:.1f} s", flush=True)
        for arch, ft in P.MODELS:
            for batch in P.BATCHES:
                key = f"{P.Run('pilot', arch, ft, size, 0).model}_{size}px_b{batch}"
                base = dict(arch=arch, finetune=ft, size=size, batch=batch, epochs=1000, seed=0)
                try:
                    runs = []
                    for steps in (SHORT, SHORT, LONG):
                        r = train_dagm(DagmTrainConfig(**base, stop_after_steps=steps), tr, va, dev, log=lambda m: None)
                        runs.append(r)
                    a, b, c = runs
                    same = P.same_curve(a["curve"], b["curve"]) == []
                    # b and c run after compilation (a pays for it); both include exactly one validation
                    s_step = (c["wall_s"] - b["wall_s"]) / (LONG - SHORT)
                    peak = max(x["peak_gpu_gb"] for x in runs)
                    results[key] = {"fits": True, "s_per_step": s_step, "peak_gpu_gb": peak, "repeatable": same,
                                    "params": a["params"]}
                    print(f"{key:<38} fits | {s_step * 1000:7.1f} ms/step | peak {peak:5.2f} GB | "
                          f"repeatable {'yes' if same else 'NO'}", flush=True)
                except torch.OutOfMemoryError:
                    results[key] = {"fits": False}
                    print(f"{key:<38} does not fit in GPU memory", flush=True)
                finally:
                    torch.cuda.empty_cache()
        # validation throughput, measured once per model at this size (batch 64 if it fits, else 32)
        for arch, ft in P.MODELS:
            model = P.Run("pilot", arch, ft, size, 0).model
            b = 64 if results.get(f"{model}_{size}px_b64", {}).get("fits") else 32
            m = build_model(DagmTrainConfig(arch=arch, finetune=ft, size=size), pretrained=False).to(dev)
            m = m.to(memory_format=torch.channels_last)
            net = torch.compile(m, dynamic=False)
            predict(net, va, dev, b)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for _ in range(3):
                predict(net, va, dev, b)
            torch.cuda.synchronize()
            ips = 3 * N_VAL / (time.perf_counter() - t1)
            for batch in P.BATCHES:
                k = f"{model}_{size}px_b{batch}"
                if results.get(k, {}).get("fits"):
                    results[k]["val_images_per_s"] = ips
            print(f"{model}_{size}px validation: {ips:.0f} images/s", flush=True)
            del net, m
            torch.cuda.empty_cache()
        del tr, va

    batch = P.choose_batch(results)
    print(f"\nbatch rule: {batch if batch else 'no batch fits every pilot configuration'}")
    proj = {}
    if batch:
        for arch, ft in P.MODELS:
            for size in P.SIZES:
                k = f"{P.Run('pilot', arch, ft, size, 0).model}_{size}px_b{batch}"
                r = results[k]
                steps = P.EPOCHS * (full["train"] // batch)
                run_s = steps * r["s_per_step"] + P.EPOCHS * full["val"] / r["val_images_per_s"]
                proj[k] = run_s
                print(f"{k:<38} one {P.EPOCHS}-epoch run: about {fmt(run_s)}")
        pilot = sum(proj.values()) * len(P.PILOT_SEEDS)
        print(f"pilot ({len(P.pilot_runs())} runs): about {fmt(pilot)}")
        for choice in ((256, 256), (256, 512), (512, 256), (512, 512)):
            sizes = dict(zip([P.Run("main", a, f, 0, 0).model for a, f in P.MODELS], choice))
            t = sum(proj[f"{m}_{s}px_b{batch}"] for m, s in sizes.items()) * len(P.MAIN_SEEDS)
            print(f"main runs if sizes are {sizes}: about {fmt(t)} (seeds 0-4; seeds 0 and 1 repeat the pilot)")
    not_rep = [k for k, r in results.items() if r.get("fits") and not r["repeatable"]]
    if not_rep:
        print(f"\nWARNING: not repeatable: {not_rep}; resumable sessions would refuse to continue")
    (OUT / "timing.json").write_text(json.dumps({"results": results, "batch": batch, "projection_s": proj,
                                                 "split_sizes": full}, indent=1))
    print(f"\nsaved {OUT / 'timing.json'}")


if __name__ == "__main__":
    main()
