"""Train a CNN to tell normal from defective DAGM images (one model for all ten classes).

Networks come from the project registry: the custom CNN (from scratch) and the
ImageNet backbones of Phase 3 (fine-tuned; pretrained layers learn
``backbone_lr_mult`` times slower than the new head). Input: grayscale in
[0, 1]; ImageNet backbones normalize inside the model, as in Phase 3.

Recipe: AdamW (fused), cross-entropy over two classes, learning rate warmed up
linearly over the first ``warmup_frac`` of the steps and decayed linearly to
zero at the end of the budget, flips and 90-degree rotations, a fixed number of
epochs (the last partial batch of each shuffled epoch is dropped, so shapes stay
static). Execution: bfloat16 autocast, channels-last, deterministic cuDNN, and
optionally ``torch.compile`` (``compile``; off for the main runs because compiled
ResNet-18 is not reproducible across processes, see dagm_protocol.py); the
allocator is capped at what the GPU can hold, so an overflow raises instead of
spilling into system memory.

Validation after every epoch: ROC-AUC, average precision, and at threshold 0.5
the balanced error rate and the number of wrong images. The weights after the
last step are the primary model (the learning rate has decayed to zero; on
KolektorSDD the best-validation checkpoint added nothing on test); the
checkpoint with the lowest validation balanced error is kept as the secondary
model. The test set is never seen here.
"""

from __future__ import annotations

import faulthandler
import sys
import time
from dataclasses import asdict, dataclass
from typing import Callable, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from idefect.data.dagm_cls import DagmSet, augment
from idefect.evaluation import detection as D
from idefect.models.custom_cnn import count_parameters
from idefect.models.registry import build_cnn, is_transfer
from idefect.training.train_unet import cap_gpu_memory, lr_factor


@dataclass
class DagmTrainConfig:
    arch: str = "resnet18_imagenet"     # custom_cnn | resnet18_imagenet | ... (idefect.models.registry)
    finetune: str = "full"
    size: int = 256
    batch: int = 64
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    backbone_lr_mult: float = 0.1
    warmup_frac: float = 0.02
    dropout: float = 0.3
    base_channels: int = 32
    augment: bool = True
    compile: bool = True
    seed: int = 0
    stop_after_steps: int = 0           # > 0: stop early (timing and probes; the schedule keeps the full budget)
    stall_s: float = 300.0
    init: str = "imagenet"              # starting weights of a transfer backbone: imagenet | random | neu
    init_path: str = ""                 # init "neu": the Phase 3 NEU checkpoint whose backbone is loaded


INITS = ("imagenet", "random", "neu")


def load_neu_backbone(model, path: str) -> None:
    """Load every weight of a NEU-trained transfer checkpoint except its classification head.

    The checkpoint is this project's own Phase 3 file (it stores a config object, so it is unpickled in
    full); the 6-class NEU head is dropped and the new 2-class head keeps its fresh initialization.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("arch") != getattr(model, "backbone_name", None):
        raise ValueError(f"{path} holds {ck.get('arch')}, the model is {getattr(model, 'backbone_name', None)}")
    head = ("head.", "net.fc.")
    sd = {k: v for k, v in ck["state_dict"].items() if not k.startswith(head)}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected or not missing or any(not k.startswith(head) for k in missing):
        raise ValueError(f"NEU weights do not fit: missing {missing}, unexpected {unexpected}")


def build_model(cfg: DagmTrainConfig, pretrained: bool = True):
    """The network with its starting weights (``pretrained`` False: random weights, to load a checkpoint into)."""
    if cfg.init not in INITS:
        raise ValueError(f"init must be one of {INITS}")
    if cfg.init != "imagenet" and not is_transfer(cfg.arch):
        raise ValueError("init random or neu applies to transfer backbones only")
    model = build_cnn(cfg.arch, num_classes=2, in_channels=1, base_channels=cfg.base_channels, dropout=cfg.dropout,
                      finetune=cfg.finetune, pretrained=pretrained and is_transfer(cfg.arch) and cfg.init == "imagenet")
    if pretrained and cfg.init == "neu":
        load_neu_backbone(model, cfg.init_path)
    return model


def _inputs(x_u8: torch.Tensor) -> torch.Tensor:
    return (x_u8.float() / 255.0).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def predict(net, data: DagmSet, device: torch.device, batch: int = 64) -> np.ndarray:
    """Probability of 'defective' for every image (same execution as validation)."""
    net.eval()
    out = []
    for s0 in range(0, len(data), batch):
        x = data.images[s0:s0 + batch].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = net(_inputs(x))
        out.append(torch.softmax(logits.float(), 1)[:, 1].cpu())
    return torch.cat(out).numpy().astype(np.float64)


def evaluate(net, data: DagmSet, device, batch) -> Dict:
    p = predict(net, data, device, batch)
    y = data.y
    r = D.at_threshold(p, y, 0.5)
    eps = 1e-7
    loss = float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))
    return {**D.threshold_free(p, y), "ber": r["ber"], "errors": r["errors"], "fn": r["fn"], "fp": r["fp"],
            "sensitivity": r["sensitivity"], "specificity": r["specificity"], "loss": loss}


def train_dagm(cfg: DagmTrainConfig, train: DagmSet, val: DagmSet, device: torch.device | None = None,
               log: Callable[[str], None] = print, on_val: Optional[Callable[[Dict], None]] = None,
               pretrained: bool = True) -> Dict:
    device = device or torch.device("cuda")
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    rng = np.random.default_rng(cfg.seed)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    caps = [cap_gpu_memory(device)] if device.type == "cuda" else []
    model = build_model(cfg, pretrained).to(device).to(memory_format=torch.channels_last)
    groups = (model.param_groups(cfg.lr, cfg.backbone_lr_mult) if hasattr(model, "param_groups")
              else [{"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg.lr}])
    for g in groups:
        g["base_lr"] = g["lr"]
    opt = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay, fused=device.type == "cuda")
    net = torch.compile(model, dynamic=False) if cfg.compile else model
    steps_per_epoch = len(train) // cfg.batch
    steps = cfg.epochs * steps_per_epoch
    warmup = max(1, int(cfg.warmup_frac * steps))
    y_all = torch.from_numpy(train.y).long()
    curve, best, best_state = [], None, None
    loss_acc = torch.zeros((), device=device)
    n_acc, t = 0, 0
    if device.type == "cuda":
        faulthandler.dump_traceback_later(cfg.stall_s, exit=True, file=sys.stderr)
    t0 = time.perf_counter()
    stop = False
    for epoch in range(cfg.epochs):
        net.train()
        perm = rng.permutation(len(train))
        for s0 in range(0, steps_per_epoch * cfg.batch, cfg.batch):
            idx = torch.from_numpy(perm[s0:s0 + cfg.batch])
            x = train.images.index_select(0, idx).to(device, non_blocking=True)
            yb = y_all.index_select(0, idx).to(device, non_blocking=True)
            if cfg.augment:
                x = augment(x, rng)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                logits = net(_inputs(x))
            loss = F.cross_entropy(logits.float(), yb)
            f = lr_factor(t, steps, warmup)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * f
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_acc += loss.detach()
            n_acc += 1
            t += 1
            if cfg.stop_after_steps and t >= cfg.stop_after_steps:
                stop = True
                break
        m = evaluate(net, val, device, cfg.batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
            faulthandler.dump_traceback_later(cfg.stall_s, exit=True, file=sys.stderr)
            if len(caps) == 1:
                caps.append(cap_gpu_memory(device))
        point = {"epoch": epoch + 1, "step": t, "wall_s": time.perf_counter() - t0,
                 "train_loss": float(loss_acc) / max(1, n_acc), "lr": opt.param_groups[0]["lr"], **m}
        loss_acc.zero_()
        n_acc = 0
        curve.append(point)
        if best is None or m["ber"] < best["ber"]:
            best = point
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if on_val:
            on_val(point)
        if stop:
            break
    if device.type == "cuda":
        faulthandler.cancel_dump_traceback_later()
    final_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return {"config": asdict(cfg), "params": count_parameters(model), "gpu_cap_gb": caps, "curve": curve,
            "best": best, "best_state": best_state, "final_state": final_state, "steps": steps,
            "steps_run": t, "wall_s": time.perf_counter() - t0,
            "peak_gpu_gb": torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else 0.0}
