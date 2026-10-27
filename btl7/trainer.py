"""Vong huan luyen DL (configs/models/{mlp,resnet_mlp}.json -> training; config.json -> determinism).

Early stopping va checkpoint theo AUC tren clean_val. Chi module DL duoc import torch (PROJECT_SPEC muc 14).
"""

from __future__ import annotations

import math
import os
import time

import numpy as np
import torch
from torch import nn

from btl7.metrics import log_loss, roc_auc
from btl7.models_dl import build_model, count_params
from btl7.models_ml import FittedModel

PREDICT_BATCH = 65536


def rule_value(rules: list[dict], n: int, key: str):
    """Quy tac theo n: muc dau tien co n <= n_max (n_max = null la muc cuoi)."""
    for r in rules:
        if r["n_max"] is None or n <= r["n_max"]:
            return r[key]
    raise ValueError(f"Khong co quy tac {key} cho n={n}")


def pick_device(preference: list[str]) -> torch.device:
    for name in preference:
        if name == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if name == "mps" and torch.backends.mps.is_available():
            return torch.device("mps")
        if name == "cpu":
            return torch.device("cpu")
    return torch.device("cpu")


def seed_torch(seed: int, device: torch.device, threads: int) -> dict:
    """Dat seed va che do tat dinh theo config.json -> determinism; tra ve cac co da dat."""
    if device.type == "cuda":                                        # kiem TRUOC moi lenh seed/CUDA (review R8-L1)
        from btl7.config import load_project_config
        want = load_project_config()["determinism"]["torch_cuda"]["CUBLAS_WORKSPACE_CONFIG"]
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != want:
            raise RuntimeError(f"CUDA can CUBLAS_WORKSPACE_CONFIG={want} (config.json -> determinism.torch_cuda), "
                               f"dang la {os.environ.get('CUBLAS_WORKSPACE_CONFIG')!r}")
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    flags = {}
    if device.type == "mps":
        torch.mps.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    elif device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        torch.use_deterministic_algorithms(True)
        flags = {"cudnn_deterministic": True, "cudnn_benchmark": False,
                 "CUBLAS_WORKSPACE_CONFIG": os.environ["CUBLAS_WORKSPACE_CONFIG"], "gpu": torch.cuda.get_device_name()}
    else:
        torch.use_deterministic_algorithms(True)
    return {"torch_seed": seed, "device": device.type, "num_threads": threads,
            "use_deterministic_algorithms": True, "warn_only": device.type == "mps", **flags}


def synchronize(device: torch.device) -> None:
    """Cho GPU chay xong truoc khi doc dong ho (benchmark.mps_sync)."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def make_optimizer(params, name: str, lr: float, weight_decay: float, fixed: dict):
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr, betas=tuple(fixed["betas"]), eps=fixed["eps"], weight_decay=weight_decay)
    if name == "Adam":
        return torch.optim.Adam(params, lr=lr, betas=tuple(fixed["betas"]), eps=fixed["eps"], weight_decay=weight_decay)
    if name == "SGD":
        return torch.optim.SGD(params, lr=lr, momentum=fixed.get("momentum", 0.0), weight_decay=weight_decay)
    if name == "RMSprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"optimizer khong hop le: {name}")


def lr_at(step: int, total: int, warmup: int, base_lr: float, min_ratio: float, kind: str) -> float:
    """Gia tri LR tai buoc `step` (0-index). warmup_cosine: tuyen tinh tu base*min_ratio len base, roi cosine ve base*min_ratio."""
    lo = base_lr * min_ratio
    if kind == "constant":
        return base_lr
    if kind == "warmup_cosine" and step < warmup:
        return lo + (base_lr - lo) * step / max(1, warmup)
    start = warmup if kind == "warmup_cosine" else 0
    frac = min(1.0, (step - start) / max(1, total - start))
    return lo + 0.5 * (base_lr - lo) * (1 + math.cos(math.pi * frac))


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), PREDICT_BATCH):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + PREDICT_BATCH])).to(device)
        out.append(torch.sigmoid(model(xb)).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32) if out else np.empty(0, np.float32)


def train_dl(name: str, hp: dict, fixed: dict, training: dict, X: np.ndarray, y: np.ndarray, X_val: np.ndarray,
             y_val: np.ndarray, seed: int, n: int, device: torch.device, threads: int = 8,
             instrumentation: tuple = ()) -> FittedModel:
    det = seed_torch(seed, device, threads)
    model = build_model(name, X.shape[1], hp, fixed).to(device)
    batch = rule_value(training["batch_size_rule"], n, "batch_size")
    max_epochs = rule_value(training["max_epochs_rule"], n, "max_epochs")
    patience = rule_value(training["patience_rule"], n, "patience")
    early_stopping = training.get("early_stopping_enabled", True)
    steps_per_epoch = math.ceil(len(X) / batch)
    total_steps = max_epochs * steps_per_epoch
    warmup = int(fixed.get("warmup_epochs", 0) * steps_per_epoch)
    opt = make_optimizer(model.parameters(), fixed["optimizer"], hp["lr"], hp["weight_decay"], fixed)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt, yt = torch.from_numpy(np.ascontiguousarray(X)), torch.from_numpy(np.asarray(y, dtype=np.float32))
    gen = torch.Generator().manual_seed(seed)
    linears = [(i, m) for i, m in enumerate(m for m in model.modules() if isinstance(m, nn.Linear))]

    best = {"auc": -1.0, "epoch": 0, "state": None}
    log, grad_log, step, bad_epochs = [], [], 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        t0, loss_sum, grad_sum = time.perf_counter(), 0.0, np.zeros(len(linears))
        for idx in torch.randperm(len(Xt), generator=gen).split(batch):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, warmup, hp["lr"], fixed["lr_min_ratio"], fixed["scheduler"])
            xb, yb = Xt[idx].to(device), yt[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            if "grad_norm_per_layer" in instrumentation:
                grad_sum += np.array([float(m.weight.grad.norm()) for _, m in linears])
            opt.step()
            loss_sum += loss.detach().item() * len(idx)
            step += 1
        p_val = predict(model, X_val, device)
        val_auc, val_ll = roc_auc(y_val, p_val), log_loss(y_val, p_val)
        log.append({"epoch": epoch, "lr_end": opt.param_groups[0]["lr"], "train_loss": loss_sum / len(Xt),
                    "clean_val_auc": val_auc, "clean_val_log_loss": val_ll, "seconds": time.perf_counter() - t0})
        if "grad_norm_per_layer" in instrumentation:
            grad_log.append({"epoch": epoch, **{f"linear_{i}": v / steps_per_epoch for (i, _), v in zip(linears, grad_sum)}})
        if val_auc > best["auc"]:                           # chi cai thien nghiem ngat -> hoa giu epoch som hon
            best = {"auc": val_auc, "epoch": epoch, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            bad_epochs = 0
        else:
            bad_epochs += 1
        if early_stopping and bad_epochs >= patience:
            break
    if early_stopping:
        model.load_state_dict(best["state"])
        chosen = best["epoch"]
    else:
        chosen = log[-1]["epoch"]                            # tat early stopping: lay epoch cuoi
    synchronize(device)

    def save(d):
        torch.save(model.state_dict(), d / "model.pt")
        return ["model.pt"]

    info = {"best_epoch": chosen, "epochs_run": len(log), "early_stopping_enabled": early_stopping,
            "checkpoint_rule": "best_clean_val_auc" if early_stopping else "last_epoch", "max_epochs": max_epochs, "patience": patience,
            "batch_size": batch, "n_params": count_params(model), "determinism": det, "train_log": log,
            "grad_norms": grad_log, "effective_hp": hp, "optimizer": fixed["optimizer"], "scheduler": fixed["scheduler"]}
    fm = FittedModel(lambda Z: predict(model, Z, device), info, save)
    fm.model = model
    return fm
