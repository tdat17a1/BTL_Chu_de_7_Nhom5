"""Metric theo dinh nghia da khoa (PROJECT_SPEC muc 7.1, config.json -> metric_definitions).

Module nay khong import torch/lightgbm.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

PROB_CLIP = 1e-7
ECE_BINS = 15


def _as_arrays(y, p):
    y = np.asarray(y).astype(np.int64)
    p = np.asarray(p, dtype=np.float64)
    if y.shape != p.shape:
        raise ValueError(f"y {y.shape} va p {p.shape} khac shape")
    return y, p


def roc_auc(y, p) -> float:
    """Gia tri hoa xu ly bang hang trung binh (sklearn)."""
    y, p = _as_arrays(y, p)
    return float(roc_auc_score(y, p))


def log_loss(y, p) -> float:
    y, p = _as_arrays(y, p)
    p = np.clip(p, PROB_CLIP, 1 - PROB_CLIP)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p) -> float:
    y, p = _as_arrays(y, p)
    return float(np.mean((p - y) ** 2))


def _bin_index(p: np.ndarray, bins: int) -> np.ndarray:
    """Bin k = [k/B, (k+1)/B); bin cuoi gom ca 1.0."""
    return np.minimum((p * bins).astype(np.int64), bins - 1)


def ece(y, p, bins: int = ECE_BINS) -> float:
    """sum_k |B_k|/N * |mean(y in B_k) - mean(p in B_k)|, xac suat lop duong chua hieu chinh."""
    y, p = _as_arrays(y, p)
    idx = _bin_index(p, bins)
    count = np.bincount(idx, minlength=bins)
    sum_y = np.bincount(idx, weights=y, minlength=bins)
    sum_p = np.bincount(idx, weights=p, minlength=bins)
    nz = count > 0
    return float(np.sum(np.abs(sum_y[nz] - sum_p[nz])) / y.size)


def calibration_curve(y, p, bins: int = ECE_BINS) -> dict:
    """Cung bin voi ECE; tra ve mean(p), mean(y), so mau moi bin (bin rong -> NaN)."""
    y, p = _as_arrays(y, p)
    idx = _bin_index(p, bins)
    count = np.bincount(idx, minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_p = np.bincount(idx, weights=p, minlength=bins) / count
        mean_y = np.bincount(idx, weights=y, minlength=bins) / count
    return {"edges": np.linspace(0, 1, bins + 1).tolist(), "mean_p": mean_p.tolist(), "mean_y": mean_y.tolist(),
            "count": count.tolist()}


def accuracy_at(y, p, threshold: float) -> float:
    """y_hat = 1 neu p >= t."""
    y, p = _as_arrays(y, p)
    return float(np.mean((p >= threshold).astype(np.int64) == y))


def choose_threshold(y, p) -> tuple[float, float]:
    """Nguong toi da accuracy; ung vien = moi gia tri du doan duy nhat; hoa -> gan 0.5 nhat, roi nho hon.

    Tra ve (nguong, accuracy). Tinh O(N log N): voi t = u_k, du doan duong la moi p >= u_k.
    """
    y, p = _as_arrays(y, p)
    u, inverse = np.unique(p, return_inverse=True)            # u tang dan
    pos = np.bincount(inverse, weights=y, minlength=u.size)    # so nhan 1 tai moi gia tri
    tot = np.bincount(inverse, minlength=u.size)
    pos_ge = np.cumsum(pos[::-1])[::-1]                         # so nhan 1 co p >= u_k
    neg_lt = np.cumsum(tot - pos) - (tot - pos)                 # so nhan 0 co p < u_k
    acc = (pos_ge + neg_lt) / y.size
    best = acc.max()
    cand = np.flatnonzero(np.isclose(acc, best, rtol=0, atol=1e-12))
    dist = np.abs(u[cand] - 0.5)
    pick = cand[np.lexsort((u[cand], dist))[0]]                 # khoang cach toi 0.5 truoc, roi gia tri nho hon
    return float(u[pick]), float(acc[pick])


def eval_metrics(y, p, threshold: float) -> dict:
    """Bo metric cua mot eval set theo artifacts.metrics_schema."""
    return {
        "roc_auc": roc_auc(y, p),
        "log_loss": log_loss(y, p),
        "brier": brier(y, p),
        "ece": ece(y, p),
        "accuracy_at_threshold": accuracy_at(y, p, threshold),
        "accuracy_at_0.5": accuracy_at(y, p, 0.5),
    }
