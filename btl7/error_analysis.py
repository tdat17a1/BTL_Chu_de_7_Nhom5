"""Phan tich loi E10 tren du doan da dong bang (PROJECT_SPEC muc 6.2). Khong import torch/lightgbm.

Moi lua chon (mo hinh dai dien, nguong, trong so ensemble) da co dinh tren clean_val truoc khi doc preds_test
(results/frozen/e10_selection.json); module nay chi tinh thong ke mo ta tren clean_test.
"""

from __future__ import annotations

import numpy as np

from btl7.metrics import roc_auc

BTAG_THRESHOLD = 0.5            # jet*_btag cua HIGGS nhan vai gia tri roi rac {0, ~1.09, ~2.17}: > 0.5 = co b-tag


def ensemble(p_a: np.ndarray, p_b: np.ndarray, w: float = 0.5) -> np.ndarray:
    return (w * np.asarray(p_a, np.float64) + (1 - w) * np.asarray(p_b, np.float64)).astype(np.float32)


def confusion(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    yhat = (np.asarray(p) >= threshold).astype(np.int8)
    y = np.asarray(y, np.int8)
    return {"tn": int(((y == 0) & (yhat == 0)).sum()), "fp": int(((y == 0) & (yhat == 1)).sum()),
            "fn": int(((y == 1) & (yhat == 0)).sum()), "tp": int(((y == 1) & (yhat == 1)).sum())}


def disagreement_cells(y, p_tree, t_tree, p_dl, t_dl) -> np.ndarray:
    """Ma o 2x2: 0 = ca hai dung, 1 = chi tree dung, 2 = chi DL dung, 3 = ca hai sai."""
    ok_tree = (np.asarray(p_tree) >= t_tree).astype(np.int8) == y
    ok_dl = (np.asarray(p_dl) >= t_dl).astype(np.int8) == y
    return np.where(ok_tree & ok_dl, 0, np.where(ok_tree, 1, np.where(ok_dl, 2, 3)))


CELL_NAMES = ("ca_hai_dung", "chi_gbdt_dung", "chi_dl_dung", "ca_hai_sai")


def cell_profile(cells: np.ndarray, y: np.ndarray, features: dict[str, np.ndarray]) -> list[dict]:
    """Moi o 2x2: so dong, ty le tin hieu, mean / median tung dac trung."""
    out = []
    for c, name in enumerate(CELL_NAMES):
        m = cells == c
        row = {"cell": name, "rows": int(m.sum()), "signal_ratio": float(y[m].mean()) if m.any() else None}
        for f, v in features.items():
            row[f"{f}_mean"] = float(v[m].mean()) if m.any() else None
            row[f"{f}_median"] = float(np.median(v[m])) if m.any() else None
        out.append(row)
    return out


def auc_by_bins(y, preds: dict[str, np.ndarray], key: np.ndarray, edges=None, q: int = 10) -> list[dict]:
    """AUC tung mo hinh trong tung decile cua `key` (bien lay tu dac trung, khong tu du doan); bin cuoi gom max."""
    key = np.asarray(key, np.float64)
    edges = np.quantile(key, np.linspace(0, 1, q + 1)) if edges is None else np.asarray(edges, np.float64)
    idx = np.clip(np.searchsorted(edges, key, side="right") - 1, 0, len(edges) - 2)
    out = []
    for b in range(len(edges) - 1):
        m = idx == b
        row = {"bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]), "rows": int(m.sum()),
               "signal_ratio": float(y[m].mean()) if m.any() else None}
        for name, p in preds.items():
            row[f"auc_{name}"] = roc_auc(y[m], p[m]) if m.any() and 0 < y[m].mean() < 1 else None
        out.append(row)
    return out


def btag_count(btags: np.ndarray) -> np.ndarray:
    """So jet co b-tag (> BTAG_THRESHOLD) tren 4 jet; btags shape (rows, 4)."""
    return (np.asarray(btags) > BTAG_THRESHOLD).sum(axis=1)


def confident_errors(y, p, threshold: float, top_frac: float = 0.01) -> np.ndarray:
    """Chi so (trong mang) cua cac du doan SAI co |p - nguong| lon nhat: top_frac so dong sai."""
    wrong = np.flatnonzero((np.asarray(p) >= threshold).astype(np.int8) != y)
    k = max(1, int(round(top_frac * wrong.size))) if wrong.size else 0
    conf = np.abs(np.asarray(p, np.float64)[wrong] - threshold)
    return wrong[np.argsort(-conf, kind="stable")[:k]]


def paired_bootstrap_auc(y, p_a, p_b, n_boot: int, rng: np.random.Generator) -> dict:
    """AUC(a) - AUC(b) voi CUNG chi so dong moi lan lay lai (PROJECT_SPEC muc 7.2: test_row_ci)."""
    y = np.asarray(y)
    point = roc_auc(y, p_a) - roc_auc(y, p_b)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, y.size, y.size)
        diffs.append(roc_auc(y[i], p_a[i]) - roc_auc(y[i], p_b[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(point), "ci95": [float(lo), float(hi)], "n_boot": n_boot}
