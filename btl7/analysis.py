"""Thong ke kiem dinh gia thuyet (PROJECT_SPEC muc 7.2, config.json -> statistics).

Don vi lay mau lai la NGUYEN trajectory cua mot seed: mot hang d[s, :] qua moi muc n.
Ma tran d co shape (k_seeds, k_n); hang s la cung seed s o moi muc n (tap con long nhau).
Module nay khong import torch/lightgbm.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def t_ci(values, conf: float = 0.95) -> tuple[float, float, float]:
    """(mean, lo, hi) cua t-interval hai phia, df = k - 1."""
    v = np.asarray(values, dtype=float)
    mean = float(v.mean())
    half = float(stats.t.ppf(0.5 + conf / 2, df=v.size - 1) * v.std(ddof=1) / np.sqrt(v.size))
    return mean, mean - half, mean + half


def per_seed_slopes(n_values, d) -> np.ndarray:
    """OLS slope cua d[s, :] theo log10(n) cho tung seed; moi muc n co trong so bang nhau."""
    x = np.log10(np.asarray(n_values, dtype=float))
    d = np.asarray(d, dtype=float)
    return np.array([np.polyfit(x, row, 1)[0] for row in d])


def trajectory_bootstrap(d, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Lay lai co hoan lai cac HANG (trajectory seed) cua d; tra ve (n_boot, k_seeds, k_n)."""
    d = np.asarray(d, dtype=float)
    idx = rng.integers(0, d.shape[0], size=(n_boot, d.shape[0]))
    return d[idx]


def crossing_point(n_values, curve) -> float | None:
    """n tai lan doi dau DAU TIEN cua curve, noi suy tuyen tinh theo log10(n); None neu khong doi dau."""
    x = np.log10(np.asarray(n_values, dtype=float))
    y = np.asarray(curve, dtype=float)
    for i in range(len(y) - 1):
        if y[i] == 0:
            return float(10 ** x[i])
        if np.sign(y[i]) != np.sign(y[i + 1]) and y[i + 1] != 0:
            t = y[i] / (y[i] - y[i + 1])
            return float(10 ** (x[i] + t * (x[i + 1] - x[i])))
        if y[i + 1] == 0:
            return float(10 ** x[i + 1])
    return None


def n_star(n_values, d, n_boot: int, rng: np.random.Generator, max_no_cross: float = 0.10) -> dict:
    """n* tu duong mean qua seed; CI percentile 95% bang trajectory bootstrap."""
    point = crossing_point(n_values, np.asarray(d, dtype=float).mean(axis=0))
    boots = [crossing_point(n_values, b.mean(axis=0)) for b in trajectory_bootstrap(d, n_boot, rng)]
    found = np.array([b for b in boots if b is not None])
    frac_none = 1.0 - found.size / n_boot
    if point is None or frac_none > max_no_cross:
        return {"n_star": point, "ci": None, "frac_no_crossing": frac_none, "status": "khong_xac_dinh"}
    lo, hi = np.percentile(np.log10(found), [2.5, 97.5])
    return {"n_star": point, "ci": (float(10 ** lo), float(10 ** hi)), "frac_no_crossing": frac_none,
            "status": "xac_dinh"}


def one_sided_paired_p(d_values) -> float:
    """p-value mot phia cua t-test ghep cap: H0 mean(d) >= 0, H1 mean(d) < 0."""
    return float(stats.ttest_1samp(np.asarray(d_values, dtype=float), 0.0, alternative="less").pvalue)


def holm(pvalues, alpha: float = 0.05) -> list[bool]:
    """Holm step-down: sap p tang dan; bac bo p_(i) khi p_(i) <= alpha / (m - i) (i tu 0), dung o lan dau that bai."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    reject = [False] * m
    for rank, j in enumerate(np.argsort(p, kind="stable")):
        if p[j] <= alpha / (m - rank):
            reject[j] = True
        else:
            break
    return reject
