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


# ------------------------------------------------------------------------------------------- quy tac H1-H5 (muc 7.2)
def h1_decision(d_by_n: dict, alpha: float = 0.05) -> dict:
    """H1: moi n, d_s = AUC_mlp - AUC_lightgbm (seed 0-4); t-test ghep cap MOT PHIA (H1: mean d < 0); Holm tren cac
    p-value; xac nhan neu moi n bi bac bo. t-CI hai phia chi de mo ta."""
    ns = sorted(d_by_n)
    p = [one_sided_paired_p(d_by_n[n]) for n in ns]
    rej = holm(p, alpha)
    per_n = {}
    for i, n in enumerate(ns):
        mean, lo, hi = t_ci(d_by_n[n])
        per_n[n] = {"d": list(map(float, d_by_n[n])), "mean": mean, "ci95": [lo, hi], "p_one_sided": p[i],
                    "holm_reject": rej[i]}
    return {"per_n": per_n, "confirmed": all(rej)}


def slope_summary(n_values, d) -> dict:
    """Slope OLS theo log10(n) tung seed (hang cua d) va t-CI 95% cua mean slope (k = so seed)."""
    slopes = per_seed_slopes(n_values, d)
    mean, lo, hi = t_ci(slopes)
    return {"slopes": slopes.tolist(), "mean": mean, "ci95": [lo, hi]}


def h2_decision(n_values, d, n_boot: int, rng: np.random.Generator) -> dict:
    """H2: can duoi t-CI cua mean slope d_s(n) > 0 (tham do); kem n* (trajectory bootstrap)."""
    s = slope_summary(n_values, d)
    return {**s, "confirmed_exploratory": bool(s["ci95"][0] > 0), "n_star": n_star(n_values, d, n_boot, rng),
            "n_star_per_seed": [crossing_point(n_values, row) for row in np.asarray(d, dtype=float)]}


def h3_decision(n_values, dfe_dl, dfe_gbdt) -> dict:
    """H3: (a) can tren t-CI cua mean slope dFE_DL < 0 VA (b) can tren t-CI cua mean (slope_DL - slope_GBDT) < 0.
    Chi (b) -> 'DL giam tuong doi so voi GBDT', khong bao H3 xac nhan."""
    dl, gb = slope_summary(n_values, dfe_dl), slope_summary(n_values, dfe_gbdt)
    diff = np.array(dl["slopes"]) - np.array(gb["slopes"])
    mean, lo, hi = t_ci(diff)
    a, b = dl["ci95"][1] < 0, hi < 0
    verdict = "xac_nhan_tham_do" if a and b else ("dl_giam_tuong_doi" if b else "khong_xac_nhan")
    return {"dl": dl, "gbdt": gb, "diff": {"slopes": diff.tolist(), "mean": mean, "ci95": [lo, hi]},
            "a_dl_decreases": bool(a), "b_faster_than_gbdt": bool(b), "verdict": verdict}


def h5_decision(auc_dl: dict, auc_gbdt: dict) -> dict:
    """H5: auc_m[n] = mang (k_seed, 3 pipeline). R_m,s = max - min qua pipeline; D_s = R_DL,s - R_GBDT,s;
    tai n: can duoi t-CI cua mean D_s > 0 -> MLP nhay hon; xac nhan neu dung o moi n."""
    per_n = {}
    for n in sorted(auc_dl):
        r_dl = np.ptp(np.asarray(auc_dl[n], dtype=float), axis=1)
        r_gb = np.ptp(np.asarray(auc_gbdt[n], dtype=float), axis=1)
        mean, lo, hi = t_ci(r_dl - r_gb)
        per_n[n] = {"R_dl": r_dl.tolist(), "R_gbdt": r_gb.tolist(), "D_mean": mean, "ci95": [lo, hi],
                    "dl_more_sensitive": bool(lo > 0)}
    return {"per_n": per_n, "confirmed_exploratory": all(v["dl_more_sensitive"] for v in per_n.values())}
