"""Hinh cho bao cao tu results/analysis[_partial] (PNG 200 dpi, results/figures/ hoac results/figures_partial/).

Dung: python -I scripts/make_figures.py [--partial]
Mau theo thu tu co dinh, gan theo MO HINH (khong theo thu hang): LightGBM, MLP, ResNet-MLP, RF, LR = 5 slot dau cua
bang mau categorical (da kiem CVD / normal-vision; 3 mau nhat < 3:1 nen moi duong co marker rieng + nhan cuoi duong,
va bao cao co bang so). Chu dung mau muc trung tinh, khong dung mau series. Mot truc y moi hinh.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from btl7.config import ROOT  # noqa: E402

COLOR = {"lightgbm": "#2a78d6", "mlp": "#eb6834", "resnet_mlp": "#1baf7a", "random_forest": "#eda100",
         "logreg": "#e87ba4"}
MARKER = {"lightgbm": "o", "mlp": "s", "resnet_mlp": "D", "random_forest": "^", "logreg": "v"}
LABEL = {"lightgbm": "LightGBM", "mlp": "MLP", "resnet_mlp": "ResNet-MLP", "random_forest": "Random Forest",
         "logreg": "Logistic Regression"}
INK, INK2, GRID, SURFACE = "#262624", "#62615a", "#e4e3dd", "#fcfcfb"


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 1.5, "lines.markersize": 5,
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    return None if x in ("", None, "None") else float(x)


def fmt_n(n: float) -> str:
    return f"{n / 1e6:g}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


def log_x(ax, ns):
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([fmt_n(n) for n in ns])
    ax.minorticks_off()


def end_labels(ax, ends: dict):
    """Nhan truc tiep o cuoi duong, day nhe de khong de len nhau."""
    items = sorted(ends.items(), key=lambda kv: kv[1][1])
    lo, hi = ax.get_ylim()
    gap, last = (hi - lo) * 0.045, None
    for model, (x, y) in items:
        y_txt = y if last is None or y - last >= gap else last + gap
        ax.annotate(LABEL[model], (x, y), xytext=(8, (y_txt - y) / (hi - lo) * ax.bbox.height * 0.75),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
        last = y_txt


def fig_learning_curve(summary: list[dict], out: Path):
    rows = [r for r in summary if r["experiment"] == "E3"]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ends, ns_all = {}, set()
    for model in COLOR:
        rs = sorted((r for r in rows if r["model"] == model), key=lambda r: int(r["n"]))
        if not rs:
            continue
        n = np.array([int(r["n"]) for r in rs])
        m = np.array([float(r["mean"]) for r in rs])
        lo = np.array([fnum(r["ci_lo"]) if fnum(r["ci_lo"]) is not None else v for r, v in zip(rs, m)])
        hi = np.array([fnum(r["ci_hi"]) if fnum(r["ci_hi"]) is not None else v for r, v in zip(rs, m)])
        ax.fill_between(n, lo, hi, color=COLOR[model], alpha=0.15, linewidth=0)
        ax.plot(n, m, color=COLOR[model], marker=MARKER[model], label=LABEL[model])
        ends[model] = (n[-1], m[-1])
        ns_all |= set(n.tolist())
    log_x(ax, sorted(ns_all))
    ax.set_xlabel("Kích thước tập huấn luyện n (thang log)")
    ax.set_ylabel("ROC-AUC trên clean_test")
    ax.set_title("Learning curve trên F_all (trung bình qua seed, dải = t-CI 95%)", loc="left")
    ax.set_xlim(min(ns_all) / 1.3, max(ns_all) * 4.5)
    end_labels(ax, ends)
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(out / "fig_q1_learning_curve.png")
    plt.close(fig)
    return "fig_q1_learning_curve.png"


def fig_delta(hyp: dict, out: Path):
    h2 = hyp.get("H2", {})
    if "slopes" not in h2:
        return None
    runs = read_csv(out.parent / ("analysis_partial" if "partial" in out.name else "analysis") / "runs_long.csv")
    auc = defaultdict(dict)
    for r in runs:
        if r["experiment"] == "E3":
            auc[(r["model"], int(r["n"]))][int(r["seed"])] = float(r["clean_test_roc_auc"])
    ns = h2["n_values"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.axhline(0, color=INK2, linewidth=0.8)
    for model, key in (("mlp", "H2"), ("resnet_mlp", "H2_resnet_mlp_phu")):
        if "n_values" not in hyp.get(key, {}):
            continue
        d = np.array([[auc[(model, n)][s] - auc[("lightgbm", n)][s] for n in ns] for s in (0, 1, 2)])
        for row in d:
            ax.plot(ns, row, color=COLOR[model], linewidth=0.6, alpha=0.45)
        ax.plot(ns, d.mean(axis=0), color=COLOR[model], marker=MARKER[model],
                label=f"{LABEL[model]} − LightGBM (mean seed 0–2; mảnh: từng seed)")
    star = h2["n_star"]
    if star.get("n_star"):
        ax.axvline(star["n_star"], color=INK2, linestyle=":", linewidth=1)
        ci = f"\nCI 95% [{fmt_n(star['ci'][0])}; {fmt_n(star['ci'][1])}]" if star.get("ci") else "\n(không xác định CI)"
        lo_y, hi_y = ax.get_ylim()
        ax.annotate(f"n* (MLP) ≈ {fmt_n(star['n_star'])}{ci}", (star["n_star"], lo_y + 0.4 * (hi_y - lo_y)),
                    xytext=(6, 0), textcoords="offset points", fontsize=8, color=INK2, ha="left", va="center")
    log_x(ax, ns)
    ax.set_xlabel("n (thang log)")
    ax.set_ylabel("ΔAUC clean_test")
    ax.set_title("Chênh lệch DL − GBDT theo n (H2)", loc="left")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(out / "fig_q1_delta_auc.png")
    plt.close(fig)
    return "fig_q1_delta_auc.png"


def fig_cost(summary: list[dict], out: Path):
    rows = [r for r in summary if r["experiment"] == "E3" and r["hosts"] == "local_m2"]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ns_all = set()
    for model in COLOR:
        rs = sorted((r for r in rows if r["model"] == model), key=lambda r: int(r["n"]))
        if rs:
            n = [int(r["n"]) for r in rs]
            ax.plot(n, [float(r["fit_seconds_median"]) for r in rs], color=COLOR[model], marker=MARKER[model],
                    label=LABEL[model])
            ns_all |= set(n)
    log_x(ax, sorted(ns_all))
    ax.set_yscale("log")
    ax.set_xlabel("n (thang log)")
    ax.set_ylabel("Thời gian fit (giây, median qua seed, thang log)")
    ax.set_title("Chi phí huấn luyện trên M2 (HP tuned)", loc="left")
    ax.legend(fontsize=8)
    fig.savefig(out / "fig_q1_cost.png")
    plt.close(fig)
    return "fig_q1_cost.png"


def fig_dfe(hyp: dict, out: Path):
    h3 = hyp.get("H3", {})
    if "dl" not in h3:
        return None
    runs = read_csv(out.parent / ("analysis_partial" if "partial" in out.name else "analysis") / "runs_long.csv")
    auc = defaultdict(dict)
    for r in runs:
        if r["experiment"] in ("E3", "E4") and r["variant"] == "tuned":       # khong lan E4s (R12-L1)
            auc[(r["experiment"], r["model"], r["feature_set"], int(r["n"]))][int(r["seed"])] = float(r["clean_test_roc_auc"])
    ns = [10000, 100000, 1000000]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for model in ("lightgbm", "mlp"):
        d = np.array([[auc[("E3", model, "all", n)][s] - auc[("E4", model, "low", n)][s] for n in ns] for s in (0, 1, 2)])
        m, sd = d.mean(axis=0), d.std(axis=0, ddof=1)
        ax.errorbar(ns, m, yerr=4.303 * sd / np.sqrt(3), color=COLOR[model], marker=MARKER[model], capsize=3,
                    label=LABEL[model])
    log_x(ax, ns)
    ax.set_xlabel("n (thang log)")
    ax.set_ylabel("ΔFE = AUC(F_all) − AUC(F_low)")
    verdict = {"xac_nhan_tham_do": "xác nhận (thăm dò)"}.get(h3["verdict"], h3["verdict"].replace("_", " "))
    ax.set_title(f"Lợi ích của đặc trưng high-level theo n (H3: {verdict})", loc="left")
    ax.legend(fontsize=8)
    fig.savefig(out / "fig_q2_dfe.png")
    plt.close(fig)
    return "fig_q2_dfe.png"


def fig_paired_bars(rows: list[dict], key: str, label_of, title: str, xlabel: str, fname: str, out: Path,
                    color: str):
    items = []
    for r in rows:
        p = json.loads(r[key])
        if p.get("mean") is not None:
            items.append((label_of(r), p["mean"], p.get("ci_lo"), p.get("ci_hi")))
    if not items:
        return None
    items.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(6.4, 0.28 * len(items) + 1.2))
    y = np.arange(len(items))
    ax.axvline(0, color=INK2, linewidth=0.8)
    for i, (_, m, lo, hi) in enumerate(items):
        if lo is not None:
            ax.plot([lo, hi], [i, i], color=color, linewidth=1.5)
        ax.plot(m, i, marker="o", color=color)
    ax.set_yticks(y)
    ax.set_yticklabels([t[0] for t in items], fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    fig.savefig(out / fname)
    plt.close(fig)
    return fname


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    src = ROOT / "results" / ("analysis_partial" if args.partial else "analysis")
    out = ROOT / "results" / ("figures_partial" if args.partial else "figures")
    out.mkdir(parents=True, exist_ok=True)
    style()
    summary = read_csv(src / "e3_summary.csv") + read_csv(src / "e4_summary.csv")
    hyp = json.loads((src / "hypotheses.json").read_text(encoding="utf-8"))["hypotheses"]
    made = [fig_learning_curve(summary, out), fig_delta(hyp, out), fig_cost(summary, out), fig_dfe(hyp, out)]
    made.append(fig_paired_bars(read_csv(src / "e5_summary.csv"), "paired_minus_baseline", lambda r: r["variant"],
                                "Ablation MLP (E5, n = 100k): AUC biến thể − baseline", "ΔAUC clean_test (t-CI 95%)",
                                "fig_e5_ablation.png", out, COLOR["mlp"]))
    made.append(fig_paired_bars(read_csv(src / "e8_summary.csv"), "paired_all_minus_loo",
                                lambda r: f"{LABEL[r['model']]}: bỏ {r['feature_set'].split(':')[1]}",
                                "Bỏ từng đặc trưng high-level (E8, n = 100k)", "AUC(F_all) − AUC(bỏ đặc trưng)",
                                "fig_e8_loo.png", out, INK2))
    print("Da ve:", [m for m in made if m])
    return 0


if __name__ == "__main__":
    sys.exit(main())
