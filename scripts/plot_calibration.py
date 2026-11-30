"""Vẽ reliability diagram E10 và đối chiếu ECE; không cần chạy mô hình.

Chạy từ thư mục repo (hoặc dùng đường dẫn tuyệt đối từ thư mục khác):
    .venv/bin/python -I scripts/plot_calibration.py
Phụ thuộc: matplotlib. Các bin rỗng không được vẽ và đóng góp ECE bằng 0.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BINS = 15
ECE_ATOL = 1e-12
MODELS = {
    "tree": ("LightGBM", "#2a78d6", "o", ""),
    "dl": ("ResNet-MLP", "#1b916a", "s", "//"),
    "ensemble": ("Ensemble 0,5/0,5", "#8854a8", "^", ".."),
}


def probability(text: str) -> float | None:
    if not text.strip():
        return None
    value = float(text)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Xác suất không hợp lệ: {text!r}")
    return value


def load_and_check(calibration: Path, summary_path: Path) -> tuple[dict, dict]:
    """Kiểm tra đủ bin, tổng count và ECE trước khi tạo bất kỳ output nào."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_n = summary["clean_test_rows"]
    if type(expected_n) is not int or expected_n <= 0:
        raise ValueError("clean_test_rows phải là số nguyên dương")
    rows = {model: {} for model in MODELS}
    with calibration.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"model", "bin", "edges", "mean_p", "mean_y", "count"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV thiếu cột trong {sorted(required)}")
        for raw in reader:
            model, index, count = raw["model"], int(raw["bin"]), int(raw["count"])
            if model not in rows or index not in range(BINS) or count < 0:
                raise ValueError(f"Model/bin/count không hợp lệ: {raw}")
            if index in rows[model]:
                raise ValueError(f"Trùng bin: {model}/{index}")
            edge = float(raw["edges"])
            if not math.isclose(edge, index / BINS, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Sai cận dưới bin: {model}/{index}")
            mean_p, mean_y = probability(raw["mean_p"]), probability(raw["mean_y"])
            if count:
                if mean_p is None or mean_y is None:
                    raise ValueError(f"Bin có dữ liệu nhưng thiếu mean: {model}/{index}")
                if not edge - 1e-12 <= mean_p <= (index + 1) / BINS + 1e-12:
                    raise ValueError(f"mean_p nằm ngoài bin: {model}/{index}")
            elif mean_p is not None or mean_y is not None:
                raise ValueError(f"Bin rỗng phải để trống mean: {model}/{index}")
            rows[model][index] = {
                "bin": index, "edge": edge, "mean_p": mean_p,
                "mean_y": mean_y, "count": count,
            }
    checked = {}
    groups = {}
    for model, indexed in rows.items():
        if set(indexed) != set(range(BINS)):
            raise ValueError(f"{model}: phải có đúng {BINS} bin, từ 0 đến {BINS - 1}")
        group = [indexed[i] for i in range(BINS)]
        n = sum(row["count"] for row in group)
        if n != expected_n:
            raise ValueError(f"{model}: tổng count {n} khác clean_test_rows {expected_n}")
        ece = math.fsum(
            row["count"] / n * abs(row["mean_y"] - row["mean_p"])
            for row in group if row["count"]
        )
        reference = summary["models"][model]["ece"]
        if (type(reference) not in (float, int) or not math.isfinite(reference)
                or not 0 <= reference <= 1):
            raise ValueError(f"{model}: ECE trong summary không hợp lệ")
        if not math.isclose(ece, reference, rel_tol=0, abs_tol=ECE_ATOL):
            raise ValueError(f"{model}: ECE không khớp: CSV={ece!r}, summary={reference!r}")
        checked[model] = {
            "n": n, "nonempty_bins": sum(row["count"] > 0 for row in group),
            "ece_from_csv": ece, "ece_summary": reference,
            "absolute_difference": abs(ece - reference), "passed": True,
        }
        groups[model] = group
    audit = {
        "calibration_sha256": hashlib.sha256(calibration.read_bytes()).hexdigest(),
        "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        "bins": BINS, "clean_test_rows": expected_n, "absolute_tolerance": ECE_ATOL,
        "formula": "sum((count / N) * abs(mean_y - mean_p)); empty bins contribute 0",
        "models": checked, "passed": True,
    }
    return groups, audit


def draw(groups: dict, audit: dict, output: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#242424", "text.color": "#242424",
        "axes.titleweight": "bold", "legend.frameon": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })
    fig, (ax, counts) = plt.subplots(
        2, 1, figsize=(6.6, 8.4), gridspec_kw={"height_ratios": [3.5, 1]},
    )
    fig.subplots_adjust(left=0.13, right=0.96, top=0.885, bottom=0.16, hspace=0.32)
    fig.suptitle("Hiệu chuẩn xác suất trên clean_test", fontsize=15, fontweight="bold", y=0.978)
    n_label = f"{audit['clean_test_rows']:,}".replace(",", ".")
    fig.text(0.5, 0.926, f"{n_label} dòng · 15 bin đều trên [0, 1] · E10, seed 0", ha="center", fontsize=10)
    ax.plot([0, 1], [0, 1], "--", color="#646464", lw=1.25, label="Hiệu chuẩn lý tưởng (y = x)")
    for position, (model, (label, color, marker, hatch)) in enumerate(MODELS.items()):
        group = groups[model]
        # NaN tạo khoảng đứt tại bin rỗng, không nối bắc qua các bin đó.
        xs = [row["mean_p"] if row["count"] else math.nan for row in group]
        ys = [row["mean_y"] if row["count"] else math.nan for row in group]
        ece_label = f"{audit['models'][model]['ece_from_csv']:.6f}".replace(".", ",")
        ax.plot(xs, ys, color=color, marker=marker, markersize=5,
                markerfacecolor="white", markeredgewidth=1.1, lw=1.7,
                label=f"{label} — ECE = {ece_label}")
        width = 1 / BINS * 0.25
        centers = [(row["bin"] + 0.5) / BINS + (position - 1) * width for row in group]
        counts.bar(centers, [row["count"] for row in group], width=width,
                   color=color, edgecolor="white", linewidth=0.45, hatch=hatch, label=label)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Xác suất tín hiệu dự đoán trung bình (mean_p)",
           ylabel="Tỉ lệ tín hiệu thực trong bin (mean_y)")
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    decimal_comma = FuncFormatter(lambda x, pos: f"{x:.1f}".replace(".", ","))
    ax.xaxis.set_major_formatter(decimal_comma)
    ax.yaxis.set_major_formatter(decimal_comma)
    ax.grid(alpha=0.23, linewidth=0.6)
    ax.legend(loc="lower right", fontsize=9, labelspacing=0.8)
    counts.set(xlim=(0, 1), xlabel="Khoảng xác suất dự đoán (cận bin)", ylabel="Số dòng")
    counts.set_xticks([i / BINS for i in range(BINS + 1)])
    counts.set_xticklabels([f"{i / BINS:.2f}".replace(".", ",") for i in range(BINS + 1)],
                          rotation=45, ha="right", fontsize=8)
    counts.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{int(x):,}".replace(",", ".")))
    counts.set_axisbelow(True)
    counts.grid(axis="y", alpha=0.23, linewidth=0.6)
    # Căn hai panel theo đúng chiều rộng sau khi aspect='equal' thu gọn panel trên.
    fig.canvas.draw()
    main_box, count_box = ax.get_position(), counts.get_position()
    counts.set_position([main_box.x0, count_box.y0, main_box.width, count_box.height])
    fig.text(0.5, 0.05, "Trên đường chéo: xác suất tín hiệu bị đánh giá thấp; dưới: bị đánh giá cao.",
             ha="center", fontsize=9)
    fig.text(0.5, 0.02, "Nguồn: calibration.csv; ECE đối chiếu với summary.json. Không chạy lại mô hình.",
             ha="center", fontsize=8, color="#555555")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=ROOT / "results/error_analysis/calibration.csv")
    parser.add_argument("--summary", type=Path, default=ROOT / "results/error_analysis/summary.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/figures/fig_e10_calibration.png")
    parser.add_argument("--ece-output", type=Path, default=ROOT / "results/error_analysis/calibration_ece_check.json")
    args = parser.parse_args()
    inputs = {args.calibration.resolve(), args.summary.resolve()}
    outputs = {args.output.resolve(), args.ece_output.resolve()}
    if inputs & outputs or len(outputs) != 2:
        parser.error("Các output phải khác nhau và không được ghi đè input")
    groups, audit = load_and_check(args.calibration, args.summary)
    for model, result in audit["models"].items():
        print(f"{model}: N={result['n']}, ECE(CSV)={result['ece_from_csv']:.17g}, "
              f"ECE(summary)={result['ece_summary']:.17g}, "
              f"|Δ|={result['absolute_difference']:.3g}: PASS")
    draw(groups, audit, args.output)
    args.ece_output.parent.mkdir(parents=True, exist_ok=True)
    args.ece_output.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"PNG (200 dpi): {args.output}")
    print(f"Đối chiếu ECE: {args.ece_output}")


if __name__ == "__main__":
    main()
