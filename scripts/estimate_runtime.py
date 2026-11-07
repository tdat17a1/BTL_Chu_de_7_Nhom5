"""Uoc tinh thoi gian may tren M2 cho cac run con lai (E3-E8, khong tuy chon) theo configs/run_matrix.csv.

Dung: python -I scripts/estimate_runtime.py   -> results/tables/runtime_estimate.csv + runtime_estimate_summary.json
DAY LA UOC TINH, khong phai so do. Dau vao (deu trong repo):
- T_mac_dinh(model, n) tren M2: E0 (manifest, n = 1k / 10k, wall giay ca run) va E1 (results/tables/e1_pilot.csv,
  n = 100k / 1M / 3M: fit median; DL them giay/epoch = fit / epochs_run); noi suy log-log, ngoai suy bang doan gan nhat.
- He so HP tuned / mac dinh do tren Colab (E2, cung anchor): ML = fit(trial tot nhat) / fit(trial 0);
  DL = giay/epoch(trial tot nhat) / giay/epoch(trial 0); so epoch = min(max_epochs(n), epochs_run cua trial tot nhat
  o anchor), early_stopping_off = max_epochs(n).
- MLP o anchor lon: giay/epoch tuned do truc tiep tren M2 (results/env/bench_epoch_mlp_n1000000_local_m2.json),
  doi sang n khac theo ty le giay/epoch mac dinh E1; bao o min / median / max cac lan do.
Gia dinh (ghi vao summary): +15 giay/run (nap du lieu, du doan, ghi artifact); logreg n >= 100k khong co so do M2 ->
dung fit tuned do tren Colab; E6 (doi depth/width) dung he so cua ResNet-MLP tuned anchor nho; E9 (ridge probe) bo qua.
"""

import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict

from btl7.config import ROOT, load_all_model_configs, load_project_config
from btl7.trainer import rule_value
from btl7.tuning import anchor_for

OVERHEAD_S = 15.0
DL = ("mlp", "resnet_mlp")


def _interp(points: dict[float, float], n: float) -> float:
    p = sorted(points.items())
    xs, ys = [math.log(a) for a, _ in p], [math.log(b) for _, b in p]
    x = math.log(n)
    i = max(0, min(len(p) - 2, sum(1 for v in xs if v <= x) - 1))
    t = (x - xs[i]) / (xs[i + 1] - xs[i])
    return math.exp(ys[i] + t * (ys[i + 1] - ys[i]))


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def default_times() -> tuple[dict, dict]:
    """(wall/fit giay theo (model) -> {n: s}, giay/epoch DL theo model -> {n: s}) tren M2."""
    fit, per_epoch = defaultdict(dict), defaultdict(dict)
    with open(ROOT / "results" / "manifest.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n = int(r["run_id"].split("/")[5][1:])
            if r["experiment"] == "E0" and r["status"] == "ok" and r["host"] == "local_m2" and n not in fit[r["model"]]:
                fit[r["model"]][n] = float(r["seconds"])
    with open(ROOT / "results" / "tables" / "e1_pilot.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n, s = int(r["n"]), float(r["fit_seconds_median"])
            fit[r["model"]][n] = s
            if r["model"] in DL:
                per_epoch[r["model"]][n] = s / int(r["epochs_run"])
    return fit, per_epoch


def tuned_ratios() -> dict:
    """{(model, anchor): {ratio, epochs, fit_tuned}} tu E2 (Colab), chi F_all."""
    out = {}
    for model in ("logreg", "random_forest", "lightgbm", *DL):
        for path in sorted((ROOT / "results" / "tuning" / model / "all").glob("n*.json")):
            s = _json(path)
            best = _json(ROOT / "results" / "runs" / s["best"]["run_id"] / "metrics.json")
            first = _json(ROOT / "results" / "runs" / s["trials"][0]["run_id"] / "metrics.json")
            fb, f0 = best["cost"]["fit_seconds_median"], first["cost"]["fit_seconds_median"]
            if model in DL:
                ratio = (fb / best["model_info"]["epochs_run"]) / (f0 / first["model_info"]["epochs_run"])
                epochs = best["model_info"]["epochs_run"]
            else:
                ratio, epochs = fb / max(f0, 0.5), None
            out[(model, s["anchor"])] = {"ratio": ratio, "epochs": epochs, "fit_tuned": fb}
    return out


def seconds_per_run(row: dict, models: dict, fit: dict, per_epoch: dict, tuned: dict, bench_s: float) -> float:
    model, n = row["model"], int(row["n"])
    if row["experiment"] == "E6":
        model = "resnet_mlp"
    anchor = anchor_for(n, models[model])
    t = tuned[(model, anchor)]
    if model in DL and n >= 100_000:
        maxep = rule_value(models[model]["training"]["max_epochs_rule"], n, "max_epochs")
        epochs = maxep if row["variant"] == "early_stopping_off" else min(maxep, t["epochs"])
        if model == "mlp" and anchor == 1_000_000:
            s_epoch = bench_s * _interp(per_epoch[model], n) / _interp(per_epoch[model], 1_000_000)
        else:
            s_epoch = _interp(per_epoch[model], n) * t["ratio"]
        return s_epoch * epochs + OVERHEAD_S
    if model == "logreg" and n >= 100_000:
        return t["fit_tuned"] + OVERHEAD_S
    return _interp(fit[model], n) * t["ratio"] + OVERHEAD_S


def main() -> int:
    project, models = load_project_config(), load_all_model_configs()
    fit, per_epoch = default_times()
    tuned = tuned_ratios()
    bench_path = ROOT / project["paths"]["env_dir"] / "bench_epoch_mlp_n1000000_local_m2.json"
    bench = [r["seconds_per_epoch"] for r in _json(bench_path)["runs"]]
    levels = {"min": min(bench), "median": statistics.median(bench), "max": max(bench)}
    with open(ROOT / "configs" / "run_matrix.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["experiment"] in ("E3", "E4", "E5", "E6", "E7", "E8") and r["optional"] != "True"]
    cells, totals = defaultdict(lambda: Counter()), {}
    for level, b in levels.items():
        per_exp = Counter()
        for r in rows:
            s = seconds_per_run(r, models, fit, per_epoch, tuned, b)
            per_exp[r["experiment"]] += s
            cells[(r["experiment"], r["model"], int(r["n"]))][level] += s
            if level == "median":
                cells[(r["experiment"], r["model"], int(r["n"]))]["runs"] += 1
        totals[level] = {"hours": round(sum(per_exp.values()) / 3600, 1),
                         "by_experiment_hours": {k: round(v / 3600, 1) for k, v in sorted(per_exp.items())}}
    out_csv = ROOT / "results" / "tables" / "runtime_estimate.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "model", "n", "runs", "hours_min", "hours_median", "hours_max"])
        for (e, m, n), c in sorted(cells.items()):
            w.writerow([e, m, n, c["runs"], *(round(c[k] / 3600, 2) for k in ("min", "median", "max"))])
    summary = {"runs": len(rows), "bench_seconds_per_epoch_mlp_1M": bench, "levels": levels, "totals": totals,
               "assumptions": {"overhead_seconds_per_run": OVERHEAD_S,
                               "logreg_n_ge_100k": "fit tuned do tren Colab (khong co so do M2)",
                               "E6": "he so ResNet-MLP tuned anchor nho; bo qua thay doi depth/width",
                               "E9": "bo qua (ridge probe re)", "source": __doc__.strip().splitlines()[0]},
               "ratios_tuned_over_default_colab": {f"{m}/n{a}": round(v["ratio"], 3) for (m, a), v in tuned.items()}}
    (ROOT / "results" / "tables" / "runtime_estimate_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("runs", "bench_seconds_per_epoch_mlp_1M", "totals")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
