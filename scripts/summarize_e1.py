"""Bang pilot E1 (thoi gian, RAM) tu results/runs/E1/*/metrics.json -> results/tables/e1_pilot.csv.

Chi doc artifact da chay; khong uoc luong. Moi dong = mot run (HP mac dinh, seed 0, host local_m2).
"""

import csv
import json
import statistics

from btl7.config import ROOT

COLUMNS = ["model", "n", "fit_seconds_median", "fit_seconds_min", "fit_seconds_max", "predict_seconds_per_100k",
           "predict_seconds_per_100k_iqr", "load_seconds", "preprocess_seconds", "peak_rss_gb", "peak_mps_driver_gb",
           "best_epoch_or_iteration", "epochs_run", "max_epochs", "n_params_or_trees", "clean_val_roc_auc",
           "clean_test_roc_auc", "test_original_roc_auc", "host", "config_hash"]


def main() -> None:
    rows = []
    for f in sorted((ROOT / "results" / "runs" / "E1").glob("*/all/*/default/n*/seed0/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        c, info = m["cost"], m["model_info"]
        fs = c["fit_seconds"]
        rows.append({
            "model": f.parts[-7], "n": int(f.parts[-3][1:]),
            "fit_seconds_median": statistics.median(fs), "fit_seconds_min": min(fs), "fit_seconds_max": max(fs),
            "predict_seconds_per_100k": c["predict_seconds_per_100k"],
            "predict_seconds_per_100k_iqr": c["predict_seconds_per_100k_iqr"],
            "load_seconds": c["load_seconds"], "preprocess_seconds": c["preprocess_seconds"],
            "peak_rss_gb": c["peak_rss_gb"], "peak_mps_driver_gb": c["peak_mps_driver_gb"],
            "best_epoch_or_iteration": m["selection"]["best_epoch_or_iteration"],
            "epochs_run": info.get("epochs_run"), "max_epochs": info.get("max_epochs"),
            "n_params_or_trees": info.get("n_params", info.get("n_trees")),
            **{f"{s}_roc_auc": m["eval_sets"][s]["metrics"]["roc_auc"] for s in ("clean_val", "clean_test",
                                                                                  "test_original")},
            "host": m["host"], "config_hash": m["config_hash"],
        })
    rows.sort(key=lambda r: (r["model"], r["n"]))
    out = ROOT / "results" / "tables" / "e1_pilot.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"Da ghi {len(rows)} dong vao {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
