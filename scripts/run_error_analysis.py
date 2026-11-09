"""Phan tich loi E10 tren du doan da dong bang (PROJECT_SPEC muc 6.2).

Dung: python -I scripts/run_error_analysis.py [--results DIR]
       python -I scripts/run_error_analysis.py --dev MANIFEST OUT_DIR   (thu tren manifest bat ky; khong chinh thuc)
Cong (chinh thuc): code sach (git_dirty = False; review R12-M4); results/frozen/e10_selection.json phai nam
trong HEAD va trung noi dung voi HEAD (da commit TRUOC khi doc preds_test); sha256 preds.npz phai khop manifest.
summary.json ghi commit code phan tich. Khong huan luyen lai, khong lua chon nao o day.
Tinh tren clean_test (test_original bao kem AUC): AUC, accuracy@nguong, confusion, ECE + calibration (15 bin) cho
GBDT, DL, ensemble; bang bat dong 2x2 + phan bo dac trung tung o; AUC theo decile m_bb, m_wwbb, jet1_pt va theo
so jet co b-tag; loi tu tin cao (1% loi xa nguong nhat); bootstrap ghep cap theo dong AUC(DL) - AUC(GBDT).
Ghi <out>/summary.json, cells.csv, auc_by_*.csv, calibration.csv, confident_errors.csv (out = results/error_analysis).
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from btl7.config import ROOT, load_project_config
from btl7.data import load_processed, sha256_file
from btl7.error_analysis import (
    CELL_NAMES, auc_by_bins, btag_count, cell_profile, confident_errors, confusion, disagreement_cells, ensemble,
    paired_bootstrap_auc,
)
from btl7.metrics import accuracy_at, calibration_curve, ece, roc_auc
from btl7.repro import git_code_state

MANIFEST = "results/frozen/e10_selection.json"
PROFILE = ("m_bb", "m_wwbb", "m_jjj", "m_jlv", "jet1_pt", "lepton_pT", "missing_energy_magnitude")


def committed(path: str) -> bool:
    head = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=ROOT, capture_output=True, text=True)
    return head.returncode == 0 and head.stdout == (ROOT / path).read_text(encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--dev", nargs=2, metavar=("MANIFEST", "OUT_DIR"))
    ap.add_argument("--n-boot", type=int, default=1000, help="so lan bootstrap theo dong (chinh thuc: 1000)")
    args = ap.parse_args()
    project, results = load_project_config(), Path(args.results)
    state = git_code_state(ROOT, project["provenance"]["code_paths"])
    if args.dev:
        manifest_path, out = Path(args.dev[0]), Path(args.dev[1])
    else:
        if state["git_dirty"]:
            print(f"Dung: code ban {state['git_dirty_files']}")
            return 1
        if not committed(MANIFEST):
            print(f"Dung: {MANIFEST} chua duoc commit (hoac khac HEAD); dong bang truoc khi doc preds_test")
            return 1
        manifest_path, out = ROOT / MANIFEST, ROOT / "results" / "error_analysis"
    sel = json.loads(manifest_path.read_text(encoding="utf-8"))
    for role, m in sel["models"].items():
        if sha256_file(results / "runs" / m["run_id"] / "preds.npz") != m["preds_sha256"]:
            print(f"Dung: sha256 preds cua {role} khac manifest")
            return 1
    out.mkdir(parents=True, exist_ok=True)
    proc = ROOT / project["paths"]["processed_dir"]
    X, y_all = load_processed(proc)
    ct = np.load(ROOT / project["eval_sets"]["files"]["clean_test"])
    local = ct - project["splits"]["test"]["start"]
    y = np.asarray(y_all[ct], np.int8)
    y_orig = np.asarray(y_all[project["splits"]["test"]["start"]:project["splits"]["test"]["stop"]], np.int8)
    full = {r: np.load(results / "runs" / m["run_id"] / "preds.npz")["preds_test"] for r, m in sel["models"].items()}
    w = sel["ensemble"]["weights"]["tree"]
    full["ensemble"] = ensemble(full["tree"], full["dl"], w)
    thr = {"tree": sel["models"]["tree"]["threshold"], "dl": sel["models"]["dl"]["threshold"],
           "ensemble": sel["ensemble"]["threshold"]}
    p = {r: v[local] for r, v in full.items()}
    names = project["features"]["low_level"] + project["features"]["high_level"]
    Xc = np.asarray(X[ct], np.float64)
    feat = {f: Xc[:, names.index(f)] for f in PROFILE}
    feat["n_btag"] = btag_count(Xc[:, [names.index(f"jet{k}_btag") for k in range(1, 5)]]).astype(np.float64)

    models, calib = {}, []
    for r in ("tree", "dl", "ensemble"):
        models[r] = {"clean_test_auc": roc_auc(y, p[r]), "test_original_auc": roc_auc(y_orig, full[r]),
                     "threshold": thr[r], "accuracy_at_threshold": accuracy_at(y, p[r], thr[r]),
                     "confusion": confusion(y, p[r], thr[r]), "ece": ece(y, p[r])}
        cc = calibration_curve(y, p[r])
        calib += [{"model": r, "bin": i, **{k: (None if np.isnan(v[i]) else float(v[i])) if k != "count" else int(v[i])
                                             for k, v in cc.items()}} for i in range(len(cc["count"]))]
    cells = disagreement_cells(y, p["tree"], thr["tree"], p["dl"], thr["dl"])
    write_csv(out / "cells.csv", cell_profile(cells, y, feat))
    write_csv(out / "calibration.csv", calib)
    for key in ("m_bb", "m_wwbb", "jet1_pt"):
        write_csv(out / f"auc_by_{key}.csv", auc_by_bins(y, p, feat[key]))
    write_csv(out / "auc_by_n_btag.csv", auc_by_bins(y, p, feat["n_btag"], edges=np.arange(-0.5, 5.0, 1.0)))
    conf_rows = []
    for r in ("tree", "dl"):
        idx = confident_errors(y, p[r], thr[r])
        conf_rows.append({"model": r, "rows": int(idx.size), "true_signal_ratio": float(y[idx].mean()),
                          **{f"{f}_mean_err": float(v[idx].mean()) for f, v in feat.items()},
                          **{f"{f}_mean_all": float(v.mean()) for f, v in feat.items()}})
    write_csv(out / "confident_errors.csv", conf_rows)
    summary = {"selection": sel, "clean_test_rows": int(y.size), "models": models,
               "cells": {CELL_NAMES[c]: int((cells == c).sum()) for c in range(4)},
               "paired_bootstrap_dl_minus_tree": paired_bootstrap_auc(
                   y, p["dl"], p["tree"], args.n_boot, np.random.default_rng(project["seeds"]["tune"])),
               "btag_rule": "jet*_btag > 0.5", "dev": bool(args.dev),
               "analysis_code": {"git_head": state["git_head"], "git_dirty": state["git_dirty"]}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("models", "cells", "paired_bootstrap_dl_minus_tree")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
