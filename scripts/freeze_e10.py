"""Dong bang lua chon cho E10 (PROJECT_SPEC muc 6.2; config.json -> selection_protocol) CHI tu clean_val.

Dung: python -I scripts/freeze_e10.py --expected-commit <sha 40 da chay E3> [--results DIR] [--out FILE]
1. Cong: check_complete E3 (resolve theo code + config tai commit do).
2. n = n lon nhat cua E3 co du ca LightGBM, MLP, ResNet-MLP. DL dai dien = MLP hoac ResNet-MLP co mean clean_val
   AUC cao hon tai n (hoa -> MLP). Seed 0; checkpoint = best epoch / iteration da luu; nguong = nguong clean_val da luu.
3. Ensemble 0,5/0,5 (co dinh truoc); nguong ensemble = choose_threshold tren clean_val (chi doc preds_val).
Ghi results/frozen/e10_selection.json (sha256 preds.npz, config_hash). File nay PHAI duoc commit truoc khi chay
scripts/run_error_analysis.py (script do kiem file da nam trong HEAD). KHONG doc preds_test.
Chinh thuc yeu cau code sach va ghi commit code vao manifest (review R12-M4); --dev cho phep code ban, can --out khac.
"""

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from btl7.artifacts import GIT_SHA
from btl7.config import ROOT, load_project_config
from btl7.data import sha256_file
from btl7.error_analysis import ensemble
from btl7.metrics import choose_threshold
from btl7.repro import git_code_state

WEIGHTS = {"tree": 0.5, "dl": 0.5}


def _json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def e3_runs(results: Path) -> dict:
    """{(model, n): {seed: run_dir}} cua E3 da hoan tat."""
    out = defaultdict(dict)
    for d in (results / "runs" / "E3").glob("*/all/*/tuned/n*/seed*"):
        if (d / "complete.json").exists():
            out[(d.parts[-6], int(d.parts[-2][1:]))][int(d.parts[-1][4:])] = d
    return out


def select(results: Path) -> dict:
    runs = e3_runs(results)
    ns = [n for (m, n) in runs if m == "lightgbm" and ("mlp", n) in runs and ("resnet_mlp", n) in runs]
    n = max(ns)
    cv = {m: float(np.mean([_json(d / "metrics.json")["eval_sets"]["clean_val"]["metrics"]["roc_auc"]
                            for d in runs[(m, n)].values()])) for m in ("mlp", "resnet_mlp")}
    dl = "resnet_mlp" if cv["resnet_mlp"] > cv["mlp"] else "mlp"
    picked = {}
    for role, model in (("tree", "lightgbm"), ("dl", dl)):
        d = runs[(model, n)][0]
        m = _json(d / "metrics.json")
        picked[role] = {"model": model, "run_id": d.relative_to(results / "runs").as_posix(),
                        "config_hash": m["config_hash"], "checkpoint": m["selection"]["best_epoch_or_iteration"],
                        "threshold": m["selection"]["threshold"]["value"],
                        "clean_val_auc": m["eval_sets"]["clean_val"]["metrics"]["roc_auc"],
                        "preds_sha256": sha256_file(d / "preds.npz")}
    return {"n": n, "seed": 0, "dl_choice_clean_val_mean_auc": cv, "models": picked}


def ensemble_threshold(results: Path, sel: dict, project: dict) -> dict:
    y = np.load(ROOT / project["paths"]["processed_dir"] / "y.npy", mmap_mode="r")
    cv = np.load(ROOT / project["eval_sets"]["files"]["clean_val"])
    local = cv - project["splits"]["val"]["start"]
    p = {r: np.load(results / "runs" / v["run_id"] / "preds.npz")["preds_val"][local] for r, v in sel["models"].items()}
    t, acc = choose_threshold(np.asarray(y[cv], np.int8), ensemble(p["tree"], p["dl"], WEIGHTS["tree"]))
    return {"weights": WEIGHTS, "threshold": float(t), "clean_val_accuracy": float(acc), "threshold_source": "clean_val"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expected-commit", required=True)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(ROOT / "results" / "frozen" / "e10_selection.json"))
    ap.add_argument("--dev", action="store_true", help="cho phep code ban (bat buoc --out khac duong chinh thuc)")
    args = ap.parse_args()
    if not GIT_SHA.fullmatch(args.expected_commit):
        ap.error("--expected-commit can sha 40 ky tu hex")
    project, results, out = load_project_config(), Path(args.results), Path(args.out)
    state = git_code_state(ROOT, project["provenance"]["code_paths"])
    official = out.resolve() == (ROOT / "results" / "frozen" / "e10_selection.json").resolve()
    if args.dev and official:
        ap.error("--dev can --out khac duong chinh thuc")
    if state["git_dirty"] and not args.dev:
        print(f"Dung: code ban {state['git_dirty_files']}")
        return 1
    spec = importlib.util.spec_from_file_location("check_complete", ROOT / "scripts" / "check_complete.py")
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)
    gate = cc.check("E3", results, expected_commit=args.expected_commit, config_commit=args.expected_commit)
    if gate["problems"]:
        print(f"Dung: E3 chua hoan tat: {len(gate['problems'])} van de")
        return 1
    sel = select(results)
    sel["ensemble"] = ensemble_threshold(results, sel, project)
    sel["e3_commit"] = args.expected_commit
    sel["analysis_code"] = {"git_head": state["git_head"], "git_dirty": state["git_dirty"]}
    sel["rule"] = project["selection_protocol"]["e10_models"]
    text = json.dumps(sel, indent=2, ensure_ascii=False) + "\n"
    if out.exists() and out.read_text(encoding="utf-8") != text:
        print(f"Dung: {out} da co voi noi dung khac (khong ghi de)")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print("Commit file nay TRUOC khi chay scripts/run_error_analysis.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
