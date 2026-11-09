"""Tong hop E3-E8 (+ E9 neu co) thanh bang va quyet dinh H1-H5 (PROJECT_SPEC muc 7.2; config.json -> statistics).

Dung: python -I scripts/analyze_results.py --expected-commit <sha 40 da chay E3-E8>
       python -I scripts/analyze_results.py --partial          (nhap: bo cong hoan tat, ghi vao results/analysis_partial/)
Chinh thuc: moi experiment E3-E8 phai qua check_complete (--expected-commit, resolve theo code + config tai commit do).
Moi quyet dinh dung AUC tren clean_test (eval_sets); test_original bao kem; khong lua chon nao dua tren test.
Output (<out> = results/analysis hoac results/analysis_partial):
- <out>/runs_long.csv: moi run mot dong (metric, chi phi, best epoch/vong, co 'bound' = cham gioi han epoch/vong);
- <out>/e3_summary.csv, e4_summary.csv, e5_summary.csv, e6_summary.csv, e7_summary.csv, e8_summary.csv;
- <out>/e7_contrasts.csv: H5 contrast co huong ghep cap theo seed (standard - none, quantile - none, quantile - standard)
  cho LR, LightGBM, MLP (PROJECT_SPEC muc 7.2; review R12-M1);
- <out>/hypotheses.json: H1-H5 (+ ket qua phu ResNet-MLP cho H1, H2); H4 chinh thuc = results/probe/e9_probe.json
  (protocol khoa), phan tich do nhay hau nghiem ghi rieng (R12-H2); trang thai partial, commit.
Chinh thuc yeu cau code sach (git_dirty = False; review R12-M4); --partial cho phep code ban.
--results chi de DOC (vd. worktree dang chay); output luon ghi vao results/ cua repo nay.
"""

import argparse
import csv
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from btl7.analysis import h1_decision, h2_decision, h3_decision, h5_decision, t_ci
from btl7.artifacts import GIT_SHA
from btl7.config import ROOT, load_all_model_configs, load_project_config
from btl7.repro import git_code_state

EXPERIMENTS = ("E3", "E4", "E5", "E6", "E7", "E8")
SLOPE_SEEDS = (0, 1, 2)
METRICS = ("roc_auc", "log_loss", "brier", "ece", "accuracy_at_threshold")


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def matrix_ids(experiment: str) -> list[str]:
    with open(ROOT / "configs" / "run_matrix.csv", newline="", encoding="utf-8") as f:
        return [r["run_id"] for r in csv.DictReader(f) if r["experiment"] == experiment and r["optional"] != "True"]


def collect(results: Path, models: dict) -> list[dict]:
    rows = []
    for exp in EXPERIMENTS:
        for rid in matrix_ids(exp):
            d = results / "runs" / rid
            if not (d / "complete.json").exists():
                continue
            m, cfg = _json(d / "metrics.json"), _json(d / "config.json")
            _, model, fs, prep, variant, n, seed = rid.split("/")
            info, best = m["model_info"], m["selection"]["best_epoch_or_iteration"]
            if "max_epochs" in info:
                limit = info["max_epochs"] if info.get("early_stopping_enabled", True) else None
            elif model == "lightgbm":
                limit = models["lightgbm"]["fixed"]["num_boost_round_max"]
            else:
                limit = None
            row = {"run_id": rid, "experiment": exp, "model": model, "feature_set": fs, "preprocessing": prep,
                   "variant": variant, "n": int(n[1:]), "seed": int(seed[4:]), "host": m["host"],
                   "git_head": cfg["provenance"]["git_head"], "best_epoch_or_iteration": best,
                   "epochs_run": info.get("epochs_run"), "limit": limit,
                   "bound": bool(limit is not None and best is not None and best >= limit),
                   "fit_seconds": m["cost"]["fit_seconds_median"], "peak_rss_gb": m["cost"]["peak_rss_gb"],
                   "predict_seconds_per_100k": m["cost"]["predict_seconds_per_100k"],
                   "generalization_gap": m.get("generalization_gap")}
            for split in ("clean_test", "clean_val", "test_original"):
                for k in METRICS:
                    row[f"{split}_{k}"] = m["eval_sets"][split]["metrics"][k]
            rows.append(row)
    return rows


def _ci_cols(values) -> dict:
    v = [float(x) for x in values]
    if len(v) < 2:
        return {"k": len(v), "mean": v[0] if v else None, "sd": None, "ci_lo": None, "ci_hi": None}
    mean, lo, hi = t_ci(v)
    return {"k": len(v), "mean": mean, "sd": float(np.std(v, ddof=1)), "ci_lo": lo, "ci_hi": hi}


def _paired(a: dict, b: dict) -> dict:
    """a, b: {seed: AUC}; hieu a - b tren seed chung."""
    seeds = sorted(set(a) & set(b))
    return {"seeds": seeds, **_ci_cols([a[s] - b[s] for s in seeds])}


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        if not rows:
            f.write("")
            return
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def index(rows: list[dict], metric: str = "clean_test_roc_auc") -> dict:
    """{(exp, model, fs, prep, variant, n): {seed: metric}}."""
    out = defaultdict(dict)
    for r in rows:
        out[(r["experiment"], r["model"], r["feature_set"], r["preprocessing"], r["variant"], r["n"])][r["seed"]] = r[metric]
    return out


def e3_auc(idx, model: str) -> dict:
    """{n: {seed: AUC}} cua E3 (F_all, tien xu ly mac dinh)."""
    out = defaultdict(dict)
    for (exp, m, fs, prep, var, n), v in idx.items():
        if exp == "E3" and m == model:
            out[n].update(v)
    return out


def summaries(rows: list[dict], idx) -> dict[str, list[dict]]:
    out = {}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["experiment"], r["model"], r["feature_set"], r["preprocessing"], r["variant"], r["n"])].append(r)
    base = []
    for (exp, model, fs, prep, var, n), rs in sorted(groups.items()):
        base.append({"experiment": exp, "model": model, "feature_set": fs, "preprocessing": prep, "variant": var,
                     "n": n, **_ci_cols([r["clean_test_roc_auc"] for r in rs]),
                     "clean_val_auc_mean": float(np.mean([r["clean_val_roc_auc"] for r in rs])),
                     "test_original_auc_mean": float(np.mean([r["test_original_roc_auc"] for r in rs])),
                     "fit_seconds_median": float(np.median([r["fit_seconds"] for r in rs])),
                     "peak_rss_gb_median": float(np.median([r["peak_rss_gb"] for r in rs])),
                     "n_bound": sum(r["bound"] for r in rs), "hosts": "+".join(sorted({r["host"] for r in rs}))})
    for exp in EXPERIMENTS:
        out[f"{exp.lower()}_summary"] = [b for b in base if b["experiment"] == exp]
    # E4: them dong F_all lay tu E3 cung (model, n, seed) va hieu all - low / all - high
    extra = []
    for b in out["e4_summary"]:
        all_auc = e3_auc(idx, b["model"]).get(b["n"], {})
        fs_auc = idx[("E4", b["model"], b["feature_set"], b["preprocessing"], b["variant"], b["n"])]
        extra.append({**b, "paired_all_minus_fs": json.dumps(_paired(all_auc, fs_auc))})
    out["e4_summary"] = extra
    # E5: hieu ghep cap voi baseline
    base5 = idx.get(("E5", "mlp", "all", "standard", "baseline", 100000), {})
    out["e5_summary"] = [{**b, "paired_minus_baseline": json.dumps(_paired(idx[("E5", "mlp", "all", "standard",
                         b["variant"], b["n"])], base5))} for b in out["e5_summary"]]
    # E6: residual on - off theo do sau
    e6 = []
    for depth in (2, 4, 8):
        on = idx.get(("E6", "resnet_mlp", "all", "standard", f"depth_{depth}_residual_on", 100000), {})
        off = idx.get(("E6", "resnet_mlp", "all", "standard", f"depth_{depth}_residual_off", 100000), {})
        e6.append({"depth": depth, "on_mean": float(np.mean(list(on.values()))) if on else None,
                   "off_mean": float(np.mean(list(off.values()))) if off else None,
                   "paired_on_minus_off": json.dumps(_paired(on, off))})
    out["e6_paired"] = e6
    # E8: F_all (E3, 100k, seed 0-2) - all_minus:f
    e8 = []
    for b in out["e8_summary"]:
        all_auc = {s: v for s, v in e3_auc(idx, b["model"]).get(b["n"], {}).items() if s in SLOPE_SEEDS}
        drop = idx[("E8", b["model"], b["feature_set"], b["preprocessing"], b["variant"], b["n"])]
        e8.append({**b, "paired_all_minus_loo": json.dumps(_paired(all_auc, drop))})
    out["e8_summary"] = e8
    out["e7_contrasts"] = h5_contrasts(idx)
    return out


def h5_contrasts(idx) -> list[dict]:
    """H5 bao kem: hieu co huong ghep cap theo seed giua cac pipeline E7 (R12-M1)."""
    rows = []
    for m in ("logreg", "lightgbm", "mlp"):
        for n in (10000, 100000):
            cell = {p: idx.get(("E7", m, "all", p, "tuned", n), {}) for p in ("none", "standard", "quantile")}
            for a, b in (("standard", "none"), ("quantile", "none"), ("quantile", "standard")):
                rows.append({"model": m, "n": n, "contrast": f"{a} - {b}", **_paired(cell[a], cell[b])})
    return rows


def _matrix(by_n: dict, ns, seeds) -> np.ndarray | None:
    try:
        return np.array([[by_n[n][s] for n in ns] for s in seeds])
    except KeyError:
        return None


def hypotheses(idx, rng_seed: int) -> dict:
    res = {}
    lgb = e3_auc(idx, "lightgbm")
    for dl in ("mlp", "resnet_mlp"):
        a = e3_auc(idx, dl)
        key = "" if dl == "mlp" else "_resnet_mlp_phu"
        h1_ns = (1000, 3000, 10000)
        d1 = {n: [a[n][s] - lgb[n][s] for s in range(5)] for n in h1_ns
              if all(s in a.get(n, {}) and s in lgb.get(n, {}) for s in range(5))}
        res["H1" + key] = h1_decision(d1) if len(d1) == len(h1_ns) else {"status": "thieu_du_lieu", "co": sorted(d1)}
        ns = sorted(n for n in a if n in lgb and all(s in a[n] and s in lgb[n] for s in SLOPE_SEEDS))
        d2 = _matrix({n: {s: a[n][s] - lgb[n][s] for s in SLOPE_SEEDS} for n in ns}, ns, SLOPE_SEEDS)
        res["H2" + key] = ({"n_values": ns, **h2_decision(ns, d2, 2000, np.random.default_rng(rng_seed))}
                           if d2 is not None and len(ns) >= 3 else {"status": "thieu_du_lieu", "n_values": ns})
    h3_ns = (10000, 100000, 1000000)
    dfe = {}
    for m in ("mlp", "lightgbm"):
        all_auc = e3_auc(idx, m)
        low = defaultdict(dict)
        for (exp, mm, fs, prep, var, n), v in idx.items():
            if exp == "E4" and mm == m and fs == "low" and var == "tuned":
                low[n].update(v)
        dfe[m] = _matrix({n: {s: all_auc[n][s] - low[n][s] for s in SLOPE_SEEDS
                              if s in all_auc.get(n, {}) and s in low.get(n, {})} for n in h3_ns}, h3_ns, SLOPE_SEEDS)
    res["H3"] = (h3_decision(h3_ns, dfe["mlp"], dfe["lightgbm"]) if all(v is not None for v in dfe.values())
                 else {"status": "thieu_du_lieu"})
    h5 = {}
    for m in ("mlp", "lightgbm"):
        h5[m] = {}
        for n in (10000, 100000):
            cells = [idx.get(("E7", m, "all", p, "tuned", n), {}) for p in ("none", "standard", "quantile")]
            if all(all(s in c for s in SLOPE_SEEDS) for c in cells):
                h5[m][n] = [[c[s] for c in cells] for s in SLOPE_SEEDS]
    res["H5"] = (h5_decision(h5["mlp"], h5["lightgbm"]) if len(h5["mlp"]) == len(h5["lightgbm"]) == 2
                 else {"status": "thieu_du_lieu"})
    probe = ROOT / "results" / "probe" / "e9_probe.json"                 # protocol khoa (R12-H2)
    res["H4"] = _json(probe)["h4"] if probe.exists() else {"status": "chua_chay_E9"}
    for sens in sorted((ROOT / "results" / "probe").glob("sensitivity_min_active_*/e9_probe.json")):
        res[f"H4_do_nhay_hau_nghiem_{sens.parent.name}"] = {**_json(sens)["h4"], "khong_dung_de_quyet_dinh": True}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expected-commit", help="sha 40 ky tu da chay E3-E8 (bat buoc tru --partial)")
    ap.add_argument("--partial", action="store_true", help="nhap tren ket qua do dang; ghi results/analysis_partial")
    ap.add_argument("--results", default=str(ROOT / "results"))
    args = ap.parse_args()
    results = Path(args.results)
    project, models = load_project_config(), load_all_model_configs()
    state = git_code_state(ROOT, project["provenance"]["code_paths"])
    if state["git_dirty"] and not args.partial:
        print(f"Dung: code ban {state['git_dirty_files']} (chinh thuc can code sach; dung --partial de nhap)")
        return 1
    gate = {}
    if not args.partial:
        if not (args.expected_commit and GIT_SHA.fullmatch(args.expected_commit)):
            ap.error("can --expected-commit (sha 40) hoac --partial")
        cc = _script("check_complete")
        for exp in EXPERIMENTS:
            r = cc.check(exp, results, expected_commit=args.expected_commit, config_commit=args.expected_commit)
            gate[exp] = f"{r['expected'] - len(r['problems'])}/{r['expected']}"
            if r["problems"]:
                print(f"Dung: {exp} chua hoan tat / khong hop le: {gate[exp]}")
                return 1
    rows = collect(results, models)
    idx = index(rows)
    out = ROOT / "results" / ("analysis_partial" if args.partial else "analysis")      # luon trong repo nay
    _write_csv(out / "runs_long.csv", rows)
    for name, table in summaries(rows, idx).items():
        _write_csv(out / f"{name}.csv", table)
    hyp = hypotheses(idx, project["seeds"]["tune"])
    report = {"partial": args.partial, "gate": gate, "runs_by_experiment": {e: sum(r["experiment"] == e for r in rows)
                                                                           for e in EXPERIMENTS},
              "run_commits": sorted({r["git_head"] for r in rows}), "analysis_code": {k: state[k] for k in
                                                                                   ("git_head", "git_dirty")},
              "decision_metric": "clean_test roc_auc", "bootstrap_rng_seed": project["seeds"]["tune"],
              "hypotheses": hyp}
    (out / "hypotheses.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float) + "\n",
                                         encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("partial", "gate", "runs_by_experiment")}, indent=2))
    for h, v in hyp.items():
        print(h, v.get("confirmed", v.get("confirmed_exploratory", v.get("verdict", v.get("status")))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
