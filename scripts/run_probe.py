"""Chay linear probe E9 (H4; PROJECT_SPEC muc 6.3) tren encoder E4 da dong bang.

Dung: python -I scripts/run_probe.py --encoder-commit <sha 40 da chay E4> [--results DIR] [--threads 4]
       [--dev OUT_DIR]   (cho phep code ban, ghi vao OUT_DIR thay vi results/: chi de thu, khong phai ket qua)
E9 KHONG dung hop dong run (metrics.json phan loai): day la buoc phan tich tren artifact E4. Cong:
1. Cac run E4 encoder (configs/experiments/probe.json -> probe_blocks) qua check_complete (validate_run, manifest,
   config_hash resolve theo code + config tai --encoder-commit), dung commit do.
2. Code sach (git_dirty = False) tru khi --dev.
Moi seed: tap probe tu btl7.probe.probe_splits; X low-level qua preprocessor.joblib cua chinh run E4; target = 7
dac trung high-level; 3 bieu dien (trained_encoder, random_init_encoder, raw_input) -> btl7.probe.ridge_probe.
H4: d_s = mean R2(trained) - mean R2(doi chung), t-CI 95% qua seed (btl7.analysis.t_ci); xac nhan (tham do) neu
can duoi > 0 cho ca hai doi chung.
Ghi results/probe/e9_probe.json + results/tables/e9_probe_r2.csv (protocol khoa, quyet dinh H4); file da co voi noi
dung khac -> khong ghi, exit 1. --sensitivity-min-active F: phan tich do nhay HAU NGHIEM (bo cot khac 0 o < F dong
probe_train; review R12-H2), ghi vao results/probe/sensitivity_min_active_F/ va KHONG dung de quyet dinh H4.
Bieu dien tung doi chung duoc tao va giai phong tuan tu (review R12-H1: 250k x 1024 float64 ~ 2 GB moi bieu dien).
"""

import argparse
import csv
import gc
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np

from btl7.analysis import t_ci
from btl7.artifacts import GIT_SHA
from btl7.config import ROOT, load_all_experiments, load_project_config
from btl7.data import feature_indices, load_processed, sha256_file, train_indices
from btl7.probe import ALPHAS, encoder, probe_splits, representation, ridge_probe
from btl7.repro import git_code_state

CONTROLS = ("trained_encoder", "random_init_encoder", "raw_input")


def _check_complete():
    spec = importlib.util.spec_from_file_location("check_complete", ROOT / "scripts" / "check_complete.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def encoder_runs(block: dict) -> dict[int, str]:
    return {s: f"{block['encoder_experiment']}/{block['encoder_model']}/{block['feature_set']}/standard/tuned/"
               f"n{block['train_size']}/seed{s}" for s in block["seeds"]}


def probe_seed(project: dict, results: Path, run_id: str, seed: int, n: int, min_active=None) -> dict:
    import joblib

    d = results / "runs" / run_id
    cfg = json.loads((d / "config.json").read_text())
    proc = ROOT / project["paths"]["processed_dir"]
    X, _ = load_processed(proc)
    splits = probe_splits(project["splits"]["train_pool"]["stop"], train_indices(n, seed, proc), seed)
    low, high = feature_indices("low", project), feature_indices("high", project)
    pre = joblib.load(d / "preprocessor.joblib")
    X_low = {k: np.asarray(pre.transform(np.asarray(X[r][:, low], np.float32)), np.float32) for k, r in splits.items()}
    T = {k: np.asarray(X[r][:, high], np.float64) for k, r in splits.items()}
    hp, fixed = cfg["hp"], cfg["fixed"]
    out, dim = {}, None
    for c in CONTROLS:                                               # tuan tu: chi mot bieu dien lon trong bo nho
        if c == "raw_input":
            Z = {k: x.astype(np.float64) for k, x in X_low.items()}
        else:
            model = encoder(hp, fixed, len(low), seed, d / "model.pt" if c == "trained_encoder" else None)
            Z = {k: representation(model, x) for k, x in X_low.items()}
            dim = dim or int(Z["probe_train"].shape[1])
        out[c] = ridge_probe(Z, T, min_active=min_active)
        out[c]["mean_r2_test"] = float(np.mean(out[c]["r2_test"]))
        del Z
        gc.collect()
    return {"run_id": run_id, "config_hash": cfg["config_hash"], "model_sha256": sha256_file(d / "model.pt"),
            "representation_dim": dim,
            "split_sizes": {k: int(len(v)) for k, v in splits.items()}, "controls": out}


def h4(per_seed: dict) -> dict:
    res = {}
    for c in CONTROLS[1:]:
        d = [v["controls"]["trained_encoder"]["mean_r2_test"] - v["controls"][c]["mean_r2_test"]
             for v in per_seed.values()]
        mean, lo, hi = t_ci(d)
        res[c] = {"d_per_seed": d, "mean": mean, "ci95": [lo, hi], "lower_gt_0": bool(lo > 0)}
    res["confirmed_exploratory"] = all(res[c]["lower_gt_0"] for c in CONTROLS[1:])
    res["note"] = "k = 3 seed: tham do (PROJECT_SPEC muc 7.2)"
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder-commit", required=True)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dev", help="cho phep code ban; ghi output vao thu muc nay (khong phai ket qua chinh thuc)")
    ap.add_argument("--sensitivity-min-active", type=float,
                    help="phan tich do nhay hau nghiem (khong quyet dinh H4); vd. 0.001")
    args = ap.parse_args()
    if not GIT_SHA.fullmatch(args.encoder_commit):
        ap.error("--encoder-commit can sha 40 ky tu hex")
    import torch

    torch.set_num_threads(args.threads)
    project = load_project_config()
    state = git_code_state(ROOT, project["provenance"]["code_paths"])
    if state["git_dirty"] and not args.dev:
        print(f"Dung: code ban {state['git_dirty_files']} (dung --dev de thu)")
        return 1
    results = Path(args.results)
    block = next(e for e in load_all_experiments() if e["id"] == "E9")["probe_blocks"][0]
    runs = encoder_runs(block)
    gate = _check_complete().check(block["encoder_experiment"], results, only=set(runs.values()),
                                   expected_commit=args.encoder_commit, config_commit=args.encoder_commit)
    if gate["problems"] or gate["expected"] != len(runs):
        print(f"Dung: encoder E4 chua hop le: {gate['problems'] or gate}")
        return 1
    names = project["features"]["high_level"]
    per_seed = {}
    for s, rid in runs.items():
        per_seed[s] = probe_seed(project, results, rid, s, block["train_size"], args.sensitivity_min_active)
        print(f"seed {s}: " + ", ".join(f"{c} {per_seed[s]['controls'][c]['mean_r2_test']:.4f}" for c in CONTROLS),
              flush=True)
    report = {"experiment": "E9", "protocol": project["probe"], "alphas": [float(a) for a in ALPHAS],
              "targets": names, "encoder_commit": args.encoder_commit,
              "provenance": {"git_head": state["git_head"], "git_dirty": state["git_dirty"],
                             "torch_threads": args.threads,
                             "dev": bool(args.dev)},
              "min_active": args.sensitivity_min_active,
              "role": ("phan_tich_do_nhay_hau_nghiem" if args.sensitivity_min_active is not None
                       else "protocol_khoa_quyet_dinh_H4"),
              "per_seed": per_seed, "h4": h4(per_seed)}
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["seed", "control", "target", "alpha", "r2_val", "r2_test"])
    for s, v in per_seed.items():
        for c in CONTROLS:
            for j, t in enumerate(names):
                r = v["controls"][c]
                w.writerow([s, c, t, r["alpha"][j], r["r2_val"][j], r["r2_test"][j]])
    base = Path(args.dev) if args.dev else results
    if args.sensitivity_min_active is not None:
        sub = base / "probe" / f"sensitivity_min_active_{args.sensitivity_min_active:g}"
        outputs = {sub / "e9_probe.json": json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                   sub / "e9_probe_r2.csv": buf.getvalue()}
    else:
        outputs = {base / "probe" / "e9_probe.json": json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                   base / "tables" / "e9_probe_r2.csv": buf.getvalue()}
    stale = [p for p, t in outputs.items() if p.exists() and p.read_text(encoding="utf-8") != t]
    if stale and not args.dev:
        print(f"Dung: file da co voi noi dung khac (khong ghi de): {stale}")
        return 1
    for p, t in outputs.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(t, encoding="utf-8")
    print(json.dumps(report["h4"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
