"""Kiem thu tai lap tren du lieu that (PROJECT_SPEC muc 10.2; config.json -> determinism.repro_test).

Dung: python -I scripts/repro_check.py dl | lightgbm      (moi ho mot tien trinh, muc 14)
dl      : MLP va ResNet-MLP, n = 10000, seed 0, HP mac dinh; CPU lap 2 lan (yeu cau |d pred|, |d AUC| <= 1e-6),
          CUDA (neu co) lap 2 lan: cong nhu CPU (nguong + cung best epoch); MPS lap 2 lan va <gpu>_vs_cpu: chi
          bao cao. So epoch toi da = determinism.repro_test.max_epochs (20);
          --max-epochs chi duoc giam (1..20) de chay nhanh;
          day la kiem thu tai lap, khong phai danh gia hieu nang.
lightgbm: LightGBM, n = 10000, seed 0, HP mac dinh; lap 2 lan tren CPU.
Ket qua: results/env/repro_check_<ho>[_<host>].json (host khac local_m2 ghi them hau to, vd. _colab); thoat 1 neu
`gate` co ly do FAIL (CPU hoac CUDA vuot nguong / khac checkpoint, LightGBM khac best_iteration, Colab DL thieu CUDA).
"""

import argparse
import json
import sys

import numpy as np

from btl7.config import ROOT, load_all_model_configs, load_project_config
from btl7.data import feature_indices, load_processed, train_indices
from btl7.metrics import roc_auc
from btl7.preprocessing import fit_transform_sets

N, SEED = 10_000, 0


def load(project, prep):
    proc = ROOT / project["paths"]["processed_dir"]
    X, y = load_processed(proc)
    feats = feature_indices("all", project)
    idx = np.sort(train_indices(N, SEED, proc))
    cv = np.load(ROOT / project["eval_sets"]["files"]["clean_val"])
    _, X_tr, ev = fit_transform_sets(prep, SEED, project, np.asarray(X[idx][:, feats], np.float32),
                                     {"cv": np.asarray(X[cv][:, feats], np.float32)})
    return X_tr, np.asarray(y[idx], np.int8), ev["cv"], np.asarray(y[cv], np.int8)


def compare(a, b, y):
    return {"max_abs_pred_diff": float(np.max(np.abs(a - b))), "abs_auc_diff": abs(roc_auc(y, a) - roc_auc(y, b))}


def check_dl(project, models, max_epochs):
    import torch

    from btl7.trainer import train_dl

    out = {}
    for name in ("mlp", "resnet_mlp"):
        cfg = models[name]
        X_tr, y_tr, X_cv, y_cv = load(project, cfg["default_preprocessing"])
        training = {**cfg["training"], "max_epochs_rule": [{"n_max": None, "max_epochs": max_epochs}]}
        fixed = {**cfg["fixed"], "init": cfg["architecture"].get("init", "pytorch_default")}
        threads = project["determinism"]["torch_cpu"]["num_threads"]
        runs = {}
        devices = (["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
                   + (["cuda"] if torch.cuda.is_available() else []))
        for dev in devices:
            for rep in (1, 2):
                fm = train_dl(name, dict(cfg["defaults"]), fixed, training, X_tr, y_tr, X_cv, y_cv, seed=SEED, n=N,
                              device=torch.device(dev), threads=threads)
                runs[f"{dev}_{rep}"] = (fm.predict_proba(X_cv), fm.info["best_epoch"])
        res = {"cpu_vs_cpu": compare(runs["cpu_1"][0], runs["cpu_2"][0], y_cv),
               "best_epoch": {k: v[1] for k, v in runs.items()},
               "clean_val_auc": {k: roc_auc(y_cv, v[0]) for k, v in runs.items()}}
        for dev in devices[1:]:                                      # cuda_vs_cuda la cong (gate); mps_vs_mps, *_vs_cpu chi bao cao
            res[f"{dev}_vs_{dev}"] = compare(runs[f"{dev}_1"][0], runs[f"{dev}_2"][0], y_cv)
            res[f"{dev}_vs_cpu"] = compare(runs[f"{dev}_1"][0], runs["cpu_1"][0], y_cv)
        out[name] = res
    return out


def check_lightgbm(project, models):
    from btl7.models_ml import fit_lightgbm

    cfg = models["lightgbm"]
    X_tr, y_tr, X_cv, y_cv = load(project, cfg["default_preprocessing"])
    preds, iters = [], []
    for _ in (1, 2):
        fm = fit_lightgbm(dict(cfg["defaults"]), cfg, X_tr, y_tr, SEED, N, X_cv, y_cv)
        preds.append(fm.predict_proba(X_cv))
        iters.append(fm.info["best_iteration"])
    return {"lightgbm": {"cpu_vs_cpu": compare(preds[0], preds[1], y_cv), "best_iteration": iters,
                         "clean_val_auc": [roc_auc(y_cv, p) for p in preds]}}


HARD_DEVICES = ("cpu", "cuda")      # PROJECT_SPEC muc 10.2: CPU, CUDA la cong; MPS khong dam bao tat dinh -> chi bao cao


def gate(results: dict, tol: dict, family: str, host: str) -> list[str]:
    """Danh sach ly do FAIL (rong = dat), theo PROJECT_SPEC muc 10.2 (review R9-M1):
    - CPU va CUDA lap 2 lan: |d pred|, |d AUC| trong nguong VA cung checkpoint (best epoch DL / best_iteration LightGBM);
    - MPS lap 2 lan va <gpu>_vs_cpu: chi bao cao (khong lam FAIL);
    - tren Colab, DL bat buoc co cuda_vs_cuda."""
    fails = []
    within = lambda c: c["max_abs_pred_diff"] <= tol["max_abs_pred_diff"] and c["abs_auc_diff"] <= tol["max_abs_auc_diff"]
    for model, r in results.items():
        for dev in HARD_DEVICES:
            key = f"{dev}_vs_{dev}"
            if key not in r:
                continue
            if not within(r[key]):
                fails.append(f"{model}: {key} vuot nguong")
            if family == "dl" and r["best_epoch"][f"{dev}_1"] != r["best_epoch"][f"{dev}_2"]:
                fails.append(f"{model}: {dev} best epoch khac nhau giua 2 lan")
        if family == "lightgbm" and len(set(r["best_iteration"])) != 1:
            fails.append(f"{model}: best_iteration khac nhau giua 2 lan: {r['best_iteration']}")
        if "cpu_vs_cpu" not in r:
            fails.append(f"{model}: thieu cpu_vs_cpu")
        if family == "dl" and host == "colab" and "cuda_vs_cuda" not in r:
            fails.append(f"{model}: tren Colab can CUDA nhung khong co")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=["dl", "lightgbm"])
    project, models = load_project_config(), load_all_model_configs()
    tol = project["determinism"]["repro_test"]
    ap.add_argument("--max-epochs", type=int, default=tol["max_epochs"],
                    help=f"1..{tol['max_epochs']} (determinism.repro_test.max_epochs)")
    args = ap.parse_args()
    if not 1 <= args.max_epochs <= tol["max_epochs"]:                 # kiem tra truoc khi nap du lieu/huan luyen
        ap.error(f"--max-epochs phai trong [1, {tol['max_epochs']}], nhan {args.max_epochs}")
    from btl7.repro import runtime_fingerprint
    from btl7.runner import detect_host
    host = detect_host()
    if args.family == "dl" and host == "colab":
        import torch
        if not torch.cuda.is_available():                            # kiem truoc khi nap du lieu / huan luyen
            print("FAIL: tren Colab can CUDA (torch.cuda.is_available() = False)")
            return 1
    res = check_dl(project, models, args.max_epochs) if args.family == "dl" else check_lightgbm(project, models)
    fails = gate(res, tol, args.family, host)
    ok = not fails
    device = "cuda" if args.family == "dl" and host == "colab" else None
    report = {"n": N, "seed": SEED, "eval_set": "clean_val", "tolerance": tol, "passed": ok, "fails": fails,
              "results": res, "host": host, "runtime": runtime_fingerprint(device),
              **({"max_epochs": args.max_epochs} if args.family == "dl" else {})}
    out = ROOT / project["paths"]["env_dir"] / f"repro_check_{args.family}{'' if host == 'local_m2' else '_' + host}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
