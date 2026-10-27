"""Thuc thi MOT run trong tien trinh hien tai (PROJECT_SPEC muc 10; config.json -> artifacts, provenance, benchmark).

Goi tu `scripts/run_experiment.py --run-id ...`; moi run mot tien trinh. Module nay chi import torch hoac
lightgbm tuy ho mo hinh cua run (khong bao gio ca hai).
"""

from __future__ import annotations

import csv
import json
import logging
import os
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from btl7.artifacts import MANIFEST_COLUMNS, group_fingerprints, validate_run, write_completion
from btl7.config import (
    ROOT, config_hash, feature_schema_digest, load_all_experiments, load_all_model_configs,
    load_project_config, resolve_feature_set,
)
from btl7.data import feature_indices, load_processed, sha256_file, subset_digest, train_indices
from btl7.metrics import choose_threshold, eval_metrics, roc_auc
from btl7.preprocessing import fit_transform_sets
from btl7.repro import (
    PeakMemory, check_run_allowed, environment_snapshot, git_code_state, runtime_fingerprint, set_seeds,
)
from btl7.tuning import anchor_for, trial_configs

FORBIDDEN_KEYS = {"val_auc", "test_auc", "val_loss", "test_loss", "val_accuracy", "test_accuracy"}


# ----------------------------------------------------------------------------------------------- tra cuu
def load_matrix_row(run_id: str) -> dict:
    with open(ROOT / "configs" / "run_matrix.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["run_id"] == run_id:
                row["n"], row["seed"] = int(row["n"]), int(row["seed"])
                row["official"], row["optional"] = row["official"] == "True", row["optional"] == "True"
                return row
    raise KeyError(f"run_id khong co trong configs/run_matrix.csv: {run_id}")


def find_variant(row: dict) -> dict:
    exp = {e["id"]: e for e in load_all_experiments()}[row["experiment"]]
    for b_idx, block in enumerate(exp.get("blocks", [])):
        if block.get("name", f"{exp['id']}_b{b_idx}") != row["block"]:
            continue
        if block["variants"] == "trials":
            return {"name": row["variant"], "hp_source": row["hp_source"], "overrides": {}}
        for v in block["variants"]:
            if v["name"] == row["variant"]:
                return v
    raise KeyError(f"Khong tim thay variant {row['variant']} trong {row['block']}")


def tuned_hp(model: str, feature_set: str, anchor: int) -> dict:
    path = ROOT / "results" / "tuning" / model / feature_set / f"n{anchor}.json"
    if not path.exists():
        raise FileNotFoundError(f"Chua co ket qua tuning: {path.relative_to(ROOT)} (chay E2 truoc)")
    return json.loads(path.read_text(encoding="utf-8"))["best"]["hp"]


def detect_host() -> str:
    """Host tu dau hieu runtime that, KHONG tu bien moi truong tuy y (review R8-H1).
    local_m2: macOS arm64. colab: Linux + /content + (bien COLAB_RELEASE_TAG hoac goi google.colab cua runtime)."""
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "local_m2"
    if platform.system() == "Linux" and Path("/content").is_dir():
        colab_pkg = any(Path("/usr/local/lib").glob("python3*/dist-packages/google/colab"))
        if os.environ.get("COLAB_RELEASE_TAG") or colab_pkg:
            return "colab"
    return f"unknown:{platform.node()}"


def is_tuning(row: dict, project: dict | None = None) -> bool:
    """Run tuning (E2) KHONG nhan chi so test: chi danh gia clean_val (+ val_original de bao cao)."""
    project = project or load_project_config()
    return row["experiment"] in project["artifacts"]["metrics_schema"]["tuning_exception"]["experiments"]


def validate_metrics(m: dict, project: dict, tuning: bool) -> None:
    """Kiem tra metrics.json theo artifacts.metrics_schema (v1). Run tuning: chi tap val (ngoai le muc 7)."""
    schema = project["artifacts"]["metrics_schema"]
    exc = schema["tuning_exception"]
    req = exc["required"] if tuning else schema["eval_sets"]["required"]
    allowed = set(schema["eval_sets"]["required"]) | set(schema["eval_sets"]["optional"])
    missing = [k for k in [*schema["other_required"], "eval_sets", "selection"] if k not in m]
    missing += [k for k in req if k not in m["eval_sets"]]
    if missing:
        raise ValueError(f"metrics.json thieu khoa: {missing}")
    if set(m["eval_sets"]) - allowed or (tuning and set(exc["forbidden"]) & set(m["eval_sets"])):
        raise ValueError(f"tap danh gia khong hop le: {sorted(m['eval_sets'])}")
    sel = m["selection"]
    if sel.get("selection_set") != "clean_val" or sel["threshold"]["source"] != "clean_val":
        raise ValueError("selection_set va nguon nguong phai la clean_val")
    rules = {"clean_val roc_auc": {"best_clean_val_auc", "best_iteration_clean_val_auc"},
             "disabled": {"last_epoch", "final_fit"}}
    if sel.get("checkpoint_rule") not in rules.get(sel.get("early_stopping_metric"), set()):
        raise ValueError(f"early_stopping_metric/checkpoint_rule khong hop le: {sel.get('early_stopping_metric')}, "
                         f"{sel.get('checkpoint_rule')}")
    fields = set(schema["eval_sets"]["per_set_fields"])
    for name, es in m["eval_sets"].items():
        if set(es) != fields or set(es["metrics"]) != set(schema["eval_sets"]["per_set_fields"]["metrics"]):
            raise ValueError(f"truong cua {name} khong dung schema")

    def walk(o):
        for k, v in (o.items() if isinstance(o, dict) else []):
            if k in FORBIDDEN_KEYS:
                raise ValueError(f"khoa mo ho bi cam: {k}")
            walk(v)
    walk(m)


def check_dl_device(host: str, device: str, project: dict) -> None:
    """DL phai chay dung thiet bi cua host (compute.required_dl_device); khong am tham roi ve CPU."""
    need = project["compute"]["required_dl_device"].get(host)
    if need and device != need:
        raise RuntimeError(f"DL tren host {host} can thiet bi {need}, dang co {device}")


def check_host_allowed(policy: str, host: str) -> None:
    """host_policy trong ma tran: local / local_m2_only chi chay tren M2; local_or_colab (n >= 3M) them Colab;
    colab_only (E2) chi Colab."""
    allowed = {"local": {"local_m2"}, "local_m2_only": {"local_m2"}, "local_or_colab": {"local_m2", "colab"},
               "colab_only": {"colab"}}[policy]
    if host not in allowed:
        raise RuntimeError(f"host {host} khong duoc phep cho host_policy={policy}")


# ----------------------------------------------------------------------------------------------- resolve
def data_sha256(project: dict) -> str:
    """sha256 cua X.npy (data/processed/checksums.json) ghi vao resolved config."""
    return json.loads((ROOT / project["paths"]["processed_dir"] / "checksums.json").read_text())["X.npy"]


def _value_allowed(spec: dict, value) -> bool:
    if "choice" in spec:                                           # so sanh ca kieu: True khong khop 1, "off" khong khop "of"
        return any(type(value) is type(c) and value == c for c in spec["choice"])
    lo, hi = spec["float_range"]
    return isinstance(value, (int, float)) and not isinstance(value, bool) and lo <= value < hi


def override_group(model: str, cfg: dict, key: str, value, overrides: dict, project: dict) -> str:
    """Nhom cua mot override theo config.json -> experiment_overrides ('hp' | 'fixed' | 'training'); sai -> ValueError."""
    if key in cfg["search_space"]:
        return "hp"
    schema = project["experiment_overrides"]
    for group in ("fixed", "training"):
        if key in schema[group]:
            spec = schema[group][key]
            if model not in spec["models"]:
                raise ValueError(f"override {key} khong ap dung cho mo hinh {model}")
            if not _value_allowed(spec, value):
                raise ValueError(f"override {key}={value!r} ngoai gia tri cho phep")
            for req_key, req_val in spec.get("requires", {}).items():
                if overrides.get(req_key, cfg["fixed"].get(req_key)) != req_val:
                    raise ValueError(f"override {key} can {req_key}={req_val}")
            return group
    raise ValueError(f"override khong co trong schema (search_space / experiment_overrides): {key}")


def resolve(row: dict, project: dict, models: dict) -> dict:
    cfg = models[row["model"]]
    variant = find_variant(row)
    src = row["hp_source"]
    if src == "default":
        hp = dict(cfg["defaults"])
    elif src == "sampled":
        hp = dict(trial_configs(cfg, project["seeds"]["tune"])[int(row["variant"].split("_")[1])])
    elif src == "tuned":
        hp = dict(tuned_hp(row["model"], "all", anchor_for(row["n"], cfg)))
    elif src == "tuned_low":
        hp = dict(tuned_hp(row["model"], "low", 1_000_000))
    else:
        raise ValueError(f"hp_source khong ho tro: {src}")
    fixed = {k: v for k, v in cfg["fixed"].items()}
    training = dict(cfg["training"])
    overrides = variant.get("overrides", {})
    for key, value in overrides.items():
        group = override_group(row["model"], cfg, key, value, overrides, project)
        if group == "hp":
            hp[key] = value
        elif group == "training":                                  # early_stopping: "off" (da kiem tra gia tri)
            training["early_stopping_enabled"] = False
        else:
            fixed[key] = value
    if cfg["family"] == "dl":
        fixed.setdefault("init", cfg["architecture"].get("init", "pytorch_default"))
    tuning = is_tuning(row, project)
    return {
        "run_id": row["run_id"], "experiment": row["experiment"], "block": row["block"], "model": row["model"],
        "family": cfg["family"], "feature_set": row["feature_set"],
        "features": resolve_feature_set(row["feature_set"], project), "feature_schema_sha256": feature_schema_digest(),
        "n": row["n"], "seed": row["seed"], "preprocessing": row["preprocessing"], "variant": variant["name"],
        "hp_source": src, "hp": hp, "fixed": fixed, "training": training,
        "instrumentation": variant.get("instrumentation", []), "official": row["official"],
        "eval_sets": ["clean_val", "val_original"] if tuning else ["clean_val", "val_original", "clean_test", "test_original"],
        "selection_set": "clean_val", "determinism": project["determinism"], "spec_version": project["spec_version"],
        "data_sha256": data_sha256(project),
    }


def eval_indices(r: dict, project: dict) -> tuple[dict, dict]:
    """Chi so tuyet doi cua cac split va mat na sach can cho run. Run tuning: KHONG co split test, KHONG nap clean_test."""
    sp = project["splits"]
    forbidden = set(project["artifacts"]["metrics_schema"]["tuning_exception"]["forbidden"])
    if is_tuning(r, project) and forbidden & set(r["eval_sets"]):           # cong runtime (khong dung assert: -O bo qua)
        raise RuntimeError(f"run tuning khong duoc nhan tap test: {sorted(forbidden & set(r['eval_sets']))}")
    splits = {"val"} | ({"test"} if forbidden & set(r["eval_sets"]) else set())
    split_rows = {s: np.arange(sp[s]["start"], sp[s]["stop"]) for s in sorted(splits)}
    clean = {k: np.load(ROOT / v) for k, v in project["eval_sets"]["files"].items() if k in r["eval_sets"]}
    return split_rows, clean


def selection_block(info: dict, threshold: float, cv_acc: float) -> dict:
    """Muc selection cua metrics.json; early stopping tat (LR, RF, DL early_stopping_off) ghi 'disabled'."""
    return {"selection_set": "clean_val",
            "early_stopping_metric": "clean_val roc_auc" if info["early_stopping_enabled"] else "disabled",
            "checkpoint_rule": info["checkpoint_rule"],
            "best_epoch_or_iteration": info.get("best_epoch", info.get("best_iteration")),
            "threshold": {"value": threshold, "source": "clean_val", "objective": "max accuracy",
                          "clean_val_accuracy": cv_acc}}


def take(X, rows, feats) -> np.ndarray:
    """Mot ban sao float32 cua X[rows, feats] (khong tao ban trung gian toan bo 28 cot)."""
    full = list(feats) == list(range(X.shape[1]))
    return np.asarray(X[rows] if full else X[np.ix_(rows, feats)], dtype=np.float32)


def run_dir_for(r: dict) -> Path:
    return (ROOT / "results" / "runs" / r["experiment"] / r["model"] / r["feature_set"] / r["preprocessing"]
            / r["variant"] / f"n{r['n']}" / f"seed{r['seed']}")


# ----------------------------------------------------------------------------------------------- fit
def fit_model(r: dict, X_tr, y_tr, X_sel, y_sel, project: dict):
    """Fit tren train; tap lua chon (early stopping) la clean_val DA tien xu ly."""
    if r["family"] == "ml":
        from btl7.models_ml import FITTERS
        cfg = load_all_model_configs()[r["model"]]
        return FITTERS[r["model"]](hp=r["hp"], cfg={**cfg, "fixed": r["fixed"]}, X=X_tr, y=y_tr, seed=r["seed"],
                                   n=r["n"], X_val=X_sel, y_val=y_sel)
    from btl7.trainer import train_dl
    device = _device(project)
    return train_dl(r["model"], r["hp"], r["fixed"], r["training"], X_tr, y_tr, X_sel, y_sel, seed=r["seed"],
                    n=r["n"], device=device, threads=project["determinism"]["torch_cpu"]["num_threads"],
                    instrumentation=tuple(r["instrumentation"]))


def _device(project: dict):
    from btl7.trainer import pick_device
    return pick_device(project["compute"]["device_preference"])


def _device_memory_fn(r: dict, project: dict):
    """(loai, ham doc bo nho thiet bi) cho DL: MPS driver memory hoac CUDA max allocated; ML -> (None, None)."""
    if r["family"] != "dl":
        return None, None
    import torch
    kind = _device(project).type
    if kind == "mps":
        return "mps", torch.mps.driver_allocated_memory
    if kind == "cuda":
        return "cuda", torch.cuda.max_memory_allocated
    return None, None


def _timed_fit(r, X_tr, y_tr, X_sel, y_sel, project):
    if r["family"] == "dl":
        from btl7.trainer import synchronize
        synchronize(_device(project))
    t0 = time.perf_counter()
    fitted = fit_model(r, X_tr, y_tr, X_sel, y_sel, project)        # trainer dong bo MPS truoc khi tra ve
    return fitted, time.perf_counter() - t0


def fit_with_protocol(r, X_tr, y_tr, X_sel, y_sel, project, bench):
    """Khong benchmark: 1 fit tinh gio. E1 (bench): 1 warm-up KHONG tinh tren `warmup_n` dong dau cua tap con da sap
    xep, resolve voi n = warmup_n (quy tac batch/epoch/patience cua n do), roi `timed_repeats` fit tinh gio voi n muc
    tieu; tat ca trong cung tien trinh. Tra ve (mo hinh cua lan fit cuoi, danh sach thoi gian)."""
    fit_times = []
    if bench:
        w = min(bench["warmup_n"], len(X_tr))
        fit_model({**r, "n": w}, X_tr[:w], y_tr[:w], X_sel, y_sel, project)
    for _ in range(bench["timed_repeats"] if bench else 1):
        fitted, sec = _timed_fit(r, X_tr, y_tr, X_sel, y_sel, project)
        fit_times.append(sec)
    return fitted, fit_times


def existing_run_action(out: Path, run_id: str, project: dict, cfg_hash: str, expected_git_head) -> str:
    """'absent' (chua co, chay) | 'skip' (da hoan tat, hop le, cung config_hash, run chinh thuc cung commit dang chay);
    moi truong hop khac -> RuntimeError, khong ghi de (review R9-H1/H2, R10-H1)."""
    if not out.exists():
        return "absent"
    if not (out / "complete.json").exists():
        # Run moi khong bao gio de thu muc cuoi do dang (ghi o .inprogress roi rename), nen thu muc cuoi khong co
        # complete.json la run legacy (truoc hop dong nay, vd. E0/E1): giu nguyen, khong xoa.
        raise RuntimeError(f"{out} khong co complete.json (run legacy truoc hop dong complete.json); khong xoa, "
                           f"can xu ly tay (E1: configs/legacy/E1.json)")
    reason = validate_run(out, run_id, project, expected_git_head)
    if reason:
        raise RuntimeError(f"{out} da hoan tat nhung khong dung lai duoc ({reason}); can xu ly tay, khong ghi de")
    old = json.loads((out / "metrics.json").read_text())["config_hash"]
    if old != cfg_hash:
        raise RuntimeError(f"{out} da co run hop le voi config_hash khac ({old[:12]}); khong ghi de")
    return "skip"


def check_tuning_group(existing: dict, current: tuple) -> None:
    """Moi trial da hoan tat cua nhom phai cung (fingerprint, git_head) voi run sap chay."""
    other = {k for k in existing.values() if k != current}
    if other:
        raise RuntimeError(f"nhom tuning da co run tren runtime/commit khac: {sorted(map(str, other))}; "
                           f"hien tai {current}")


# ----------------------------------------------------------------------------------------------- run
def execute(run_id: str) -> dict:
    project, models = load_project_config(), load_all_model_configs()
    row = load_matrix_row(run_id)
    state = git_code_state(ROOT, project["provenance"]["code_paths"])
    check_run_allowed(state, official=row["official"])
    host = detect_host()
    check_host_allowed(row["host_policy"], host)
    r = resolve(row, project, models)
    r["config_hash"] = config_hash(r)
    device = _device(project).type if r["family"] == "dl" else None
    if device:
        check_dl_device(host, device, project)
    runtime = runtime_fingerprint(device)
    out = run_dir_for(r)
    expected_head = state["git_head"] if row["official"] else None
    if existing_run_action(out, run_id, project, r["config_hash"], expected_head) == "skip":
        return {"status": "skipped", "config_hash": r["config_hash"], "state": state}
    if is_tuning(r, project):                                          # mot nhom tuning = mot runtime + mot commit
        check_tuning_group(group_fingerprints(ROOT / "results", run_id, project),
                           (runtime["fingerprint_digest"], state["git_head"]))
    final, out = out, out.parent / f".{out.name}.inprogress"            # ghi vao thu muc tam, rename khi hoan tat
    if out.exists():                                                   # do dang cua lan chay truoc (bi ngat): xoa
        import shutil
        shutil.rmtree(out)
    out.mkdir(parents=True)
    done = out / "metrics.json"
    log = logging.getLogger(run_id)
    log.handlers.clear()
    handler = logging.FileHandler(out / "run.log", mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.info("run %s | hash %s | git %s dirty=%s", run_id, r["config_hash"][:12], state["git_head"], state["git_dirty"])

    set_seeds(r["seed"])
    proc = ROOT / project["paths"]["processed_dir"]
    sp = project["splits"]
    t_load = time.perf_counter()
    X, y = load_processed(proc)
    feats = feature_indices(r["feature_set"], project)
    perm_seed = r["seed"]                                               # E2: seed = seeds.tune (2026) trong ma tran
    idx_prefix = train_indices(r["n"], perm_seed, proc)                 # thu tu hoan vi (prefix long nhau)
    idx = np.sort(idx_prefix)
    X_tr = take(X, idx, feats)
    y_tr = np.asarray(y[idx], dtype=np.int8)
    split_rows, clean = eval_indices(r, project)
    raw_eval = {s: take(X, rows, feats) for s, rows in split_rows.items()}
    sub_n = min(r["n"], project["metrics"]["train_auc_subset_size"])
    raw_eval["train_subset"] = take(X, np.sort(idx_prefix[:sub_n]), feats)
    y_train_subset = np.asarray(y[np.sort(idx_prefix[:sub_n])], dtype=np.int8)
    load_seconds = time.perf_counter() - t_load

    t_pre = time.perf_counter()
    pre, X_tr_t, ev = fit_transform_sets(r["preprocessing"], r["seed"], project, X_tr, raw_eval)
    preprocess_seconds = time.perf_counter() - t_pre
    cv_local = clean["clean_val"] - sp["val"]["start"]
    X_sel, y_sel = ev["val"][cv_local], np.asarray(y[clean["clean_val"]], dtype=np.int8)

    bench = next((e.get("benchmark") for e in load_all_experiments() if e["id"] == r["experiment"]), None)
    mem_kind, mem_fn = _device_memory_fn(r, project)
    with PeakMemory(interval=0.2, extra=mem_fn) as mem:
        fitted, fit_times = fit_with_protocol(r, X_tr_t, y_tr, X_sel, y_sel, project, bench)
    preds = {s: fitted.predict_proba(ev[s]) for s in split_rows}
    t_pred = []
    sample = ev["val"][:100_000]
    fitted.predict_proba(sample)                                      # warm-up
    for _ in range(5):
        t0 = time.perf_counter()
        fitted.predict_proba(sample)
        t_pred.append((time.perf_counter() - t0) * 100_000 / len(sample))

    threshold, cv_acc = choose_threshold(y_sel, preds["val"][cv_local])
    eval_out = {}
    for name in r["eval_sets"]:
        split = "val" if "val" in name else "test"
        abs_idx = clean[name] if name in clean else split_rows[split]
        local = abs_idx - sp[split]["start"]
        labels = np.asarray(y[abs_idx], dtype=np.int8)
        eval_out[name] = {
            "rows": int(abs_idx.size), "label_counts": {"0": int((labels == 0).sum()), "1": int((labels == 1).sum())},
            "signal_ratio": float(labels.mean()), "index_digest": subset_digest(abs_idx),
            "mask_sha256": sha256_file(ROOT / project["eval_sets"]["files"][name]) if name in clean else None,
            "metrics": eval_metrics(labels, preds[split][local], threshold),
        }
    train_auc = roc_auc(y_train_subset, fitted.predict_proba(ev["train_subset"]))
    info = dict(fitted.info)
    train_log, grad_log = info.pop("train_log", []), info.pop("grad_norms", [])
    metrics = {
        "schema_version": project["artifacts"]["metrics_schema"]["version"], "run_id": r["run_id"],
        "config_hash": r["config_hash"], "host": detect_host(), "finished_utc": datetime.now(timezone.utc).isoformat(),
        "eval_sets": eval_out,
        "selection": selection_block(info, threshold, cv_acc),
        "train_auc_subset": {"rows": int(sub_n), "roc_auc": train_auc},
        "generalization_gap": train_auc - eval_out["clean_val"]["metrics"]["roc_auc"],
        "cost": {"fit_seconds": fit_times, "fit_seconds_median": statistics.median(fit_times),
                 "load_seconds": load_seconds, "preprocess_seconds": preprocess_seconds,
                 "predict_seconds_per_100k": statistics.median(t_pred),
                 "predict_seconds_per_100k_iqr": float(np.subtract(*np.percentile(t_pred, [75, 25]))),
                 "peak_rss_gb": mem.peak_rss / 1e9,
                 "peak_mps_driver_gb": mem.peak_extra / 1e9 if mem_kind == "mps" else None,
                 "peak_cuda_max_allocated_gb": mem.peak_extra / 1e9 if mem_kind == "cuda" else None,
                 "benchmark_protocol": bench},
        "model_info": info,
        "runtime": {"host": host, "fingerprint_digest": runtime["fingerprint_digest"]},
    }

    np.savez_compressed(out / "preds.npz", **{f"preds_{s}": preds[s] for s in split_rows})
    saved = list(fitted.save(out) or [])
    if r["preprocessing"] != "none":
        import joblib
        joblib.dump(pre, out / "preprocessor.joblib")
        saved.append("preprocessor.joblib")
    if train_log:
        with open(out / "train_log.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(train_log[0]))
            w.writeheader()
            w.writerows(train_log)
    if grad_log:
        with open(out / "grad_norms.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(grad_log[0]))
            w.writeheader()
            w.writerows(grad_log)
    (out / "rng_state.json").write_text(json.dumps({"seed": r["seed"], "subset_permutation_seed": perm_seed,
                                                    "subset_digest": subset_digest(idx)}, indent=2))
    resolved = {**r, "provenance": {**state, "subset_digest": subset_digest(idx), "host": metrics["host"],
                                    **environment_snapshot(), "runtime": runtime}}
    (out / "config.json").write_text(json.dumps(resolved, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    big = ["preds.npz", *saved]
    (out / "artifacts.json").write_text(json.dumps({f: sha256_file(out / f) for f in big if (out / f).exists()}, indent=2))
    validate_metrics(metrics, project, tuning=is_tuning(r, project))
    done.write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    log.info("xong: clean_val AUC %.5f | clean_test AUC %s | fit %.1fs",
             eval_out["clean_val"]["metrics"]["roc_auc"],
             f"{eval_out['clean_test']['metrics']['roc_auc']:.5f}" if "clean_test" in eval_out else "n/a", fit_times[-1])
    handler.close()
    log.removeHandler(handler)
    write_completion(out, run_id, r["config_hash"])                   # CUOI CUNG: danh dau run hoan tat
    reason = validate_run(out, run_id, project)
    if reason:
        raise RuntimeError(f"run vua ghi khong hop le: {reason}")
    os.replace(out, final)                                             # thu muc cuoi chi xuat hien khi da hoan tat
    return {"status": "ok", "config_hash": r["config_hash"], "state": state, "host": metrics["host"]}


def append_manifest(row: dict) -> None:
    path = ROOT / "results" / "manifest.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in MANIFEST_COLUMNS})

