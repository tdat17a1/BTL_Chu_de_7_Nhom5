"""Nap va kiem tra cau hinh; sinh ma tran run tu configs/experiments/*.json.

Module nay chi dung thu vien chuan (khong import torch/lightgbm).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "configs" / "models"
EXPERIMENT_DIR = ROOT / "configs" / "experiments"

REQUIRED_MODEL_KEYS = {
    "name", "family", "implementation", "default_preprocessing",
    "limits", "fixed", "defaults", "search_space", "tuning", "training",
}
REQUIRED_DL_TRAINING_KEYS = {
    "batch_size_rule", "max_epochs_rule", "patience_rule",
    "early_stopping", "checkpoint_rule", "shuffle", "dtype",
}
DISTRIBUTIONS = {"uniform", "loguniform", "int", "logint", "choice"}
PREPROCESSING = {"none", "standard", "quantile"}
MATRIX_COLUMNS = [
    "run_id", "experiment", "block", "model", "feature_set", "n", "seed",
    "preprocessing", "variant", "hp_source", "official", "optional", "host_policy",
]


# Schema chuan, doc lap voi config.json: dung thu tu cot 1-28 theo mo ta UCI dataset 280
# ("lepton pT, lepton eta, lepton phi, missing energy magnitude, missing energy phi, jet 1 pt, ..., m_wwbb"),
# da doi chieu tren trang UCI ngay 21/10/2026.
CANONICAL_FEATURES = (
    "lepton_pT", "lepton_eta", "lepton_phi", "missing_energy_magnitude", "missing_energy_phi",
    "jet1_pt", "jet1_eta", "jet1_phi", "jet1_btag",
    "jet2_pt", "jet2_eta", "jet2_phi", "jet2_btag",
    "jet3_pt", "jet3_eta", "jet3_phi", "jet3_btag",
    "jet4_pt", "jet4_eta", "jet4_phi", "jet4_btag",
    "m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb",
)
N_LOW_LEVEL = 21


class SchemaError(ValueError):
    """Danh sach dac trung trong config khac schema chuan."""


def validate_feature_schema(project: dict) -> None:
    """low_level + high_level phai bang CHINH XAC CANONICAL_FEATURES (ca ten lan thu tu)."""
    feats = project["features"]
    if tuple(feats["low_level"]) != CANONICAL_FEATURES[:N_LOW_LEVEL]:
        raise SchemaError(f"features.low_level khac schema chuan: {feats['low_level']}")
    if tuple(feats["high_level"]) != CANONICAL_FEATURES[N_LOW_LEVEL:]:
        raise SchemaError(f"features.high_level khac schema chuan: {feats['high_level']}")


def feature_schema_digest(names=CANONICAL_FEATURES) -> str:
    """sha256 cua chuoi ten cot theo thu tu, dung de doi chieu schema giua metadata, audit va run."""
    return hashlib.sha256(",".join(names).encode("ascii")).hexdigest()


def load_json(path: Path | str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_project_config() -> dict:
    project = load_json(ROOT / "config.json")
    validate_feature_schema(project)
    return project


def load_model_config(name: str) -> dict:
    return load_json(MODEL_DIR / f"{name}.json")


def load_all_model_configs() -> dict[str, dict]:
    return {p.stem: load_json(p) for p in sorted(MODEL_DIR.glob("*.json"))}


def load_all_experiments() -> list[dict]:
    exps = [load_json(p) for p in sorted(EXPERIMENT_DIR.glob("*.json"))]
    return sorted(exps, key=lambda e: int(e["id"].lstrip("E")))


def config_hash(obj: dict) -> str:
    """SHA256 cua JSON chuan hoa (sap xep khoa) - dung cho resolved config cua run."""
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _in_space(value, spec: dict) -> bool:
    if spec["dist"] == "choice":
        return value in spec["values"]
    return spec["low"] <= value <= spec["high"]


def validate_model_config(cfg: dict) -> list[str]:
    """Tra ve danh sach loi schema; rong nghia la hop le."""
    errors = []
    missing = REQUIRED_MODEL_KEYS - cfg.keys()
    if missing:
        return [f"{cfg.get('name')}: thieu khoa {sorted(missing)}"]
    name = cfg["name"]
    if cfg["family"] not in {"ml", "dl"}:
        errors.append(f"{name}: family khong hop le")
    if cfg["default_preprocessing"] not in PREPROCESSING:
        errors.append(f"{name}: default_preprocessing khong hop le")
    for key, spec in cfg["search_space"].items():
        if spec.get("dist") not in DISTRIBUTIONS:
            errors.append(f"{name}.{key}: dist khong hop le")
            continue
        if spec["dist"] == "choice":
            if not spec.get("values"):
                errors.append(f"{name}.{key}: choice rong")
        elif not spec["low"] < spec["high"]:
            errors.append(f"{name}.{key}: low >= high")
        elif spec["dist"] in {"loguniform", "logint"} and spec["low"] <= 0:
            errors.append(f"{name}.{key}: thang log can low > 0")
    for key, value in cfg["defaults"].items():
        if key not in cfg["search_space"]:
            errors.append(f"{name}.{key}: default khong co trong search_space")
        elif not _in_space(value, cfg["search_space"][key]):
            errors.append(f"{name}.{key}: default {value} nam ngoai search_space")
    if cfg["family"] == "dl":
        missing_tr = REQUIRED_DL_TRAINING_KEYS - cfg["training"].keys()
        if missing_tr:
            errors.append(f"{name}: training thieu {sorted(missing_tr)}")
    tuning = cfg["tuning"]
    if tuning.get("sampler") not in {"grid", "random"} or tuning.get("trials", 0) < 1:
        errors.append(f"{name}: tuning.sampler/trials khong hop le")
    if any(a > cfg["limits"]["n_max"] for a in tuning.get("anchors", [])):
        errors.append(f"{name}: anchor tuning vuot n_max")
    return errors


def resolve_feature_set(name: str, project: dict) -> list[str]:
    """'all' | 'low' | 'high' | 'all_minus:<ten dac trung high-level>'."""
    feats = project["features"]
    if name.startswith("all_minus:"):
        drop = name.split(":", 1)[1]
        if drop not in feats["high_level"]:
            raise ValueError(f"all_minus chi ap dung cho dac trung high-level: {drop}")
        return [f for f in feats["low_level"] + feats["high_level"] if f != drop]
    groups = feats["feature_sets"][name]
    return [f for g in groups for f in feats[g]]


def _seeds_for(spec, n: int, project: dict) -> list[int]:
    seeds = project["seeds"]
    if spec == "eval":
        return seeds["eval_small"] if n < seeds["large_threshold"] else seeds["eval_large"]
    if spec == "tune":
        return [seeds["tune"]]
    return list(spec)


def _variants_for(spec, model_cfg: dict) -> list[dict]:
    if spec == "trials":
        trials = model_cfg["tuning"]["trials"]
        return [{"name": f"trial_{i:02d}", "hp_source": "default" if i == 0 else "sampled"}
                for i in range(trials)]
    return spec


def expand_experiment(exp: dict, project: dict, models: dict[str, dict]) -> list[dict]:
    rows = []
    colab_min = project["compute"]["colab_allowed_min_n"]
    for b_idx, block in enumerate(exp.get("blocks", [])):
        block_name = block.get("name", f"{exp['id']}_b{b_idx}")
        for model in block["models"]:
            mcfg = models[model]
            n_max = mcfg["limits"]["n_max"]
            sizes = mcfg["tuning"]["anchors"] if block["train_sizes"] == "anchors" else block["train_sizes"]
            preps = ([mcfg["default_preprocessing"]] if block["preprocessing"] == "model_default"
                     else block["preprocessing"])
            for n in sizes:
                if n > n_max:
                    raise ValueError(f"{exp['id']}/{block_name}: {model} tai n={n} vuot n_max={n_max}")
                for fs in block["feature_sets"]:
                    resolve_feature_set(fs, project)
                    for prep in preps:
                        if prep not in PREPROCESSING:
                            raise ValueError(f"{exp['id']}: preprocessing la {prep}")
                        for var in _variants_for(block["variants"], mcfg):
                            for seed in _seeds_for(block["seeds"], n, project):
                                run_id = f"{exp['id']}/{model}/{fs}/{prep}/{var['name']}/n{n}/seed{seed}"
                                rows.append({
                                    "run_id": run_id,
                                    "experiment": exp["id"],
                                    "block": block_name,
                                    "model": model,
                                    "feature_set": fs,
                                    "n": n,
                                    "seed": seed,
                                    "preprocessing": prep,
                                    "variant": var["name"],
                                    "hp_source": var["hp_source"],
                                    "official": exp.get("official", True),
                                    "optional": bool(block.get("optional") or mcfg.get("optional")),
                                    "host_policy": (exp["host"] if exp.get("host") in ("local_m2_only", "colab_only")
                                                    else "local_or_colab" if n >= colab_min else "local"),
                                })
    for pb in exp.get("probe_blocks", []):
        for seed in pb["seeds"]:
            for control in pb["controls"]:
                rows.append({
                    "run_id": f"{exp['id']}/probe/{pb['feature_set']}/standard/{control}/n{pb['train_size']}/seed{seed}",
                    "experiment": exp["id"], "block": f"{exp['id']}_probe", "model": "probe",
                    "feature_set": pb["feature_set"], "n": pb["train_size"], "seed": seed,
                    "preprocessing": "standard", "variant": control, "hp_source": "encoder_from_" + pb["encoder_experiment"],
                    "official": exp.get("official", True), "optional": False, "host_policy": "local",
                })
    return rows


def build_run_matrix() -> list[dict]:
    project = load_project_config()
    models = load_all_model_configs()
    rows = [r for exp in load_all_experiments() for r in expand_experiment(exp, project, models)]
    ids = [r["run_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("run_id bi trung trong ma tran")
    return rows
