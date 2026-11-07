"""Sinh cau hinh HP cho tuning (config.json -> tuning; configs/models/*.json -> search_space, tuning).

Trial 0 = defaults. Sampler random: numpy default_rng(tune_seed + crc32(ten mo hinh)); grid: duyet het values.
Cung chuoi ung vien cho moi anchor cua mot mo hinh. Module nay khong import torch/lightgbm.
"""

from __future__ import annotations

import zlib

import numpy as np


def _draw(spec: dict, rng: np.random.Generator):
    dist = spec["dist"]
    if dist == "choice":
        v = spec["values"][int(rng.integers(len(spec["values"])))]
        return v.item() if hasattr(v, "item") else v
    lo, hi = spec["low"], spec["high"]
    if dist == "uniform":
        return float(rng.uniform(lo, hi))
    if dist == "loguniform":
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    if dist == "int":
        return int(rng.integers(lo, hi + 1))
    if dist == "logint":
        return int(min(hi, max(lo, round(float(np.exp(rng.uniform(np.log(lo), np.log(hi))))))))
    raise ValueError(f"dist khong hop le: {dist}")


def trial_configs(model_cfg: dict, tune_seed: int) -> list[dict]:
    """Danh sach HP cho moi trial (do dai = tuning.trials)."""
    space, trials = model_cfg["search_space"], model_cfg["tuning"]["trials"]
    if model_cfg["tuning"]["sampler"] == "grid":
        (key, spec), = space.items()                          # grid hien chi dung cho mot tham so (logreg.C)
        values = list(spec["values"])
        default = model_cfg["defaults"][key]
        ordered = [default] + [v for v in values if v != default]
        return [{**model_cfg["defaults"], key: v} for v in ordered[:trials]]
    rng = np.random.default_rng(tune_seed + zlib.crc32(model_cfg["name"].encode()))
    configs = [dict(model_cfg["defaults"])]
    while len(configs) < trials:
        configs.append({k: _draw(spec, rng) for k, spec in space.items()})
    return configs


def select_best(results: list[dict]) -> dict:
    """results: [{trial, clean_val_auc, clean_val_log_loss, hp}]. Cao AUC; hoa -> log-loss thap; roi trial nho."""
    return sorted(results, key=lambda r: (-r["clean_val_auc"], r["clean_val_log_loss"], r["trial"]))[0]


def assert_single_host(results: list[dict]) -> str:
    """Moi trial cua cung (mo hinh, feature_set, anchor) phai chay tren cung host VA cung runtime fingerprint
    (config.json -> compute.colab_rules; review R8-H1): lech thiet bi (vd. MPS vs CPU ~1e-3 AUC) khong duoc lam
    doi trial thang. results: [{host, fingerprint_digest}]. Tra ve host; lech -> ValueError."""
    runtimes = sorted({(r["host"], r["fingerprint_digest"]) for r in results})
    if len(runtimes) != 1:
        raise ValueError(f"trial tuning chay tren nhieu host/runtime: {runtimes}")
    return runtimes[0][0]


def anchor_for(n: int, model_cfg: dict) -> int:
    """n <= 100000 dung anchor nho; n > 100000 dung anchor lon (config.json -> tuning.anchor_rule)."""
    small, large = model_cfg["tuning"]["anchors"]
    return small if n <= 100_000 else large


def summarize_group(trials: list[dict], planned: int, exempt: set[int]) -> dict:
    """Gop mot nhom tuning (mo hinh, feature_set, anchor). trials: [{trial, run_id, clean_val_auc,
    clean_val_log_loss, hp, host, fingerprint_digest, git_head}]. Tap trial phai DUNG bang {0..planned-1} tru
    exempt (config.json -> tuning.budget_exceptions); cung host/runtime va cung commit; chon bang select_best."""
    got = sorted(t["trial"] for t in trials)
    want = sorted(set(range(planned)) - set(exempt))
    if got != want:
        raise ValueError(f"tap trial {got} != ke hoach tru mien tru {want}")
    host = assert_single_host(trials)
    heads = {t["git_head"] for t in trials}
    if len(heads) != 1:
        raise ValueError(f"trial tuning tu nhieu commit: {sorted(heads)}")
    best = select_best(trials)
    return {"best": {k: best[k] for k in ("trial", "run_id", "hp", "clean_val_auc", "clean_val_log_loss")},
            "host": host, "fingerprint_digest": trials[0]["fingerprint_digest"], "git_head": heads.pop(),
            "trials_planned": planned, "trials_used": len(trials), "trials_exempt": sorted(exempt),
            "trials": sorted(trials, key=lambda t: t["trial"])}
