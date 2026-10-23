"""Mo hinh ML: Logistic Regression, Random Forest, LightGBM (configs/models/*.json).

`lightgbm` chi duoc import ben trong ham cua LightGBM; module nay KHONG import torch (PROJECT_SPEC muc 14).
Moi ham fit tra ve FittedModel: predict_proba(X) -> xac suat lop duong (float32), info, save(dir).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class FittedModel:
    predict_proba: object
    info: dict = field(default_factory=dict)
    save: object = None


def _clamp(value: int, n: int) -> int:
    """min(value, max(1, n // 20)) (training.clamp_rules)."""
    return int(min(value, max(1, n // 20)))


def fit_logreg(hp, cfg, X, y, seed, **_):
    from sklearn.linear_model import LogisticRegression

    fixed = {k: v for k, v in cfg["fixed"].items() if not k.endswith("_note")}
    model = LogisticRegression(C=hp["C"], random_state=seed, **fixed).fit(X, y)

    def save(d: Path):
        import joblib
        joblib.dump(model, d / "model.joblib")
        return ["model.joblib"]

    return FittedModel(lambda Z: model.predict_proba(Z)[:, 1].astype(np.float32),
                       {"n_iter": int(model.n_iter_[0]), "converged": bool(model.n_iter_[0] < cfg["fixed"]["max_iter"]),
                        "effective_hp": {"C": hp["C"]},
                        "early_stopping_enabled": False, "checkpoint_rule": "final_fit"}, save)


def fit_random_forest(hp, cfg, X, y, seed, n, **_):
    from sklearn.ensemble import RandomForestClassifier

    eff = {"max_depth": hp["max_depth"], "min_samples_leaf": _clamp(hp["min_samples_leaf"], n),
           "max_features": hp["max_features"]}
    model = RandomForestClassifier(random_state=seed, **cfg["fixed"], **eff).fit(X, y)

    def save(d: Path):
        if n > 100_000:                       # artifacts.random_forest_exception: chi luu khi n <= 100k
            return []
        import joblib
        joblib.dump(model, d / "model.joblib", compress=3)
        return ["model.joblib"]

    return FittedModel(lambda Z: model.predict_proba(Z)[:, 1].astype(np.float32),
                       {"n_trees": len(model.estimators_), "effective_hp": eff,
                        "early_stopping_enabled": False, "checkpoint_rule": "final_fit"}, save)


def fit_lightgbm(hp, cfg, X, y, seed, n, X_val, y_val, **_):
    import lightgbm as lgb

    fixed = dict(cfg["fixed"])
    rounds, stop = fixed.pop("num_boost_round_max"), fixed.pop("early_stopping_rounds")
    eff = dict(hp)
    eff["min_child_samples"] = _clamp(hp["min_child_samples"], n)
    params = {**fixed, **eff, "seed": seed, "bagging_seed": seed, "feature_fraction_seed": seed, "data_random_seed": seed}
    train = lgb.Dataset(X, label=y, free_raw_data=True)
    valid = lgb.Dataset(X_val, label=y_val, reference=train)          # clean_val
    history: dict = {}
    booster = lgb.train(params, train, num_boost_round=rounds, valid_sets=[valid], valid_names=["clean_val"],
                        callbacks=[lgb.early_stopping(stop, first_metric_only=True, verbose=False),
                                   lgb.record_evaluation(history)])
    best = int(booster.best_iteration)

    def save(d: Path):
        booster.save_model(str(d / "model.txt"), num_iteration=best)
        return ["model.txt"]

    log = [{"iteration": i + 1, "clean_val_auc": float(a)} for i, a in enumerate(history["clean_val"]["auc"])]
    return FittedModel(lambda Z: booster.predict(Z, num_iteration=best).astype(np.float32),
                       {"best_iteration": best, "n_trees": best, "effective_hp": eff, "train_log": log,
                        "early_stopping_enabled": True, "checkpoint_rule": "best_iteration_clean_val_auc"}, save)


FITTERS = {"logreg": fit_logreg, "random_forest": fit_random_forest, "lightgbm": fit_lightgbm}
