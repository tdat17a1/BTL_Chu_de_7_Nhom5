"""Test LightGBM - chi chay trong tien trinh rieng (goi tu tests/test_models_ml.py). KHONG import torch o day."""

import sys

import numpy as np
import pytest

from btl7.config import load_all_model_configs
from btl7.models_ml import FITTERS


def _data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = ((X[:, 0] * X[:, 1] + 0.3 * X[:, 2] + rng.normal(scale=0.5, size=n)) > 0).astype(np.int8)
    return X, y


def test_lightgbm_fit_predict_deterministic(tmp_path):
    cfg = load_all_model_configs()["lightgbm"]
    X, y = _data()
    Xv, yv = _data(800, seed=1)
    kw = dict(hp=cfg["defaults"], cfg=cfg, X=X, y=y, seed=7, n=len(X), X_val=Xv, y_val=yv)
    a, b = FITTERS["lightgbm"](**kw), FITTERS["lightgbm"](**kw)
    pa, pb = a.predict_proba(Xv), b.predict_proba(Xv)
    assert pa.dtype == np.float32 and pa.shape == (800,) and ((pa >= 0) & (pa <= 1)).all()
    assert np.max(np.abs(pa - pb)) <= 1e-6
    assert all((tmp_path / f).exists() for f in a.save(tmp_path))
    assert "torch" not in sys.modules


def test_lightgbm_records_best_iteration_on_given_val():
    cfg = load_all_model_configs()["lightgbm"]
    X, y = _data()
    Xv, yv = _data(800, seed=1)
    m = FITTERS["lightgbm"](hp=cfg["defaults"], cfg=cfg, X=X, y=y, seed=0, n=len(X), X_val=Xv, y_val=yv)
    log = m.info["train_log"]
    assert 1 <= m.info["best_iteration"] <= len(log)
    assert m.info["early_stopping_enabled"] is True and m.info["checkpoint_rule"] == "best_iteration_clean_val_auc"
    best_auc = max(r["clean_val_auc"] for r in log)
    assert log[m.info["best_iteration"] - 1]["clean_val_auc"] == best_auc
    assert m.info["effective_hp"]["min_child_samples"] == min(cfg["defaults"]["min_child_samples"], len(X) // 20)
