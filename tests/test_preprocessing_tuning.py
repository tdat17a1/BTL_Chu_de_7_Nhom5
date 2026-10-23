"""Tien xu ly chi fit tren train (leakage) va sinh cau hinh tuning."""

import numpy as np
import pytest

from btl7.config import load_all_model_configs, load_project_config
from btl7.preprocessing import fit_transform_sets
from btl7.tuning import anchor_for, select_best, trial_configs


@pytest.mark.parametrize("kind", ["standard", "quantile"])
def test_preprocessor_fits_on_train_only(kind):
    project = load_project_config()
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(2000, 3)).astype(np.float32)
    X_eval = rng.normal(loc=50.0, scale=9.0, size=(500, 3)).astype(np.float32)   # phan phoi rat khac train
    pre, Xt, out = fit_transform_sets(kind, 0, project, X_train, {"clean_val": X_eval})
    pre_train_only, _, _ = fit_transform_sets(kind, 0, project, X_train, {})
    np.testing.assert_array_equal(out["clean_val"], pre_train_only.transform(X_eval).astype(np.float32))
    if kind == "standard":
        np.testing.assert_allclose(pre.mean_, X_train.mean(0), rtol=1e-6)
        assert np.abs(out["clean_val"].mean(0)).min() > 10       # neu fit tren eval, trung binh se ~0
    assert Xt.dtype == np.float32 and out["clean_val"].dtype == np.float32


def test_none_preprocessing_is_identity():
    X = np.arange(6, dtype=np.float64).reshape(2, 3)
    _, Xt, _ = fit_transform_sets("none", 0, load_project_config(), X, {})
    np.testing.assert_array_equal(Xt, X.astype(np.float32))


def test_trial_configs_are_reproducible_and_inside_space():
    models = load_all_model_configs()
    for name, cfg in models.items():
        a, b = trial_configs(cfg, 2026), trial_configs(cfg, 2026)
        assert a == b and len(a) == cfg["tuning"]["trials"] and a[0] == cfg["defaults"]
        for hp in a:
            for k, spec in cfg["search_space"].items():
                v = hp[k]
                assert (v in spec["values"]) if spec["dist"] == "choice" else (spec["low"] <= v <= spec["high"]), (name, k, v)
    assert [c["C"] for c in trial_configs(models["logreg"], 2026)] == [1.0, 0.01, 0.1, 10.0]


def test_select_best_tie_break_and_anchor_rule():
    res = [{"trial": 0, "clean_val_auc": 0.8, "clean_val_log_loss": 0.5, "hp": {}},
           {"trial": 1, "clean_val_auc": 0.8, "clean_val_log_loss": 0.4, "hp": {}},
           {"trial": 2, "clean_val_auc": 0.8, "clean_val_log_loss": 0.4, "hp": {}}]
    assert select_best(res)["trial"] == 1
    mlp = load_all_model_configs()["mlp"]
    assert anchor_for(100_000, mlp) == 10_000 and anchor_for(300_000, mlp) == 1_000_000
