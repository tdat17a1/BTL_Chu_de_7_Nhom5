"""Mo hinh va vong huan luyen DL (CPU de kiem tra tat dinh)."""

import numpy as np
import pytest
import torch

from btl7.config import load_all_model_configs
from btl7.models_dl import build_model, count_params
from btl7.trainer import lr_at, rule_value, train_dl

CPU = torch.device("cpu")


def _data(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8)).astype(np.float32)
    y = ((X[:, 0] * X[:, 1] - X[:, 2] + 0.3 * rng.normal(size=n)) > 0).astype(np.float32)
    return X, y


def _cfg(name, **training_over):
    cfg = load_all_model_configs()[name]
    fixed = dict(cfg["fixed"])
    training = {**cfg["training"], "batch_size_rule": [{"n_max": None, "batch_size": 128}],
                "max_epochs_rule": [{"n_max": None, "max_epochs": 6}], "patience_rule": [{"n_max": None, "patience": 3}],
                **training_over}
    return dict(cfg["defaults"]), fixed, training


@pytest.mark.parametrize("name", ["mlp", "resnet_mlp"])
def test_forward_shape_and_features(name):
    hp, fixed, _ = _cfg(name)
    m = build_model(name, 8, hp, fixed).eval()
    x = torch.randn(5, 8)
    assert m(x).shape == (5,) and m.features(x).shape == (5, hp["width"])


def test_residual_flag_keeps_parameter_count():
    hp, fixed, _ = _cfg("resnet_mlp")
    on = build_model("resnet_mlp", 8, hp, {**fixed, "residual": True})
    off = build_model("resnet_mlp", 8, hp, {**fixed, "residual": False})
    assert count_params(on) == count_params(off)


def test_xavier_init_and_batchnorm_off():
    hp, fixed, _ = _cfg("mlp")
    torch.manual_seed(0)
    m = build_model("mlp", 8, hp, {**fixed, "init": "xavier_normal", "batch_norm": False})
    assert not any(isinstance(x, torch.nn.BatchNorm1d) for x in m.modules())
    assert all(float(l.bias.detach().abs().sum()) == 0 for l in m.modules() if isinstance(l, torch.nn.Linear))


@pytest.mark.parametrize("name", ["mlp", "resnet_mlp"])
def test_cpu_training_is_reproducible(name):
    hp, fixed, training = _cfg(name)
    X, y = _data(1500, 0)
    Xv, yv = _data(500, 1)
    a = train_dl(name, hp, fixed, training, X, y, Xv, yv, seed=3, n=1500, device=CPU, threads=2)
    b = train_dl(name, hp, fixed, training, X, y, Xv, yv, seed=3, n=1500, device=CPU, threads=2)
    pa, pb = a.predict_proba(Xv), b.predict_proba(Xv)
    assert np.max(np.abs(pa - pb)) <= 1e-6
    assert a.info["best_epoch"] == b.info["best_epoch"]


def test_checkpoint_is_best_clean_val_epoch_and_early_stopping_off_uses_last():
    hp, fixed, training = _cfg("mlp")
    X, y = _data(1500, 0)
    Xv, yv = _data(500, 1)
    m = train_dl("mlp", hp, fixed, training, X, y, Xv, yv, seed=0, n=1500, device=CPU, threads=2)
    aucs = [r["clean_val_auc"] for r in m.info["train_log"]]
    assert m.info["best_epoch"] == int(np.argmax(aucs)) + 1          # argmax lay epoch som nhat khi hoa
    from btl7.metrics import roc_auc
    assert roc_auc(yv, m.predict_proba(Xv)) == pytest.approx(max(aucs), abs=1e-6)
    off = train_dl("mlp", hp, fixed, {**training, "early_stopping_enabled": False}, X, y, Xv, yv, seed=0, n=1500,
                   device=CPU, threads=2)
    assert off.info["best_epoch"] == off.info["epochs_run"] == 6
    assert m.info["early_stopping_enabled"] is True and m.info["checkpoint_rule"] == "best_clean_val_auc"
    assert off.info["early_stopping_enabled"] is False and off.info["checkpoint_rule"] == "last_epoch"
    from btl7.runner import selection_block                          # R6-L1: metadata artifact khop hanh vi
    sel_off, sel_on = selection_block(off.info, 0.5, 0.6), selection_block(m.info, 0.5, 0.6)
    assert sel_off["early_stopping_metric"] == "disabled" and sel_off["checkpoint_rule"] == "last_epoch"
    assert sel_off["best_epoch_or_iteration"] == off.info["epochs_run"]
    assert sel_on["early_stopping_metric"] == "clean_val roc_auc" and sel_on["checkpoint_rule"] == "best_clean_val_auc"


def test_model_can_fit_signal():
    hp, fixed, training = _cfg("mlp")
    X, y = _data(3000, 0)
    m = train_dl("mlp", hp, fixed, training, X, y, X, y, seed=0, n=3000, device=CPU, threads=2)
    assert max(r["clean_val_auc"] for r in m.info["train_log"]) > 0.9


def test_lr_schedule_shapes():
    base, ratio = 1e-3, 0.01
    wc = [lr_at(s, 100, 10, base, ratio, "warmup_cosine") for s in range(100)]
    assert wc[0] == pytest.approx(base * ratio) and max(wc) == pytest.approx(base, rel=1e-3) and wc[-1] < wc[50]
    assert all(lr_at(s, 100, 10, base, ratio, "constant") == base for s in range(100))
    cos = [lr_at(s, 100, 0, base, ratio, "cosine") for s in range(100)]
    assert cos[0] == pytest.approx(base) and all(a >= b for a, b in zip(cos, cos[1:]))


def test_rules_follow_n():
    rules = load_all_model_configs()["mlp"]["training"]["batch_size_rule"]
    assert [rule_value(rules, n, "batch_size") for n in (1000, 30000, 300000, 10_000_000)] == [256, 256, 1024, 4096]
