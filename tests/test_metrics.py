"""Kiem tra metric voi dinh nghia da khoa va voi sklearn."""

import numpy as np
import pytest
from sklearn import metrics as skm

from btl7.metrics import accuracy_at, brier, calibration_curve, choose_threshold, ece, eval_metrics, log_loss, roc_auc


@pytest.fixture
def yp():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = np.clip(0.3 * y + rng.uniform(0, 0.7, 2000), 0, 1).astype(np.float32)
    return y, p


def test_auc_logloss_brier_match_sklearn(yp):
    y, p = yp
    assert roc_auc(y, p) == pytest.approx(skm.roc_auc_score(y, p), abs=1e-12)
    assert log_loss(y, p) == pytest.approx(skm.log_loss(y, np.clip(p.astype(float), 1e-7, 1 - 1e-7)), abs=1e-9)
    assert brier(y, p) == pytest.approx(skm.brier_score_loss(y, p.astype(np.float64)), abs=1e-12)  # du an tinh o float64


def test_auc_handles_ties_with_average_rank():
    assert roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5


def test_ece_known_values_and_bin_edges():
    assert ece([0, 1], [0.0, 1.0]) == 0.0                     # 1.0 roi vao bin cuoi, khong tran
    assert ece([0, 0, 1, 1], [0.9, 0.9, 0.9, 0.9]) == pytest.approx(0.4)
    curve = calibration_curve([1, 0], [1.0, 1 / 15])         # 1/15 la canh trai cua bin 1
    assert curve["count"][1] == 1 and curve["count"][14] == 1


def test_threshold_maximizes_accuracy_with_ge_rule():
    y = np.array([0, 0, 1, 1])
    t, acc = choose_threshold(y, np.array([0.1, 0.4, 0.6, 0.9]))
    assert acc == 1.0 and t == 0.6                            # p >= 0.6 -> 1
    assert accuracy_at(y, [0.1, 0.4, 0.6, 0.9], t) == 1.0


def test_threshold_tie_break_closest_to_half_then_smaller():
    y = np.array([0, 1])
    t, _ = choose_threshold(y, np.array([0.2, 0.8]))         # ung vien dat acc=1: chi 0.8 (p>=0.8)
    assert t == 0.8
    y = np.array([1, 1])
    t, acc = choose_threshold(y, np.array([0.4, 0.6]))       # 0.4 va 0.6 cung acc... 0.4 -> 1.0, 0.6 -> 0.5
    assert t == 0.4 and acc == 1.0
    y = np.array([0, 1, 0, 1])
    t, acc = choose_threshold(y, np.array([0.3, 0.45, 0.55, 0.7]))   # 0.45 va 0.7 cung acc 0.75; |0.45-0.5| < |0.7-0.5|
    assert t == 0.45 and acc == 0.75


def test_threshold_brute_force_agreement(yp):
    y, p = yp
    t, acc = choose_threshold(y, p)
    accs = {float(u): accuracy_at(y, p, u) for u in np.unique(p)}
    assert acc == pytest.approx(max(accs.values()), abs=1e-12) and accs[t] == pytest.approx(acc, abs=1e-12)


def test_eval_metrics_keys_follow_schema(yp):
    y, p = yp
    assert set(eval_metrics(y, p, 0.5)) == {"roc_auc", "log_loss", "brier", "ece", "accuracy_at_threshold", "accuracy_at_0.5"}
