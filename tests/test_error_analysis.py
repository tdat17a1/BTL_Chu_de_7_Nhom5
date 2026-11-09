"""E10: o bat dong 2x2, AUC theo bin, b-tag, loi tu tin cao, bootstrap ghep cap theo dong."""

import numpy as np

from btl7.error_analysis import (
    auc_by_bins, btag_count, confident_errors, confusion, disagreement_cells, ensemble, paired_bootstrap_auc,
)


def test_confusion_and_disagreement_cells():
    y = np.array([0, 0, 1, 1], np.int8)
    p_tree = np.array([0.2, 0.7, 0.8, 0.3])         # dung, sai, dung, sai
    p_dl = np.array([0.1, 0.4, 0.3, 0.9])           # dung, dung, sai, dung
    assert confusion(y, p_tree, 0.5) == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert disagreement_cells(y, p_tree, 0.5, p_dl, 0.5).tolist() == [0, 2, 1, 2]
    assert np.allclose(ensemble(p_tree, p_dl), (p_tree + p_dl) / 2)


def test_auc_by_bins_covers_all_rows():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    key = rng.normal(size=2000)
    rows = auc_by_bins(y, {"a": rng.random(2000)}, key, q=4)
    assert sum(r["rows"] for r in rows) == 2000 and len(rows) == 4


def test_btag_and_confident_errors():
    assert btag_count(np.array([[0, 1.09, 2.17, 0], [0, 0, 0, 0]])).tolist() == [2, 0]
    y = np.array([0, 0, 1, 1, 0], np.int8)
    p = np.array([0.99, 0.6, 0.01, 0.9, 0.1])       # sai: 0 (0.99), 1 (0.6), 2 (0.01)
    assert confident_errors(y, p, 0.5, top_frac=0.67).tolist() == [0, 2]


def test_paired_bootstrap_identical_models_is_zero():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = rng.random(500)
    out = paired_bootstrap_auc(y, p, p, 50, np.random.default_rng(0))
    assert out["diff"] == 0 and out["ci95"] == [0.0, 0.0]
