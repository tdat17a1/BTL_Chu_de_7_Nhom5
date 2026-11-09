"""Linear probe E9 (PROJECT_SPEC muc 6.3): tach tap, chon alpha chi theo val, encoder doi chung."""

import numpy as np
import pytest

from btl7.probe import ALPHAS, probe_splits, r2, ridge_probe


def test_splits_disjoint_exclude_encoder_rows_and_deterministic():
    enc = np.arange(0, 1000, 2)
    sizes = {"probe_train": 200, "probe_val": 100, "probe_test": 150}
    a = probe_splits(2000, enc, seed=1, sizes=sizes)
    b = probe_splits(2000, enc, seed=1, sizes=sizes)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert {k: len(v) for k, v in a.items()} == sizes
    rows = np.concatenate(list(a.values()))
    assert len(np.unique(rows)) == len(rows) and not np.isin(rows, enc).any() and rows.max() < 2000
    assert not np.array_equal(a["probe_train"], probe_splits(2000, enc, seed=2, sizes=sizes)["probe_train"])


def test_r2_matches_definition():
    y = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 7.0]])
    assert np.allclose(r2(y, y), 1.0)
    assert np.allclose(r2(y, np.tile(y.mean(axis=0), (3, 1))), 0.0)


def test_ridge_probe_selects_alpha_on_val_only():
    """Thay doi probe_test khong duoc doi alpha da chon; target tuyen tinh -> R2 cao, target nhieu -> R2 ~ 0."""
    rng = np.random.default_rng(0)
    Z = {k: rng.normal(size=(n, 5)) for k, n in (("probe_train", 2000), ("probe_val", 1000), ("probe_test", 1000))}
    T = {k: np.column_stack([z @ np.arange(1, 6) + 0.1 * rng.normal(size=len(z)), rng.normal(size=len(z))])
         for k, z in Z.items()}
    out = ridge_probe(Z, T)
    assert out["r2_test"][0] > 0.99 and abs(out["r2_test"][1]) < 0.02
    assert all(a in ALPHAS for a in out["alpha"])
    T2 = {**T, "probe_test": rng.normal(size=T["probe_test"].shape)}
    assert ridge_probe(Z, T2)["alpha"] == out["alpha"]


def test_random_init_encoder_matches_train_dl_initialisation():
    """Doi chung random_init_encoder = trong so ban dau cua train_dl (manual_seed roi build_model), che do eval."""
    torch = pytest.importorskip("torch")
    from btl7.models_dl import build_model
    from btl7.probe import encoder, representation

    hp, fixed = {"depth": 2, "width": 16, "dropout": 0.3}, {}
    a = encoder(hp, fixed, d_in=21, seed=3)
    torch.manual_seed(3)
    b = build_model("mlp", 21, hp, fixed)
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    assert not a.training
    X = np.random.default_rng(0).normal(size=(10, 21)).astype(np.float32)
    rep = representation(a, X)
    assert rep.shape == (10, 16) and (rep >= 0).all() and np.array_equal(rep, representation(a, X))


def test_sensitivity_filter_drops_rarely_active_column_but_locked_protocol_keeps_all():
    """R12-H2: bo loc chi chay khi goi tuong minh (phan tich do nhay); mac dinh giu moi cot nhu protocol khoa."""
    rng = np.random.default_rng(0)
    Z = {k: rng.normal(size=(n, 4)) for k, n in (("probe_train", 2000), ("probe_val", 1000), ("probe_test", 1000))}
    T = {k: (z @ np.array([1.0, 2.0, 0.0, 0.0]))[:, None] for k, z in Z.items()}
    rare = {k: np.zeros((len(z), 1)) for k, z in Z.items()}
    rare["probe_train"][0, 0] = 1e-6
    rare["probe_val"][:5, 0] = rare["probe_test"][:5, 0] = 1.0
    Zr = {k: np.hstack([Z[k], rare[k]]) for k in Z}
    out = ridge_probe(Zr, T, min_active=1e-3)                       # phan tich do nhay
    assert out["dims_used"] == 4 and out["dims_total"] == 5
    assert out["r2_test"] == ridge_probe(Z, T)["r2_test"] and out["r2_test"][0] > 0.99
    locked = ridge_probe(Zr, T)                                     # protocol khoa: khong loc cot nao
    assert locked["dims_used"] == locked["dims_total"] == 5
