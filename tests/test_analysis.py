"""Kiem tra ham thong ke tren du lieu gia nho (khong can du lieu that)."""

import numpy as np
import pytest

from btl7.analysis import (
    crossing_point, holm, n_star, one_sided_paired_p, per_seed_slopes, t_ci, trajectory_bootstrap,
)

N_VALUES = [1_000, 10_000, 100_000, 1_000_000]


def test_bootstrap_keeps_whole_seed_trajectories():
    # Moi seed co mot offset rieng; neu bootstrap tron gia tri giua cac seed o tung n,
    # se xuat hien hang khong trung voi bat ky hang goc nao.
    d = np.array([[0.0, 1.0, 2.0, 3.0], [10.0, 11.0, 12.0, 13.0], [20.0, 21.0, 22.0, 23.0]])
    boots = trajectory_bootstrap(d, n_boot=500, rng=np.random.default_rng(0))
    assert boots.shape == (500, 3, 4)
    original = {tuple(r) for r in d}
    assert all(tuple(row) in original for b in boots for row in b)


def test_per_seed_slopes_equal_weight_per_n():
    x = np.log10(N_VALUES)
    d = np.vstack([0.01 * x, -0.02 * x + 1.0])
    np.testing.assert_allclose(per_seed_slopes(N_VALUES, d), [0.01, -0.02], atol=1e-12)


def test_crossing_point_interpolates_in_log_n():
    assert crossing_point(N_VALUES, [-0.01, -0.005, 0.005, 0.01]) == pytest.approx(10 ** 4.5)
    assert crossing_point(N_VALUES, [-0.01, -0.01, -0.01, -0.01]) is None


def test_n_star_reports_undetermined_without_crossing():
    d = -np.ones((3, 4))
    out = n_star(N_VALUES, d, n_boot=200, rng=np.random.default_rng(0))
    assert out["status"] == "khong_xac_dinh" and out["ci"] is None


def test_n_star_ci_contains_point_for_consistent_trajectories():
    base = np.array([-0.01, -0.005, 0.005, 0.01])
    d = np.vstack([base, base + 0.001, base - 0.001])
    out = n_star(N_VALUES, d, n_boot=500, rng=np.random.default_rng(0))
    assert out["status"] == "xac_dinh" and out["ci"][0] <= out["n_star"] <= out["ci"][1]


def test_holm_step_down():
    # alpha=0.05, m=3: nguong 0.0167, 0.025, 0.05 theo thu tu p tang dan
    assert holm([0.01, 0.02, 0.04]) == [True, True, True]
    assert holm([0.01, 0.03, 0.04]) == [True, False, False]   # 0.03 > 0.025 -> dung
    assert holm([0.04, 0.001, 0.02]) == [True, True, True]


def test_one_sided_p_direction_and_t_ci():
    negative = [-0.02, -0.03, -0.025, -0.022, -0.028]
    assert one_sided_paired_p(negative) < 0.001
    assert one_sided_paired_p([-x for x in negative]) > 0.999
    mean, lo, hi = t_ci(negative)
    assert lo < mean < hi < 0


def test_h1_decision_holm_over_n():
    from btl7.analysis import h1_decision

    clear = [-0.02, -0.025, -0.03, -0.022, -0.028]
    out = h1_decision({1000: clear, 3000: clear, 10000: [-0.01, 0.02, -0.005, 0.01, 0.0]})
    assert out["per_n"][1000]["holm_reject"] and not out["per_n"][10000]["holm_reject"] and not out["confirmed"]
    assert h1_decision({1000: clear, 3000: clear, 10000: clear})["confirmed"]


def test_h2_h3_h5_decisions():
    from btl7.analysis import h2_decision, h3_decision, h5_decision

    n = [1e3, 1e4, 1e5, 1e6]
    rising = np.array([[-0.03, -0.01, 0.01, 0.03], [-0.031, -0.012, 0.009, 0.028], [-0.029, -0.011, 0.012, 0.031]])
    out = h2_decision(n, rising, n_boot=200, rng=np.random.default_rng(0))
    assert out["confirmed_exploratory"] and out["n_star"]["status"] == "xac_dinh" and 1e4 < out["n_star"]["n_star"] < 1e5
    n3 = [1e4, 1e5, 1e6]
    dl = np.array([[0.05, 0.03, 0.01], [0.052, 0.031, 0.012], [0.049, 0.029, 0.011]])
    gb = np.array([[0.06, 0.058, 0.057], [0.061, 0.059, 0.056], [0.06, 0.057, 0.058]])
    assert h3_decision(n3, dl, gb)["verdict"] == "xac_nhan_tham_do"
    assert h3_decision(n3, gb + 0.0, gb)["verdict"] != "xac_nhan_tham_do"
    big = {10000: [[0.70, 0.72, 0.75]] * 2 + [[0.70, 0.721, 0.749]], 100000: [[0.70, 0.73, 0.76]] * 3}
    small = {k: [[0.80, 0.801, 0.802], [0.80, 0.8005, 0.801], [0.80, 0.80, 0.8015]] for k in big}
    res = h5_decision(big, small)
    assert res["confirmed_exploratory"] and not h5_decision(small, big)["confirmed_exploratory"]
