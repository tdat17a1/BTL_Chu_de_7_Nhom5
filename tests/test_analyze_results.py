"""scripts/analyze_results.py: ghep cap E3/E4/E7 dung khoa (model, n, seed) cho H1-H5 (du lieu tong hop)."""

import importlib.util

import numpy as np

from btl7.config import ROOT


def _mod():
    spec = importlib.util.spec_from_file_location("ar", ROOT / "scripts" / "analyze_results.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows():
    rows, n3 = [], (1000, 3000, 10000, 30000, 100000, 300000, 1000000, 3000000)
    prep = {"lightgbm": "none", "mlp": "standard", "resnet_mlp": "standard"}
    for m in ("lightgbm", "mlp", "resnet_mlp"):
        e3 = {}
        for n in n3:
            for s in (range(5) if n <= 10000 else range(3)):
                gap = (0.01 + 0.0004 * s) * (np.log10(n) - 4.5) if m != "lightgbm" else 0.0   # DL kem n nho, hon n lon
                e3[n, s] = 0.8 + gap + 0.0005 * s
                rows.append({"experiment": "E3", "model": m, "feature_set": "all", "preprocessing": prep[m],
                             "variant": "tuned", "n": n, "seed": s, "clean_test_roc_auc": e3[n, s]})
        for n in (10000, 100000, 1000000):
            for s in range(3):
                x = np.log10(n)
                dfe = 0.1 - (0.012 + 0.0005 * s) * x if m == "mlp" else 0.03 + 0.0002 * s * x   # dFE_MLP giam theo n
                rows.append({"experiment": "E4", "model": m, "feature_set": "low", "preprocessing": prep[m],
                             "variant": "tuned", "n": n, "seed": s, "clean_test_roc_auc": e3[n, s] - dfe})
    return rows


def test_hypotheses_pair_by_model_n_seed():
    ar = _mod()
    hyp = ar.hypotheses(ar.index(_rows()), 2026)
    assert hyp["H1"]["confirmed"] and hyp["H2"]["confirmed_exploratory"]
    assert hyp["H2"]["n_values"] == [1000, 3000, 10000, 30000, 100000, 300000, 1000000, 3000000]
    assert 1e4 < hyp["H2"]["n_star"]["n_star"] < 1e5
    assert hyp["H3"]["verdict"] == "xac_nhan_tham_do"
    assert hyp["H5"] == {"status": "thieu_du_lieu"}                      # chua co E7


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_official_analysis_steps_refuse_dirty_code(monkeypatch, tmp_path):
    """R12-M4: analyze_results, freeze_e10, run_error_analysis chinh thuc tu choi code ban."""
    import sys

    dirty = lambda root, paths: {"git_head": "a" * 40, "git_dirty": True, "git_dirty_files": ["btl7/x.py"]}
    sha = "b" * 40
    for name, argv in (("analyze_results", ["--expected-commit", sha]), ("freeze_e10", ["--expected-commit", sha]),
                       ("run_error_analysis", [])):
        mod = _script(name)
        monkeypatch.setattr(mod, "git_code_state", dirty)
        monkeypatch.setattr(sys, "argv", [name, *argv])
        assert mod.main() == 1, name


def test_h5_contrasts_are_paired_and_directed():
    ar = _mod()
    rows = [{"experiment": "E7", "model": "mlp", "feature_set": "all", "preprocessing": p, "variant": "tuned",
             "n": 10000, "seed": s, "clean_test_roc_auc": base + 0.001 * s}
            for p, base in (("none", 0.74), ("standard", 0.76), ("quantile", 0.77)) for s in range(3)]
    c = [r for r in ar.h5_contrasts(ar.index(rows)) if r["model"] == "mlp" and r["n"] == 10000]
    got = {r["contrast"]: round(r["mean"], 6) for r in c}
    assert got == {"standard - none": 0.02, "quantile - none": 0.03, "quantile - standard": 0.01}
