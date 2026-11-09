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
