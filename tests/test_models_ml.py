"""Mo hinh ML tren du lieu gia. LogReg/RF chay trong phien chinh; LightGBM chay trong tien trinh pytest con
(tests/lightgbm_cases.py) vi lightgbm + torch da luong trong cung tien trinh gay segfault."""

import numpy as np
import pytest

from btl7.config import load_all_model_configs
from btl7.models_ml import FITTERS


def _data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = ((X[:, 0] * X[:, 1] + 0.3 * X[:, 2] + rng.normal(scale=0.5, size=n)) > 0).astype(np.int8)
    return X, y


@pytest.mark.parametrize("name", ["logreg", "random_forest"])
def test_ml_models_fit_predict_and_are_deterministic(name, tmp_path):
    cfg = load_all_model_configs()[name]
    X, y = _data()
    Xv, yv = _data(800, seed=1)
    kw = dict(hp=cfg["defaults"], cfg=cfg, X=X, y=y, seed=7, n=len(X), X_val=Xv, y_val=yv)
    a, b = FITTERS[name](**kw), FITTERS[name](**kw)
    pa, pb = a.predict_proba(Xv), b.predict_proba(Xv)
    assert pa.dtype == np.float32 and pa.shape == (800,) and ((pa >= 0) & (pa <= 1)).all()
    assert np.max(np.abs(pa - pb)) <= 1e-6
    saved = a.save(tmp_path)
    assert all((tmp_path / f).exists() for f in saved)
    assert a.info["early_stopping_enabled"] is False and a.info["checkpoint_rule"] == "final_fit"   # R6-L1


def test_lightgbm_cases_in_separate_process():
    import subprocess
    import sys

    from btl7.config import ROOT

    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/lightgbm_cases.py"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    assert " passed" in r.stdout and "failed" not in r.stdout
