"""Kiem tra moi truong thuc su chay duoc, moi phan trong mot tien trinh rieng.

Dung: python scripts/env_check.py mps | cuda | lightgbm
Hai phan khong duoc chay chung tien trinh (xung dot libomp, PROJECT_SPEC muc 14).
Thoat voi ma khac 0 neu kiem tra that bai.
"""

import sys

import numpy as np


def check_mps() -> None:
    import torch

    assert torch.backends.mps.is_available(), "MPS khong kha dung"
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(1024, 28, generator=gen)
    w = torch.randn(28, 64, generator=gen)
    out_mps = (x.to("mps") @ w.to("mps")).cpu()
    out_cpu = x @ w
    assert torch.isfinite(out_mps).all(), "ket qua MPS co NaN/Inf"
    assert torch.allclose(out_mps, out_cpu, atol=1e-4), "MPS lech CPU"
    print(f"mps ok: torch {torch.__version__}, max|mps-cpu| = {(out_mps - out_cpu).abs().max().item():.2e}")


def check_cuda() -> None:
    import torch

    assert torch.cuda.is_available(), "CUDA khong kha dung"
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(1024, 28, generator=gen)
    w = torch.randn(28, 64, generator=gen)
    out_gpu = (x.to("cuda") @ w.to("cuda")).cpu()
    out_cpu = x @ w
    assert torch.isfinite(out_gpu).all(), "ket qua CUDA co NaN/Inf"
    assert torch.allclose(out_gpu, out_cpu, atol=1e-3), "CUDA lech CPU"
    print(f"cuda ok: torch {torch.__version__}, {torch.cuda.get_device_name()}, "
          f"max|cuda-cpu| = {(out_gpu - out_cpu).abs().max().item():.2e}")


def check_lightgbm() -> None:
    import lightgbm

    rng = np.random.default_rng(0)
    X = rng.random((2000, 28), dtype=np.float32)
    y = (X[:, 0] > 0.5).astype(np.int8)
    model = lightgbm.LGBMClassifier(n_estimators=10, verbose=-1, deterministic=True, force_col_wise=True)
    model.fit(X, y)
    p = model.predict_proba(X)[:, 1]
    assert model.n_estimators_ == 10, "so cay khong dung"
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "xac suat khong hop le"
    print(f"lightgbm ok: lightgbm {lightgbm.__version__}, 10 cay, xac suat trong [0, 1]")


if __name__ == "__main__":
    checks = {"mps": check_mps, "cuda": check_cuda, "lightgbm": check_lightgbm}
    if len(sys.argv) != 2 or sys.argv[1] not in checks:
        sys.exit("Dung: python scripts/env_check.py mps|cuda|lightgbm")
    checks[sys.argv[1]]()
