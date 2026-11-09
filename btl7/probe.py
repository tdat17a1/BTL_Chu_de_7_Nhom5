"""Linear probe E9 (H4; PROJECT_SPEC muc 6.3; config.json -> probe).

Encoder = run E4 (mlp, F_low, n = 1M, seed s) da dong bang, che do eval; bieu dien = MLP.features (sau ReLU lop an
cuoi). Doi chung: encoder cung kien truc + seed chua huan luyen (khoi tao dung trinh tu train_dl: manual_seed roi
build_model) va 21 dac trung low-level da chuan hoa. Ridge tren bieu dien chuan hoa du doan tung dac trung
high-level (chuan hoa); alpha chon rieng tung target theo R2 tren probe_val; bao R2 tren probe_test.
Chi module nay va models_dl / trainer import torch (PROJECT_SPEC muc 14); torch duoc import trong ham.
"""

from __future__ import annotations

import numpy as np

SPLIT_SIZES = {"probe_train": 100_000, "probe_val": 50_000, "probe_test": 100_000}
ALPHAS = np.logspace(-3, 3, 13)
SENSITIVITY_MIN_ACTIVE = 1e-3   # CHI cho phan tich do nhay hau nghiem (review R12-H2); protocol khoa: khong loc


def probe_splits(train_pool_stop: int, encoder_rows: np.ndarray, seed: int,
                 sizes: dict = SPLIT_SIZES) -> dict[str, np.ndarray]:
    """3 tap roi nhau trong train_pool, loai tru tap con da huan luyen encoder; rng = default_rng(2026 + seed)."""
    mask = np.ones(train_pool_stop, dtype=bool)
    mask[np.asarray(encoder_rows, dtype=np.int64)] = False
    pick = np.random.default_rng(2026 + seed).choice(np.flatnonzero(mask), sum(sizes.values()), replace=False)
    out, start = {}, 0
    for name, size in sizes.items():
        out[name] = np.sort(pick[start:start + size])
        start += size
    return out


def standardize(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """StandardScaler fit tren train (float64); cot hang so -> scale 1."""
    mu, sd = train.mean(axis=0), train.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return [(a - mu) / sd for a in (train, *others)]


def informative_columns(z_train: np.ndarray, min_active: float) -> np.ndarray:
    """PHAN TICH DO NHAY HAU NGHIEM (khong phai protocol khoa): mat na cot khac 0 o >= min_active dong probe_train VA
    do lech chuan > 0. Don vi ReLU gan chet (khac 0 o vai chuc / 100k dong, sd ~1e-7) bi StandardScaler phong len ~1e7
    o val/test. Quy tac duoc dat ra SAU khi xem ket qua E9 (review R12-H2) nen khong dung de quyet dinh H4."""
    z = np.asarray(z_train)
    return ((z != 0).mean(axis=0) >= min_active) & (z.std(axis=0) > 0)


def ridge_probe(Z: dict[str, np.ndarray], T: dict[str, np.ndarray], alphas=ALPHAS, min_active: float | None = None) -> dict:
    """Z, T: {probe_train, probe_val, probe_test} -> bieu dien, target (moi cot mot dac trung high-level).
    min_active None = protocol khoa (giu moi cot); so = phan tich do nhay (informative_columns tren probe_train).
    Chuan hoa ca hai theo probe_train; voi moi alpha giai (Z'Z + alpha I) w = Z'T tren train; chon alpha tung target
    theo R2 val; bao R2 test cua alpha do. Khong dung probe_test cho lua chon nao."""
    keep = (np.ones(Z["probe_train"].shape[1], dtype=bool) if min_active is None
            else informative_columns(Z["probe_train"], min_active))
    ztr, zva, zte = standardize(*(Z[k][:, keep] for k in ("probe_train", "probe_val", "probe_test")))
    ttr, tva, tte = standardize(T["probe_train"], T["probe_val"], T["probe_test"])
    gram, cross = ztr.T @ ztr, ztr.T @ ttr
    eye = np.eye(gram.shape[0])
    r2_val, weights = [], []
    for a in alphas:
        w = np.linalg.solve(gram + a * eye, cross)
        weights.append(w)
        r2_val.append(r2(tva, zva @ w))
    r2_val = np.array(r2_val)                                           # (n_alpha, n_target)
    best = r2_val.argmax(axis=0)
    r2_test = np.array([r2(tte[:, [j]], zte @ weights[b][:, [j]])[0] for j, b in enumerate(best)])
    return {"alpha": [float(alphas[b]) for b in best], "r2_val": [float(r2_val[b, j]) for j, b in enumerate(best)],
            "r2_test": [float(v) for v in r2_test], "dims_total": int(keep.size), "dims_used": int(keep.sum())}


def r2(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """R2 tung cot: 1 - SS_res / SS_tot (giong sklearn r2_score multioutput='raw_values')."""
    ss_res = ((y - pred) ** 2).sum(axis=0)
    ss_tot = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    return 1.0 - ss_res / ss_tot


def encoder(hp: dict, fixed: dict, d_in: int, seed: int, state_path=None):
    """MLP dung lai tu config run E4 (CPU, eval). state_path None -> khoi tao chua huan luyen, cung trinh tu
    train_dl (torch.manual_seed(seed) roi build_model)."""
    import torch

    from btl7.models_dl import build_model

    torch.manual_seed(seed)
    model = build_model("mlp", d_in, hp, fixed)
    if state_path is not None:
        model.load_state_dict(torch.load(state_path, map_location="cpu", weights_only=True))
    return model.eval()


def representation(model, X: np.ndarray, batch: int = 65_536) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model.features(torch.from_numpy(np.ascontiguousarray(X[i:i + batch], np.float32))).numpy())
    return np.concatenate(out).astype(np.float64)
