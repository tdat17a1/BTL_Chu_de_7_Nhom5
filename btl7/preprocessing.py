"""Tien xu ly none / standard / quantile (config.json -> preprocessing). Chi fit tren train cua tung run.

Module nay khong import torch/lightgbm.
"""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import QuantileTransformer, StandardScaler

KINDS = ("none", "standard", "quantile")


class Identity:
    """Pipeline 'none': khong fit gi, giu nguyen gia tri (chi ep float32)."""

    def fit(self, X):
        return self

    def transform(self, X):
        return np.asarray(X, dtype=np.float32)


def make_preprocessor(kind: str, seed: int, project: dict):
    if kind == "none":
        return Identity()
    if kind == "standard":
        return StandardScaler(**project["preprocessing"]["standard"]["params"])
    if kind == "quantile":
        params = dict(project["preprocessing"]["quantile"]["params"])
        params["random_state"] = seed                 # config ghi "seed cua run"
        return QuantileTransformer(**params)
    raise ValueError(f"Tien xu ly khong hop le: {kind}")


def fit_transform_sets(kind: str, seed: int, project: dict, X_train, eval_sets: dict):
    """Fit tren X_train DUY NHAT; transform train va moi tap danh gia. Tra ve (pre, X_train_t, {ten: X_t})."""
    pre = make_preprocessor(kind, seed, project).fit(X_train)
    out = {name: np.asarray(pre.transform(X), dtype=np.float32) for name, X in eval_sets.items()}
    return pre, np.asarray(pre.transform(X_train), dtype=np.float32), out
