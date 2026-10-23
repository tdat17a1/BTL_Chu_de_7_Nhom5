"""Mo hinh DL tu cai dat bang PyTorch: MLP va ResNet-MLP (configs/models/{mlp,resnet_mlp}.json).

Chi module DL (models_dl, trainer) duoc import torch (PROJECT_SPEC muc 14).
"""

from __future__ import annotations

import torch
from torch import nn


def _init_weights(module: nn.Module, scheme: str) -> None:
    if scheme == "pytorch_default":
        return
    if scheme != "xavier_normal":
        raise ValueError(f"init khong hop le: {scheme}")
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)


class MLP(nn.Module):
    """[Linear -> BatchNorm1d -> ReLU -> Dropout] x depth -> Linear(width, 1)."""

    def __init__(self, d_in: int, depth: int, width: int, dropout: float, batch_norm: bool = True,
                 init: str = "pytorch_default"):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, width)] + ([nn.BatchNorm1d(width)] if batch_norm else []) + [nn.ReLU(), nn.Dropout(dropout)]
            d = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, 1)
        _init_weights(self, init)

    def features(self, x):
        """Bieu dien sau ReLU cua lop an cuoi (che do eval: dropout la dong nhat) - dung cho probe E9."""
        return self.body(x)

    def forward(self, x):
        return self.head(self.body(x)).squeeze(-1)


class ResidualBlock(nn.Module):
    """F(x) = Dropout2(Linear(hidden, width)(Dropout1(ReLU(Linear(width, hidden)(BN(x)))))); h = x + F(x) hoac F(x)."""

    def __init__(self, width: int, hidden: int, dropout1: float, dropout2: float, batch_norm: bool, residual: bool):
        super().__init__()
        self.residual = residual
        self.f = nn.Sequential(*([nn.BatchNorm1d(width)] if batch_norm else []), nn.Linear(width, hidden), nn.ReLU(),
                               nn.Dropout(dropout1), nn.Linear(hidden, width), nn.Dropout(dropout2))

    def forward(self, x):
        return x + self.f(x) if self.residual else self.f(x)


class ResNetMLP(nn.Module):
    """Stem Linear(d_in, width) -> depth khoi residual -> BN -> ReLU -> Linear(width, 1)."""

    def __init__(self, d_in: int, depth: int, width: int, hidden_factor: int, dropout1: float, dropout2: float,
                 batch_norm: bool = True, residual: bool = True, init: str = "pytorch_default"):
        super().__init__()
        self.stem = nn.Linear(d_in, width)
        self.blocks = nn.Sequential(*[ResidualBlock(width, width * hidden_factor, dropout1, dropout2, batch_norm, residual)
                                      for _ in range(depth)])
        self.head_norm = nn.Sequential(*([nn.BatchNorm1d(width)] if batch_norm else []), nn.ReLU())
        self.head = nn.Linear(width, 1)
        _init_weights(self, init)

    def features(self, x):
        return self.head_norm(self.blocks(self.stem(x)))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(-1)


def build_model(name: str, d_in: int, hp: dict, fixed: dict) -> nn.Module:
    """hp: HP da resolve (tuned + overrides); fixed: tham so co dinh (+ overrides cho batch_norm/residual/init)."""
    bn, init = fixed.get("batch_norm", True), fixed.get("init", "pytorch_default")
    if name == "mlp":
        return MLP(d_in, hp["depth"], hp["width"], hp["dropout"], bn, init)
    if name == "resnet_mlp":
        return ResNetMLP(d_in, hp["depth"], hp["width"], hp["hidden_factor"], hp["dropout1"], hp["dropout2"], bn,
                         fixed.get("residual", True), init)
    raise ValueError(f"Mo hinh DL chua cai dat: {name}")


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
