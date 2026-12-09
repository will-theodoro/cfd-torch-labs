"""Gen-1 classic Tensor Basis Neural Network — Ling, Kurzawski & Templeton (2016)."""

from __future__ import annotations

import torch
from torch import nn

from src.core.registry import MODEL_REGISTRY
from src.models.turbulence.base import BaseTBNN, _make_activation


@MODEL_REGISTRY.register("ling_tbnn")
class LingTBNN(BaseTBNN):
    """Gen-1 classic TBNN — Ling, Kurzawski & Templeton (2016, J. Fluid Mech. 807).

    Architecture: fully-connected MLP over the 5 Pope invariants -> 10 scalar
    coefficients g^(n) contracted with T^(1)...T^(10).
    """

    def __init__(
        self,
        n_invariants: int = 5,
        n_basis: int = 10,
        hidden_dim: int = 30,
        num_layers: int = 8,
        activation: str = "leaky_relu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__(n_invariants=n_invariants, n_basis=n_basis)
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        layers: list[nn.Module] = []
        in_features = n_invariants
        for _ in range(num_layers):
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(_make_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_features = hidden_dim

        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, n_basis)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def predict_coefficients(self, invariants: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(invariants))
