"""Gen-2 post-2016 Boussinesq-anchored Residual TBNN (Wu 2018 scaling & LayerNorm blocks)."""

from __future__ import annotations

import torch
from torch import nn

from src.core.registry import MODEL_REGISTRY
from src.models.turbulence.base import BaseTBNN, RealizabilityMode, _make_activation


class _ResidualBlock(nn.Module):
    def __init__(self, dim: int, activation: str, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.act = _make_activation(activation)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(self.norm(x))
        h = self.drop(self.act(h))
        h = self.fc2(h)
        return x + h


@MODEL_REGISTRY.register("residual_tbnn")
class ResidualTBNN(BaseTBNN):
    """Gen-2 TBNN evolution: Boussinesq-anchored residual network with LayerNorm.

    Starts near the physically stable Boussinesq hypothesis (g^(1) = -c_mu, g^(2..10) = 0)
    by zero-initializing the residual coefficient head and adding a Boussinesq anchor.
    """

    def __init__(
        self,
        n_invariants: int = 5,
        n_basis: int = 10,
        hidden_dim: int = 64,
        num_blocks: int = 4,
        activation: str = "silu",
        dropout: float = 0.0,
        c_mu_anchor: float = 0.09,
        realizability_mode: RealizabilityMode = "none",
    ) -> None:
        super().__init__(
            n_invariants=n_invariants,
            n_basis=n_basis,
            realizability_mode=realizability_mode,
        )
        self.input_proj = nn.Linear(n_invariants, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                _ResidualBlock(hidden_dim, activation=activation, dropout=dropout)
                for _ in range(num_blocks)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, n_basis)

        anchor = torch.zeros(n_basis, dtype=torch.float32)
        anchor[0] = -float(c_mu_anchor)
        self.register_buffer("boussinesq_anchor", anchor)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_normal_(self.input_proj.weight)
        nn.init.zeros_(self.input_proj.bias)
        for block in self.blocks:
            assert isinstance(block, _ResidualBlock)
            nn.init.xavier_normal_(block.fc1.weight)
            nn.init.zeros_(block.fc1.bias)
            nn.init.xavier_normal_(block.fc2.weight, gain=0.1)
            nn.init.zeros_(block.fc2.bias)
        # Zero-init output head so epoch 0 starts exactly at the Boussinesq equilibrium
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def predict_coefficients(self, invariants: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(invariants)
        for block in self.blocks:
            h = block(h)
        delta_g = self.head(self.final_norm(h))
        return delta_g + self.boussinesq_anchor.to(device=delta_g.device, dtype=delta_g.dtype)
