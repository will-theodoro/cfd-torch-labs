"""Gen-2b Wu, Xiao, Sun & Wang (2019) Optimal Eddy-Viscosity & Orthogonal-Anisotropy TBNN.

Implements a dual-head SO(3)-equivariant closure designed specifically for RANS a posteriori
conditioning (Wu et al., 2019, J. Comput. Phys. 376, 111-133):
  1. Implicit diffusive head: predicts a strictly non-negative eddy-viscosity coefficient
     ``g^(1) <= 0`` via a smooth softplus parameterization anchored at ``-C_mu``, ensuring
     ``nu_t^eff >= 0`` everywhere without antidiffusive clipping.
  2. Explicit orthogonal anisotropy head: predicts ``g^(2..10)`` contracted with
     ``T^(2..10)`` and applies an SO(3)-equivariant Gram-Schmidt projection orthogonal to
     ``T^(1) = S_hat`` so that ``<b_perp, S>_F == 0`` identically.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from src.core.registry import MODEL_REGISTRY
from src.models.turbulence.base import BaseTBNN, RealizabilityMode
from src.models.turbulence.wu2018_residual import _ResidualBlock


@MODEL_REGISTRY.register("wu2019_optimal_nut")
class Wu2019OptimalNutTBNN(BaseTBNN):
    """Dual-head TBNN predicting strictly diffusive g^(1) <= 0 and S-orthogonal b_perp.

    At initialization (epoch 0), both heads start at exact Boussinesq equilibrium:
    ``g^(1) = -c_mu_anchor`` and ``b_perp = 0``.
    """

    def __init__(
        self,
        n_invariants: int = 47,
        n_basis: int = 10,
        hidden_dim: int = 64,
        num_blocks: int = 4,
        activation: str = "silu",
        dropout: float = 0.0,
        c_mu_anchor: float = 0.09,
        eps_ortho: float = 1.0e-12,
        realizability_mode: RealizabilityMode = "none",
    ) -> None:
        super().__init__(
            n_invariants=n_invariants,
            n_basis=n_basis,
            realizability_mode=realizability_mode,
        )
        self.c_mu_anchor = float(c_mu_anchor)
        self.eps_ortho = float(eps_ortho)
        # Constant shift so softplus(0 + shift) == 1.0 exactly -> g^(1) == -c_mu_anchor at init
        self._softplus_unit_shift = float(math.log(math.e - 1.0))

        self.input_proj = nn.Linear(n_invariants, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                _ResidualBlock(hidden_dim, activation=activation, dropout=dropout)
                for _ in range(num_blocks)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)

        # Dual heads: strictly positive eddy-viscosity multiplier & nonlinear basis coefficients
        self.nut_head = nn.Linear(hidden_dim, 1)
        self.nonlinear_head = nn.Linear(hidden_dim, max(n_basis - 1, 1))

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
        nn.init.zeros_(self.nut_head.weight)
        nn.init.zeros_(self.nut_head.bias)
        nn.init.zeros_(self.nonlinear_head.weight)
        nn.init.zeros_(self.nonlinear_head.bias)

    def _encode(self, invariants: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(invariants)
        for block in self.blocks:
            h = block(h)
        return self.final_norm(h)

    def predict_coefficients(self, invariants: torch.Tensor) -> torch.Tensor:
        """Predict basis coefficients with strictly non-positive ``g^(1) <= 0``."""
        h = self._encode(invariants)
        raw_nut = self.nut_head(h)
        g1 = -self.c_mu_anchor * F.softplus(raw_nut + self._softplus_unit_shift)
        if self.n_basis <= 1:
            return g1
        g_nl = self.nonlinear_head(h)[..., : self.n_basis - 1]
        return torch.cat([g1, g_nl], dim=-1)

    def predict_decomposed(
        self,
        invariants: torch.Tensor,
        tensor_basis: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(b_opt_lin, b_perp_orthogonal, coeffs)`` with ``<b_perp, T^(1)>_F == 0``.

        Because ``T^(1)`` is proportional to ``S``, projecting ``b_nl_raw`` orthogonal to
        ``T^(1)`` guarantees exact orthogonality ``<b_perp, S>_F == 0`` while preserving
        symmetry, tracelessness, and exact ``SO(3)`` equivariance.
        """
        coeffs = self.predict_coefficients(invariants)
        basis = tensor_basis[..., : self.n_basis, :, :]
        t1 = basis[..., 0, :, :]
        b_linear = coeffs[..., 0:1].unsqueeze(-1) * t1

        if self.n_basis > 1:
            b_nl_raw = torch.einsum("...n,...nij->...ij", coeffs[..., 1:], basis[..., 1:, :, :])
            t1_norm_sq = torch.sum(t1 * t1, dim=(-2, -1), keepdim=True)
            active = t1_norm_sq > self.eps_ortho
            safe_denom = torch.where(active, t1_norm_sq, torch.ones_like(t1_norm_sq))
            proj_scalar = torch.where(
                active,
                torch.sum(b_nl_raw * t1, dim=(-2, -1), keepdim=True) / safe_denom,
                torch.zeros_like(t1_norm_sq),
            )
            b_perp = b_nl_raw - proj_scalar * t1
        else:
            b_perp = torch.zeros_like(b_linear)

        return b_linear, b_perp, coeffs

    def forward(
        self,
        invariants: torch.Tensor,
        tensor_basis: torch.Tensor,
        enforce_realizability: bool = False,
        realizability_mode: RealizabilityMode | None = None,
    ) -> torch.Tensor:
        """Predict total anisotropy ``b = b_opt_lin + b_perp``."""
        b_lin, b_perp, _ = self.predict_decomposed(invariants, tensor_basis)
        b_pred = b_lin + b_perp
        return self._apply_realizability(
            b_pred,
            enforce_realizability=enforce_realizability,
            realizability_mode=realizability_mode,
        )
