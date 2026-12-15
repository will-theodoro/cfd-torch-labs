"""Gen-5 Solver-in-the-Loop Implicit-RANS TBNN closure (C-infinity hard realizability default)."""

from __future__ import annotations

from src.core.registry import MODEL_REGISTRY
from src.models.turbulence.base import RealizabilityMode
from src.models.turbulence.wu2018_residual import ResidualTBNN


@MODEL_REGISTRY.register("implicit_rans_tbnn")
class ImplicitRansTBNN(ResidualTBNN):
    """Gen-5 model-consistent TBNN designed for O(1)-VRAM differentiable RANS coupling.

    Inherits the Boussinesq-anchored ``ResidualTBNN`` backbone and defaults to
    ``realizability_mode="hard_spectral"`` (``soft_lumley_realizable_map``) so that
    anisotropy predictions remain strictly Lumley-realizable and ``C^infinity`` smooth
    under the 2nd-order spatial derivatives of the vorticity-streamfunction PDE source.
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
        realizability_mode: RealizabilityMode = "hard_spectral",
    ) -> None:
        super().__init__(
            n_invariants=n_invariants,
            n_basis=n_basis,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            activation=activation,
            dropout=dropout,
            c_mu_anchor=c_mu_anchor,
            realizability_mode=realizability_mode,
        )
