"""Tensor Basis Neural Network (TBNN) model family — Ling et al. (2016) and modern evolutions.

All models guarantee exact Galilean and SO(3) rotational equivariance by predicting
scalar coefficients g^(n)(lambda_1, ..., lambda_5) contracted with the Pope (1975)
integrity basis T^(n)(S, R):
    b_ij = sum_{n=1}^{10} g^(n)(lambda) * T^(n)_ij.
"""

from __future__ import annotations

import torch
from torch import nn

from src.core.registry import MODEL_REGISTRY
from src.physics.turbulence.realizability import project_realizable

_TBNN_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "gelu": nn.GELU,
    "leaky_relu": nn.LeakyReLU,
    "relu": nn.ReLU,
}


def _make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key not in _TBNN_ACTIVATIONS:
        raise ValueError(
            f"Unsupported TBNN activation {name!r}. Choose from {tuple(_TBNN_ACTIVATIONS)}."
        )
    return _TBNN_ACTIVATIONS[key]()


class BaseTBNN(nn.Module):
    """Abstract base class for invariant-basis turbulence closure models."""

    def __init__(self, n_invariants: int = 5, n_basis: int = 10) -> None:
        super().__init__()
        self.n_invariants = n_invariants
        self.n_basis = n_basis

    def predict_coefficients(self, invariants: torch.Tensor) -> torch.Tensor:
        """Predict scalar basis coefficients g of shape (..., n_basis)."""
        raise NotImplementedError

    def forward(
        self,
        invariants: torch.Tensor,
        tensor_basis: torch.Tensor,
        enforce_realizability: bool = False,
    ) -> torch.Tensor:
        """Predict Reynolds stress anisotropy tensor b_ij of shape (..., 3, 3)."""
        coeffs = self.predict_coefficients(invariants)
        basis = tensor_basis[..., : self.n_basis, :, :]
        b_pred = torch.einsum("...n,...nij->...ij", coeffs, basis)
        if enforce_realizability:
            b_pred = project_realizable(b_pred)
        return b_pred

    def predict_decomposed(
        self,
        invariants: torch.Tensor,
        tensor_basis: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decompose b_ij into linear eddy-viscosity part and nonlinear anisotropic part.

        Follows Wu, Xiao & Paterson (2018) for implicit/explicit RANS solver coupling:
            b_linear    = g^(1) * T^(1)                  (effective eddy-viscosity term)
            b_nonlinear = sum_{n=2}^{N} g^(n) * T^(n)    (explicit anisotropic source)

        Returns:
            Tuple (b_linear, b_nonlinear, coeffs).
        """
        coeffs = self.predict_coefficients(invariants)
        basis = tensor_basis[..., : self.n_basis, :, :]
        b_linear = coeffs[..., 0:1].unsqueeze(-1) * basis[..., 0, :, :]
        if self.n_basis > 1:
            b_nonlinear = torch.einsum("...n,...nij->...ij", coeffs[..., 1:], basis[..., 1:, :, :])
        else:
            b_nonlinear = torch.zeros_like(b_linear)
        return b_linear, b_nonlinear, coeffs


@MODEL_REGISTRY.register("boussinesq")
class BoussinesqBaseline(BaseTBNN):
    """Linear eddy-viscosity baseline in Ling (2016) scaling: b_ij = -C_mu * S_hat_ij.

    Note:
        This constant-coefficient form ``g^(1) = -C_mu`` matches exact physical k-epsilon
        Boussinesq ``b = -C_mu * (k/eps) * S`` ONLY when ``T^(1) = S_hat = (k/eps) * S``
        (``scaling="ling2016"`` without norm capping). For ``scaling="wu2018"`` (where
        ``S_hat = S / (||S||_F + eps/k)``), use ``compute_boussinesq_anisotropy`` from
        ``src.physics.turbulence.kinematics`` to evaluate exact physical Boussinesq.
    """

    def __init__(self, c_mu: float = 0.09, n_invariants: int = 5, n_basis: int = 10) -> None:
        super().__init__(n_invariants=n_invariants, n_basis=n_basis)
        self.c_mu = float(c_mu)
        coeffs = torch.zeros(n_basis, dtype=torch.float32)
        coeffs[0] = -self.c_mu
        self.register_buffer("fixed_coeffs", coeffs)

    def predict_coefficients(self, invariants: torch.Tensor) -> torch.Tensor:
        target_shape = invariants.shape[:-1] + (self.n_basis,)
        return self.fixed_coeffs.to(device=invariants.device, dtype=invariants.dtype).expand(
            target_shape
        )


@MODEL_REGISTRY.register("ling_tbnn")
class LingTBNN(BaseTBNN):
    """Classic Tensor Basis Neural Network — Ling, Kurzawski & Templeton (2016).

    Architecture: fully-connected MLP over the 5 Pope invariants -> 10 scalar
    coefficients g^(n) contracted with T^(1)...T^(10).
    """

    def __init__(
        self,
        n_invariants: int = 5,
        n_basis: int = 10,
        hidden_dim: int = 30,
        num_layers: int = 8,
        activation: str = "tanh",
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
    """Post-2016 TBNN evolution: Boussinesq-anchored residual network with LayerNorm.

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
    ) -> None:
        super().__init__(n_invariants=n_invariants, n_basis=n_basis)
        self.input_proj = nn.Linear(n_invariants, hidden_dim)
        self.blocks = nn.ModuleList(
            [_ResidualBlock(hidden_dim, activation=activation, dropout=dropout) for _ in range(num_blocks)]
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
