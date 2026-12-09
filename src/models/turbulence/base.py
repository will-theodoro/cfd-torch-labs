"""Base classes and Gen-0 Boussinesq baseline for invariant-basis turbulence closures."""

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
    """Abstract base class for SO(3)-equivariant invariant-basis turbulence closure models."""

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
        """Algebraically decompose b_ij into T^(1) linear part and T^(2..N) nonlinear part.

        Returns:
            Tuple ``(b_linear, b_nonlinear, coeffs)`` satisfying ``b_linear + b_nonlinear == b``.
            For conservative implicit/explicit RANS coupling (handling ``g^(1) > 0`` without
            dropping stress), combine with ``split_implicit_explicit_anisotropy``.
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
    """Gen-0 linear eddy-viscosity baseline in Ling (2016) scaling: b_ij = -C_mu * S_hat_ij.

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
