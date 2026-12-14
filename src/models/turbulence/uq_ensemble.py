"""Gen-2 Uncertainty-Quantified (UQ) TBNNs (Heteroscedastic & Deep Ensembles).

Preserves exact SO(3) rotational equivariance of the predictive distribution by predicting:
  - Equivariant mean anisotropy:  mu_b = sum_n g^(n)(lambda) * T^(n)
  - Invariant aleatoric variance: sigma_alea^2(lambda)  (scalar function of invariants)
  - Epistemic variance via Deep Ensembles across M independently initialized members
    (Lakshminarayanan et al. 2017; Geneva & Zabaras 2019; Seitzer et al. 2022).
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from src.core.registry import MODEL_REGISTRY
from src.models.turbulence.base import BaseTBNN, RealizabilityMode
from src.models.turbulence.wu2018_residual import _ResidualBlock


class TBNNUncertaintyPrediction(NamedTuple):
    """Decomposed predictive distribution over Reynolds stress anisotropy b_ij."""

    mean: torch.Tensor  # (..., 3, 3)
    epistemic_std: torch.Tensor  # (..., 3, 3)
    aleatoric_std: torch.Tensor  # (..., 3, 3)
    total_std: torch.Tensor  # (..., 3, 3)


@MODEL_REGISTRY.register("heteroscedastic_tbnn")
class HeteroscedasticTBNN(BaseTBNN):
    """Boussinesq-anchored ResidualTBNN with frame-invariant heteroscedastic aleatoric variance."""

    def __init__(
        self,
        n_invariants: int = 5,
        n_basis: int = 10,
        hidden_dim: int = 64,
        num_blocks: int = 4,
        activation: str = "silu",
        dropout: float = 0.0,
        c_mu_anchor: float = 0.09,
        min_log_var: float = -13.0,
        max_log_var: float = 0.0,
        realizability_mode: RealizabilityMode = "none",
    ) -> None:
        super().__init__(
            n_invariants=n_invariants,
            n_basis=n_basis,
            realizability_mode=realizability_mode,
        )
        self.min_log_var = float(min_log_var)
        self.max_log_var = float(max_log_var)

        self.input_proj = nn.Linear(n_invariants, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                _ResidualBlock(hidden_dim, activation=activation, dropout=dropout)
                for _ in range(num_blocks)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.coeff_head = nn.Linear(hidden_dim, n_basis)
        self.log_var_head = nn.Linear(hidden_dim, 1)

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
        # Start near Boussinesq equilibrium with moderate initial uncertainty
        nn.init.zeros_(self.coeff_head.weight)
        nn.init.zeros_(self.coeff_head.bias)
        nn.init.zeros_(self.log_var_head.weight)
        nn.init.constant_(self.log_var_head.bias, -6.0)

    def _encode(self, invariants: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(invariants)
        for block in self.blocks:
            h = block(h)
        return self.final_norm(h)

    def predict_coefficients_and_log_var(
        self, invariants: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (coeffs (..., n_basis), log_var (..., 1))."""
        h = self._encode(invariants)
        delta_g = self.coeff_head(h)
        coeffs = delta_g + self.boussinesq_anchor.to(device=delta_g.device, dtype=delta_g.dtype)
        raw_lv = self.log_var_head(h)
        # Smooth bounded clamping to [min_log_var, max_log_var]
        span = self.max_log_var - self.min_log_var
        log_var = self.min_log_var + span * torch.sigmoid(raw_lv)
        return coeffs, log_var

    def predict_coefficients(self, invariants: torch.Tensor) -> torch.Tensor:
        coeffs, _ = self.predict_coefficients_and_log_var(invariants)
        return coeffs

    def predict_with_uncertainty(
        self,
        invariants: torch.Tensor,
        tensor_basis: torch.Tensor,
        enforce_realizability: bool = False,
        realizability_mode: RealizabilityMode | None = None,
    ) -> TBNNUncertaintyPrediction:
        """Predict mean b_ij and aleatoric std (epistemic_std is zero for a single member)."""
        coeffs, log_var = self.predict_coefficients_and_log_var(invariants)
        basis = tensor_basis[..., : self.n_basis, :, :]
        mean = torch.einsum("...n,...nij->...ij", coeffs, basis)
        mean = self._apply_realizability(
            mean,
            enforce_realizability=enforce_realizability,
            realizability_mode=realizability_mode,
        )
        alea_std = torch.exp(0.5 * log_var).unsqueeze(-1).expand_as(mean)
        epi_std = torch.zeros_like(alea_std)
        return TBNNUncertaintyPrediction(
            mean=mean,
            epistemic_std=epi_std,
            aleatoric_std=alea_std,
            total_std=alea_std,
        )

    def beta_nll_loss(
        self,
        invariants: torch.Tensor,
        tensor_basis: torch.Tensor,
        b_ref: torch.Tensor,
        beta: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Seitzer et al. (2022) beta-NLL loss for well-calibrated heteroscedastic variance."""
        coeffs, log_var = self.predict_coefficients_and_log_var(invariants)
        basis = tensor_basis[..., : self.n_basis, :, :]
        b_pred = self._apply_realizability(torch.einsum("...n,...nij->...ij", coeffs, basis))

        sq_err = torch.mean((b_pred - b_ref) ** 2, dim=(-2, -1), keepdim=False).unsqueeze(-1)
        var = torch.exp(log_var)
        nll = 0.5 * (log_var + sq_err / var)
        if beta > 0.0:
            nll = (var.detach() ** beta) * nll
        return torch.mean(nll), b_pred, coeffs


@MODEL_REGISTRY.register("ensemble_tbnn")
class DeepEnsembleTBNN(BaseTBNN):
    """Deep Ensemble of M independent HeteroscedasticTBNN members (epistemic + aleatoric UQ)."""

    def __init__(
        self,
        n_invariants: int = 5,
        n_basis: int = 10,
        hidden_dim: int = 64,
        num_blocks: int = 4,
        activation: str = "silu",
        dropout: float = 0.0,
        c_mu_anchor: float = 0.09,
        ensemble_size: int = 5,
        min_log_var: float = -13.0,
        max_log_var: float = 0.0,
        realizability_mode: RealizabilityMode = "none",
    ) -> None:
        super().__init__(
            n_invariants=n_invariants,
            n_basis=n_basis,
            realizability_mode=realizability_mode,
        )
        if ensemble_size < 2:
            raise ValueError(f"ensemble_size must be >= 2, got {ensemble_size}")
        self.ensemble_size = int(ensemble_size)
        self.members = nn.ModuleList(
            [
                HeteroscedasticTBNN(
                    n_invariants=n_invariants,
                    n_basis=n_basis,
                    hidden_dim=hidden_dim,
                    num_blocks=num_blocks,
                    activation=activation,
                    dropout=dropout,
                    c_mu_anchor=c_mu_anchor,
                    min_log_var=min_log_var,
                    max_log_var=max_log_var,
                    realizability_mode=realizability_mode,
                )
                for _ in range(self.ensemble_size)
            ]
        )

    def predict_coefficients(self, invariants: torch.Tensor) -> torch.Tensor:
        """Return ensemble-averaged basis coefficients g of shape (..., n_basis)."""
        stacked = torch.stack(
            [member.predict_coefficients(invariants) for member in self.members], dim=0
        )
        return stacked.mean(dim=0)

    def predict_with_uncertainty(
        self,
        invariants: torch.Tensor,
        tensor_basis: torch.Tensor,
        enforce_realizability: bool = False,
        realizability_mode: RealizabilityMode | None = None,
    ) -> TBNNUncertaintyPrediction:
        """Compute predictive mean, epistemic std, aleatoric std, and total std."""
        means = []
        alea_vars = []
        basis = tensor_basis[..., : self.n_basis, :, :]

        for member in self.members:
            assert isinstance(member, HeteroscedasticTBNN)
            coeffs, log_var = member.predict_coefficients_and_log_var(invariants)
            b_m = torch.einsum("...n,...nij->...ij", coeffs, basis)
            b_m = self._apply_realizability(
                b_m,
                enforce_realizability=enforce_realizability,
                realizability_mode=realizability_mode,
            )
            means.append(b_m)
            alea_vars.append(torch.exp(log_var).unsqueeze(-1).expand_as(b_m))

        mean_stack = torch.stack(means, dim=0)  # (M, ..., 3, 3)
        var_stack = torch.stack(alea_vars, dim=0)  # (M, ..., 3, 3)

        mean = mean_stack.mean(dim=0)
        # Bessel-corrected unbiased epistemic variance (1 / (M - 1)) across M >= 2 ensemble members
        epistemic_var = mean_stack.var(dim=0, unbiased=True)
        aleatoric_var = var_stack.mean(dim=0)
        total_var = epistemic_var + aleatoric_var

        return TBNNUncertaintyPrediction(
            mean=mean,
            epistemic_std=torch.sqrt(epistemic_var.clamp_min(1e-16)),
            aleatoric_std=torch.sqrt(aleatoric_var.clamp_min(1e-16)),
            total_std=torch.sqrt(total_var.clamp_min(1e-16)),
        )

    def ensemble_beta_nll_loss(
        self,
        invariants: torch.Tensor | list[torch.Tensor],
        tensor_basis: torch.Tensor | list[torch.Tensor],
        b_ref: torch.Tensor | list[torch.Tensor],
        beta: float = 0.5,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Mean independent beta-NLL loss over ensemble members (shared or per-member batches)."""
        losses = []
        preds = []
        coeffs_list = []
        per_member_batches = isinstance(invariants, list)
        for m_idx, member in enumerate(self.members):
            assert isinstance(member, HeteroscedasticTBNN)
            inv_m = invariants[m_idx] if per_member_batches else invariants
            basis_m = tensor_basis[m_idx] if per_member_batches else tensor_basis
            b_ref_m = b_ref[m_idx] if per_member_batches else b_ref
            loss_m, b_m, c_m = member.beta_nll_loss(inv_m, basis_m, b_ref_m, beta=beta)
            losses.append(loss_m)
            preds.append(b_m)
            coeffs_list.append(c_m)
        return torch.stack(losses).mean(), preds, coeffs_list
