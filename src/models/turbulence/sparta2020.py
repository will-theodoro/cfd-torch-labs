"""Phase 2: SpaRTA sparse symbolic turbulence closure & k-corrective R_k model.

Implements Schmelzer, Dwight & Cinnella (2020, *Flow, Turbulence & Combustion* 104,
247-272): Sequentially Thresholded Least Squares (STLSQ) over a bounded polynomial
library of SO(3)-invariant Pope (1975) scalar invariants for both:
  1. Explicit Algebraic Reynolds Stress anisotropy closure b_ij = sum_n g^(n)(I) T^(n)
  2. Dimensionless k-corrective frozen-RANS transport residual r_k(I) = R_k / (2 k omega)

Provides human-readable symbolic & LaTeX rendering, exact float64 discovery, and
zero-dependency JSON ABI v1.1 + C++17 header export for cfd-openfoam-tbnn.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from src.core.registry import MODEL_REGISTRY
from src.models.turbulence.base import BaseTBNN, RealizabilityMode


def build_monomial_exponents(
    n_features: int,
    degree: int = 2,
) -> list[tuple[int, ...]]:
    """Return sorted exponent tuples (alpha_0, ..., alpha_{d-1}) with 0 <= sum(alpha) <= degree."""
    if n_features < 1:
        raise ValueError(f"n_features must be >= 1, got {n_features}")
    if degree < 0:
        raise ValueError(f"degree must be >= 0, got {degree}")

    exponents: list[tuple[int, ...]] = [(0,) * n_features]
    for deg in range(1, degree + 1):
        for comb in itertools.combinations_with_replacement(range(n_features), deg):
            exp = [0] * n_features
            for idx in comb:
                exp[idx] += 1
            exponents.append(tuple(exp))
    return exponents


def format_monomial(
    exponents: tuple[int, ...],
    feature_names: Sequence[str] | None = None,
    *,
    latex: bool = False,
) -> str:
    """Render a monomial exponent tuple into plain text or LaTeX."""
    parts: list[str] = []
    for idx, power in enumerate(exponents):
        if power == 0:
            continue
        if feature_names is not None and idx < len(feature_names):
            name = feature_names[idx]
        else:
            name = f"\\lambda_{idx + 1}" if latex else f"I{idx + 1}"
        if power == 1:
            parts.append(name)
        else:
            parts.append(f"{name}^{{{power}}}" if latex else f"{name}^{power}")
    if not parts:
        return "1"
    return " ".join(parts) if latex else "*".join(parts)


def build_polynomial_library(
    invariants: torch.Tensor,
    degree: int = 2,
    *,
    max_features: int | None = None,
    feature_names: Sequence[str] | None = None,
) -> tuple[torch.Tensor, list[tuple[int, ...]], list[str]]:
    """Build SO(3)-invariant polynomial candidate library Theta(I) of shape (..., P).

    Args:
        invariants: Invariant tensor of shape ``(..., n_invariants)``.
        degree: Maximum total polynomial degree (typically 2 or 3).
        max_features: Optional prefix cap on invariants used in the library (e.g. 2 for I1, I2).
        feature_names: Optional display names for each invariant column.

    Returns:
        Tuple ``(theta, exponents, names)`` where ``theta`` has shape ``(..., P)``.
    """
    n_feat = invariants.shape[-1] if max_features is None else min(max_features, invariants.shape[-1])
    x = invariants[..., :n_feat]
    exponents = build_monomial_exponents(n_feat, degree=degree)

    cols: list[torch.Tensor] = []
    ones = torch.ones_like(x[..., 0])
    for exp in exponents:
        term = ones
        for idx, power in enumerate(exp):
            if power == 1:
                term = term * x[..., idx]
            elif power > 1:
                term = term * (x[..., idx] ** power)
        cols.append(term)

    theta = torch.stack(cols, dim=-1)
    names = [format_monomial(e, feature_names=feature_names, latex=False) for e in exponents]
    return theta, exponents, names


def stlsq_solve(
    design_matrix: torch.Tensor,
    target: torch.Tensor,
    *,
    threshold: float = 1.0e-2,
    ridge_alpha: float = 1.0e-6,
    max_iter: int = 20,
    normalize_columns: bool = True,
    sample_weights: torch.Tensor | None = None,
    min_col_rms: float = 1.0e-5,
) -> torch.Tensor:
    """Sequentially Thresholded Least Squares (STLSQ) with L2 ridge regularization in float64.

    Solves ``min_c ||W^{1/2} (A c - y)||_2^2 + alpha ||c||_2^2`` with iterative
    hard thresholding on normalized (or raw) coefficients until support convergence.
    Columns whose RMS falls below ``min_col_rms`` (e.g. identically vanishing invariants
    such as I3, I4 in 2D/unidirectional RANS) are masked out to prevent roundoff blow-up.
    """
    a = design_matrix.to(dtype=torch.float64)
    y = target.to(dtype=torch.float64).reshape(-1)
    if a.ndim != 2 or a.shape[0] != y.shape[0]:
        raise ValueError(
            f"Expected design_matrix (N, P) and target (N,), got {tuple(a.shape)} and {tuple(y.shape)}"
        )

    if sample_weights is not None:
        sqrt_w = sample_weights.to(dtype=torch.float64).clamp_min(0.0).sqrt().reshape(-1)
        a = a * sqrt_w.unsqueeze(-1)
        y = y * sqrt_w

    n_rows, n_cols = a.shape
    col_rms = torch.linalg.vector_norm(a, dim=0) / max(float(n_rows) ** 0.5, 1.0)
    valid_mask = col_rms >= min_col_rms

    if normalize_columns:
        col_norms = torch.linalg.vector_norm(a, dim=0)
        scale = torch.where(valid_mask & (col_norms > 1.0e-12), col_norms, torch.ones_like(col_norms))
        a_work = a / scale.unsqueeze(0)
        y_norm = torch.linalg.vector_norm(y).clamp_min(1.0e-12)
        eff_thresh = float(threshold) * float(y_norm.item())
    else:
        scale = torch.ones(n_cols, dtype=torch.float64, device=a.device)
        a_work = a
        eff_thresh = float(threshold)

    gram = a_work.T @ a_work
    rhs = a_work.T @ y
    return _stlsq_from_normal_equations(
        gram=gram,
        rhs=rhs,
        col_scale=scale,
        valid_mask=valid_mask,
        eff_threshold=eff_thresh,
        ridge_alpha=ridge_alpha,
        max_iter=max_iter,
    )


def _stlsq_from_normal_equations(
    gram: torch.Tensor,
    rhs: torch.Tensor,
    col_scale: torch.Tensor,
    *,
    valid_mask: torch.Tensor,
    eff_threshold: float,
    ridge_alpha: float,
    max_iter: int,
) -> torch.Tensor:
    """Solve STLSQ directly from pre-accumulated normal equations (G, rhs) in float64."""
    p = gram.shape[0]
    active = valid_mask.clone()
    coeffs_scaled = torch.zeros(p, dtype=torch.float64, device=gram.device)

    for _ in range(max_iter):
        idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            coeffs_scaled.zero_()
            break
        g_sub = gram[idx][:, idx]
        r_sub = rhs[idx]
        if ridge_alpha > 0.0:
            g_sub = g_sub + ridge_alpha * torch.eye(idx.numel(), dtype=torch.float64, device=gram.device)
        try:
            sol = torch.linalg.solve(g_sub, r_sub)
        except RuntimeError:
            sol = torch.linalg.lstsq(g_sub, r_sub.unsqueeze(-1)).solution.squeeze(-1)

        coeffs_scaled.zero_()
        coeffs_scaled[idx] = sol

        new_active = valid_mask & (coeffs_scaled.abs() >= eff_threshold)
        if torch.equal(new_active, active):
            break
        active = new_active

    # Final debiasing refit on the discovered support
    idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
    coeffs_scaled.zero_()
    if idx.numel() > 0:
        g_sub = gram[idx][:, idx]
        r_sub = rhs[idx]
        if ridge_alpha > 0.0:
            g_sub = g_sub + (ridge_alpha * 1.0e-2) * torch.eye(
                idx.numel(), dtype=torch.float64, device=gram.device
            )
        try:
            sol = torch.linalg.solve(g_sub, r_sub)
        except RuntimeError:
            sol = torch.linalg.lstsq(g_sub, r_sub.unsqueeze(-1)).solution.squeeze(-1)
        coeffs_scaled[idx] = sol

    return coeffs_scaled / col_scale


@dataclass(frozen=True)
class SpaRTAFitSummary:
    """Diagnostic summary returned by SpaRTA sparse discovery."""

    n_active_b: int
    n_active_rk: int
    total_candidates_b: int
    total_candidates_rk: int
    train_rmse_b: float
    train_r2_b: float
    train_rmse_rk: float
    train_r2_rk: float


@MODEL_REGISTRY.register("sparta_closure")
class SpaRTAClosure(BaseTBNN):
    """Schmelzer, Dwight & Cinnella (2020) sparse symbolic anisotropy & R_k closure.

    Represents each active Pope basis coefficient as a sparse polynomial in
    SO(3)-invariant scalar traces:
        g^(n)(I) = anchor_n + sum_{p=1}^P c_{n,p} Theta_p(I)
        r_k(I)   = sum_{p=1}^P d_p Theta_p(I),    R_k = 2 k omega r_k(I)
    """

    def __init__(
        self,
        n_invariants: int = 5,
        n_basis: int = 10,
        poly_degree: int = 2,
        max_poly_invariants: int | None = None,
        basis_indices: Sequence[int] = (0, 1, 2, 3),
        c_mu_anchor: float = 0.0,
        rk_clip_min: float = -0.045,
        rk_clip_max: float = 0.0315,
        realizability_mode: RealizabilityMode = "none",
    ) -> None:
        super().__init__(
            n_invariants=n_invariants,
            n_basis=n_basis,
            realizability_mode=realizability_mode,
        )
        self.poly_degree = int(poly_degree)
        self.max_poly_invariants = (
            int(n_invariants)
            if max_poly_invariants is None
            else min(int(max_poly_invariants), int(n_invariants))
        )
        self.basis_indices = tuple(int(i) for i in basis_indices)
        if not self.basis_indices or any(i < 0 or i >= n_basis for i in self.basis_indices):
            raise ValueError(f"Invalid basis_indices={basis_indices} for n_basis={n_basis}")
        self.c_mu_anchor = float(c_mu_anchor)
        self.rk_clip_min = float(rk_clip_min)
        self.rk_clip_max = float(rk_clip_max)

        self.exponents: list[tuple[int, ...]] = build_monomial_exponents(
            self.max_poly_invariants, degree=self.poly_degree
        )
        self.n_poly = len(self.exponents)

        anchor = torch.zeros(n_basis, dtype=torch.float64)
        anchor[0] = -self.c_mu_anchor
        self.register_buffer("boussinesq_anchor", anchor)
        self.register_buffer(
            "anisotropy_coeffs",
            torch.zeros(len(self.basis_indices), self.n_poly, dtype=torch.float64),
        )
        self.register_buffer(
            "rk_coeffs",
            torch.zeros(self.n_poly, dtype=torch.float64),
        )

    def _evaluate_library(self, invariants: torch.Tensor) -> torch.Tensor:
        theta, _, _ = build_polynomial_library(
            invariants,
            degree=self.poly_degree,
            max_features=self.max_poly_invariants,
        )
        return theta

    def predict_coefficients(self, invariants: torch.Tensor) -> torch.Tensor:
        """Predict all n_basis Pope tensor basis coefficients g^(1..n_basis) of shape (..., n_basis)."""
        theta = self._evaluate_library(invariants)
        active_coeffs = self.anisotropy_coeffs.to(device=theta.device, dtype=theta.dtype)
        # (..., P) @ (P, K) -> (..., K)
        g_active = theta @ active_coeffs.T

        g_full = self.boussinesq_anchor.to(device=theta.device, dtype=theta.dtype).expand(
            *theta.shape[:-1], self.n_basis
        ).clone()
        for local_i, basis_i in enumerate(self.basis_indices):
            g_full[..., basis_i] = g_full[..., basis_i] + g_active[..., local_i]
        return g_full

    def predict_rk_dimless(
        self,
        invariants: torch.Tensor,
        *,
        clamp: bool = True,
    ) -> torch.Tensor:
        """Predict dimensionless TKE transport correction r_k(I) = R_k / (2 k omega)."""
        theta = self._evaluate_library(invariants)
        d = self.rk_coeffs.to(device=theta.device, dtype=theta.dtype)
        r_k = theta @ d
        if clamp:
            r_k = torch.clamp(r_k, min=self.rk_clip_min, max=self.rk_clip_max)
        return r_k

    def predict_rk(
        self,
        invariants: torch.Tensor,
        k: torch.Tensor,
        omega: torch.Tensor,
        *,
        clamp: bool = True,
    ) -> torch.Tensor:
        """Predict physical TKE source term R_k = 2 k omega r_k(I) [m^2 / s^3]."""
        r_k = self.predict_rk_dimless(invariants, clamp=clamp)
        return 2.0 * k.to(dtype=r_k.dtype) * omega.to(dtype=r_k.dtype) * r_k

    @torch.no_grad()
    def fit_anisotropy(
        self,
        invariants: torch.Tensor,
        tensor_basis: torch.Tensor,
        b_target: torch.Tensor,
        *,
        threshold: float = 1.0e-2,
        ridge_alpha: float = 1.0e-4,
        max_iter: int = 20,
        normalize_columns: bool = True,
        chunk_size: int = 16384,
    ) -> tuple[float, float]:
        """Discover sparse anisotropy coefficients via chunked normal-equation STLSQ in float64.

        Memory-safe for 500k+ cells: accumulates the (K*P, K*P) Gram matrix directly without
        materializing a dense (9*N, K*P) tensor.
        """
        inv = invariants.reshape(-1, invariants.shape[-1]).to(dtype=torch.float64)
        bas = tensor_basis.reshape(-1, tensor_basis.shape[-3], 3, 3).to(dtype=torch.float64)
        b_ref = b_target.reshape(-1, 3, 3).to(dtype=torch.float64)
        n_cells = inv.shape[0]
        k_act = len(self.basis_indices)
        p_dim = self.n_poly
        m_dim = k_act * p_dim
        device = inv.device

        # Subtract Boussinesq anchor if nonzero
        b_work = b_ref + self.c_mu_anchor * bas[:, 0] if self.c_mu_anchor != 0.0 else b_ref

        gram = torch.zeros(m_dim, m_dim, dtype=torch.float64, device=device)
        rhs = torch.zeros(m_dim, dtype=torch.float64, device=device)
        y_sq = 0.0

        b_idx = list(self.basis_indices)
        for start in range(0, n_cells, chunk_size):
            end = min(start + chunk_size, n_cells)
            theta_c = self._evaluate_library(inv[start:end])  # (C, P)
            t_c = bas[start:end, b_idx].reshape(end - start, k_act, 9)  # (C, K, 9)
            y_c = b_work[start:end].reshape(end - start, 9)  # (C, 9)

            # A_chunk has shape (C, 9, K, P) -> (C*9, K*P)
            a_c = torch.einsum("cp,ckd->cdkp", theta_c, t_c).reshape((end - start) * 9, m_dim)
            y_flat = y_c.reshape(-1)
            gram += a_c.T @ a_c
            rhs += a_c.T @ y_flat
            y_sq += float(torch.dot(y_flat, y_flat).item())

        diag = torch.diagonal(gram).clamp_min(0.0).sqrt()
        col_rms = diag / max(float(n_cells * 9) ** 0.5, 1.0)
        valid_mask = col_rms >= 1.0e-5

        if normalize_columns:
            col_scale = torch.where(valid_mask & (diag > 1.0e-12), diag, torch.ones_like(diag))
            inv_scale = 1.0 / col_scale
            gram_s = gram * inv_scale.unsqueeze(0) * inv_scale.unsqueeze(1)
            rhs_s = rhs * inv_scale
            eff_thresh = float(threshold) * max(y_sq**0.5, 1.0e-12)
        else:
            col_scale = torch.ones(m_dim, dtype=torch.float64, device=device)
            gram_s = gram
            rhs_s = rhs
            eff_thresh = float(threshold)

        coeffs_flat = _stlsq_from_normal_equations(
            gram=gram_s,
            rhs=rhs_s,
            col_scale=col_scale,
            valid_mask=valid_mask,
            eff_threshold=eff_thresh,
            ridge_alpha=ridge_alpha,
            max_iter=max_iter,
        )
        self.anisotropy_coeffs.copy_(coeffs_flat.reshape(k_act, p_dim).to(self.anisotropy_coeffs.device))

        b_pred = self.forward(inv, bas, enforce_realizability=False)
        diff = b_pred - b_ref
        rmse = float(torch.sqrt(torch.mean(diff**2)).item())
        ss_res = float(torch.sum(diff**2).item())
        ss_tot = float(torch.sum((b_ref - b_ref.mean(dim=0, keepdim=True)) ** 2).item())
        r2 = 1.0 - ss_res / max(ss_tot, 1.0e-15)
        return rmse, r2

    @torch.no_grad()
    def fit_tke_residual(
        self,
        invariants: torch.Tensor,
        rk_dimless_target: torch.Tensor,
        *,
        threshold: float = 1.0e-2,
        ridge_alpha: float = 1.0e-4,
        max_iter: int = 20,
        normalize_columns: bool = True,
        sample_weights: torch.Tensor | None = None,
    ) -> tuple[float, float]:
        """Discover sparse polynomial coefficients for dimensionless r_k = R_k / (2 k omega)."""
        inv = invariants.reshape(-1, invariants.shape[-1]).to(dtype=torch.float64)
        y = rk_dimless_target.reshape(-1).to(dtype=torch.float64)
        theta = self._evaluate_library(inv)
        d = stlsq_solve(
            theta,
            y,
            threshold=threshold,
            ridge_alpha=ridge_alpha,
            max_iter=max_iter,
            normalize_columns=normalize_columns,
            sample_weights=sample_weights,
        )
        self.rk_coeffs.copy_(d.to(self.rk_coeffs.device))

        pred = self.predict_rk_dimless(inv, clamp=False)
        diff = pred - y
        rmse = float(torch.sqrt(torch.mean(diff**2)).item())
        ss_res = float(torch.sum(diff**2).item())
        ss_tot = float(torch.sum((y - y.mean()) ** 2).item())
        r2 = 1.0 - ss_res / max(ss_tot, 1.0e-15)
        return rmse, r2

    @torch.no_grad()
    def fit(
        self,
        invariants: torch.Tensor,
        tensor_basis: torch.Tensor,
        b_target: torch.Tensor,
        rk_dimless_target: torch.Tensor | None = None,
        *,
        threshold_b: float = 1.0e-2,
        threshold_rk: float = 1.0e-2,
        ridge_alpha: float = 1.0e-4,
        max_iter: int = 20,
        normalize_columns: bool = True,
    ) -> SpaRTAFitSummary:
        """Fit both anisotropy b_ij and optional k-corrective residual r_k in float64."""
        rmse_b, r2_b = self.fit_anisotropy(
            invariants,
            tensor_basis,
            b_target,
            threshold=threshold_b,
            ridge_alpha=ridge_alpha,
            max_iter=max_iter,
            normalize_columns=normalize_columns,
        )
        if rk_dimless_target is not None:
            rmse_rk, r2_rk = self.fit_tke_residual(
                invariants,
                rk_dimless_target,
                threshold=threshold_rk,
                ridge_alpha=ridge_alpha,
                max_iter=max_iter,
                normalize_columns=normalize_columns,
            )
        else:
            self.rk_coeffs.zero_()
            rmse_rk, r2_rk = 0.0, 1.0

        n_act_b = int((self.anisotropy_coeffs.abs() > 1.0e-12).sum().item())
        n_act_rk = int((self.rk_coeffs.abs() > 1.0e-12).sum().item())
        return SpaRTAFitSummary(
            n_active_b=n_act_b,
            n_active_rk=n_act_rk,
            total_candidates_b=int(self.anisotropy_coeffs.numel()),
            total_candidates_rk=int(self.rk_coeffs.numel()),
            train_rmse_b=rmse_b,
            train_r2_b=r2_b,
            train_rmse_rk=rmse_rk,
            train_r2_rk=r2_rk,
        )

    def to_symbolic_expressions(self, *, tol: float = 1.0e-12) -> dict[str, Any]:
        """Render discovered sparse symbolic formulas in plain text and LaTeX."""

        def _fmt_poly(vec: torch.Tensor, *, latex: bool) -> tuple[str, list[dict[str, Any]]]:
            terms_str: list[str] = []
            active_list: list[dict[str, Any]] = []
            for p_idx, val in enumerate(vec.detach().cpu().tolist()):
                if abs(val) <= tol:
                    continue
                mon = format_monomial(self.exponents[p_idx], latex=latex)
                active_list.append(
                    {"exponents": list(self.exponents[p_idx]), "monomial": mon, "coeff": val}
                )
                sign = " + " if val >= 0.0 else " - "
                mag = abs(val)
                piece = f"{mag:.4g}" if mon == "1" else f"{mag:.4g}*{mon}" if not latex else f"{mag:.4g}\\,{mon}"
                if not terms_str:
                    terms_str.append(f"-{piece}" if val < 0.0 else piece)
                else:
                    terms_str.append(f"{sign}{piece}")
            return ("".join(terms_str) if terms_str else "0"), active_list

        b_text_parts: list[str] = []
        b_latex_parts: list[str] = []
        active_b: list[dict[str, Any]] = []
        for local_i, basis_i in enumerate(self.basis_indices):
            c_vec = self.anisotropy_coeffs[local_i].clone()
            if basis_i == 0 and self.c_mu_anchor != 0.0:
                c_vec[0] = c_vec[0] - self.c_mu_anchor
            txt, act_list = _fmt_poly(c_vec, latex=False)
            ltx, _ = _fmt_poly(c_vec, latex=True)
            if act_list:
                b_text_parts.append(f"({txt}) * T^({basis_i + 1})")
                b_latex_parts.append(f"\\left({ltx}\\right) T^{{({basis_i + 1})}}")
                for item in act_list:
                    active_b.append({"basis_index": basis_i + 1, **item})

        rk_txt, active_rk = _fmt_poly(self.rk_coeffs, latex=False)
        rk_ltx, _ = _fmt_poly(self.rk_coeffs, latex=True)
        return {
            "anisotropy_text": "b = " + (" + ".join(b_text_parts) if b_text_parts else "0"),
            "anisotropy_latex": "b_{ij} = " + (" + ".join(b_latex_parts) if b_latex_parts else "0"),
            "rk_text": f"R_k = 2*k*omega*({rk_txt})",
            "rk_latex": f"R_k = 2 k \\omega \\left({rk_ltx}\\right)",
            "n_active_b": len(active_b),
            "n_active_rk": len(active_rk),
            "active_terms_b": active_b,
            "active_terms_rk": active_rk,
        }

    def export_sparta_json(
        self,
        output_path: str | Path,
        *,
        scaling: str = "wu2018",
        invariant_norm: str = "signed_log",
        max_norm: float | None = None,
        expect_openfoam_grad: bool = True,
        beta_star: float = 0.09,
        feature_mean: Sequence[float] | None = None,
        feature_std: Sequence[float] | None = None,
        standardize: bool = False,
    ) -> Path:
        """Export compact JSON ABI v1.1 payload consumable directly by cfd-openfoam-tbnn."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sym = self.to_symbolic_expressions()
        payload = {
            "schema_version": "1.1",
            "model_name": "sparta_closure",
            "invariant_set": "pope5",
            "n_invariants": self.n_invariants,
            "n_basis": self.n_basis,
            "scaling": scaling,
            "invariant_norm": invariant_norm,
            "max_norm": max_norm,
            "standardize": bool(standardize),
            "expect_openfoam_grad": bool(expect_openfoam_grad),
            "c_mu": self.c_mu_anchor if self.c_mu_anchor > 0.0 else 0.09,
            "beta_star": float(beta_star),
            "min_log_var": -13.0,
            "max_log_var": 0.0,
            "feature_stats": {
                "invariant_set": "pope5",
                "mean": list(feature_mean) if feature_mean is not None else [0.0] * self.n_invariants,
                "std": list(feature_std) if feature_std is not None else [1.0] * self.n_invariants,
            },
            "sparta": {
                "poly_degree": self.poly_degree,
                "max_poly_invariants": self.max_poly_invariants,
                "basis_indices": list(self.basis_indices),
                "exponents": [list(e) for e in self.exponents],
                "boussinesq_anchor": self.boussinesq_anchor.detach().cpu().tolist(),
                "anisotropy_coeffs": self.anisotropy_coeffs.detach().cpu().tolist(),
                "rk_coeffs": self.rk_coeffs.detach().cpu().tolist(),
                "rk_clip_min": self.rk_clip_min,
                "rk_clip_max": self.rk_clip_max,
                "symbolic": {
                    "anisotropy_text": sym["anisotropy_text"],
                    "rk_text": sym["rk_text"],
                    "n_active_b": sym["n_active_b"],
                    "n_active_rk": sym["n_active_rk"],
                },
            },
            "state_dict": {},
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    def export_cpp_header(self, output_path: str | Path, *, namespace: str = "sparta_generated") -> Path:
        """Export zero-dependency standalone C++17 algebraic closure header."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sym = self.to_symbolic_expressions()

        def _cpp_monomial(exp: tuple[int, ...]) -> str:
            factors: list[str] = []
            for idx, power in enumerate(exp):
                factors.extend([f"inv[{idx}]"] * power)
            return " * ".join(factors) if factors else "1.0"

        lines = [
            "#pragma once",
            "#include <algorithm>",
            "#include <array>",
            "",
            "// Auto-generated by cfd-torch-labs SpaRTAClosure",
            f"// {sym['anisotropy_text']}",
            f"// {sym['rk_text']}",
            f"namespace {namespace} {{",
            "",
            "inline std::array<double, 10> eval_g(const std::array<double, 5>& inv) noexcept {",
            "    std::array<double, 10> g{};",
        ]
        if self.c_mu_anchor != 0.0:
            lines.append(f"    g[0] = {-self.c_mu_anchor:.17g};")
        for local_i, basis_i in enumerate(self.basis_indices):
            terms = []
            for p_idx, val in enumerate(self.anisotropy_coeffs[local_i].detach().cpu().tolist()):
                if abs(val) > 1.0e-12:
                    terms.append(f"({val:.17g}) * ({_cpp_monomial(self.exponents[p_idx])})")
            if terms:
                lines.append(f"    g[{basis_i}] += " + " + ".join(terms) + ";")
        lines.extend(
            [
                "    return g;",
                "}",
                "",
                "inline double eval_rk_dimless(const std::array<double, 5>& inv) noexcept {",
            ]
        )
        rk_terms = []
        for p_idx, val in enumerate(self.rk_coeffs.detach().cpu().tolist()):
            if abs(val) > 1.0e-12:
                rk_terms.append(f"({val:.17g}) * ({_cpp_monomial(self.exponents[p_idx])})")
        rk_expr = " + ".join(rk_terms) if rk_terms else "0.0"
        lines.extend(
            [
                f"    const double raw = {rk_expr};",
                f"    return std::clamp(raw, {self.rk_clip_min:.17g}, {self.rk_clip_max:.17g});",
                "}",
                "",
                f"}} // namespace {namespace}",
                "",
            ]
        )
        out.write_text("\n".join(lines), encoding="utf-8")
        return out
