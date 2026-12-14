"""Quantitative a priori turbulence closure evaluation metrics for TBNNs."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from src.physics.turbulence.kinematics import compute_optimal_eddy_viscosity
from src.physics.turbulence.realizability import (
    realizability_violation_rate,
    reynolds_stress_from_anisotropy,
)

_SYM_COMPONENTS: tuple[tuple[str, int, int], ...] = (
    ("b11", 0, 0),
    ("b22", 1, 1),
    ("b33", 2, 2),
    ("b12", 0, 1),
    ("b13", 0, 2),
    ("b23", 1, 2),
)


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot < 1e-14:
        return 1.0 if ss_res < 1e-14 else 0.0
    return 1.0 - ss_res / ss_tot


def compute_secondary_vorticity_source(
    b_grid: np.ndarray,
    k_grid: np.ndarray,
    dy: float,
    dz: float,
) -> np.ndarray:
    """Compute turbulent source term of longitudinal vorticity Omega_x in a square duct.

    Source = d^2/(dy dz)(<v'^2> - <w'^2>) + (d^2/dz^2 - d^2/dy^2)(<v'w'>)
    where <v'^2> - <w'^2> = 2k (b_22 - b_33) and <v'w'> = 2k b_23.
    """
    normal_diff = 2.0 * k_grid * (b_grid[:, :, 1, 1] - b_grid[:, :, 2, 2])
    shear_yz = 2.0 * k_grid * b_grid[:, :, 1, 2]

    d_dy = np.gradient(normal_diff, dy, axis=0)
    d2_dydz = np.gradient(d_dy, dz, axis=1)

    d2_dz2 = np.gradient(np.gradient(shear_yz, dz, axis=1), dz, axis=1)
    d2_dy2 = np.gradient(np.gradient(shear_yz, dy, axis=0), dy, axis=0)
    return d2_dydz + (d2_dz2 - d2_dy2)


def evaluate_anisotropy_predictions(
    b_pred: torch.Tensor,
    b_ref: torch.Tensor,
    b_boussinesq: torch.Tensor | None = None,
    b_rans_sst: torch.Tensor | None = None,
    k: torch.Tensor | None = None,
    k_ref: torch.Tensor | None = None,
    coords: np.ndarray | None = None,
    grid_shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Compute comprehensive a priori TBNN error, realizability, and physics diagnostics."""
    pred_np = b_pred.detach().cpu().numpy()
    ref_np = b_ref.detach().cpu().numpy()

    diff = pred_np - ref_np
    rmse_frob = float(np.sqrt(np.mean(np.sum(diff**2, axis=(-2, -1)))))
    rmse_elem = float(np.sqrt(np.mean(diff**2)))
    mae_elem = float(np.mean(np.abs(diff)))

    per_component: dict[str, dict[str, float]] = {}
    for label, i, j in _SYM_COMPONENTS:
        y_t = ref_np[:, i, j]
        y_p = pred_np[:, i, j]
        per_component[label] = {
            "rmse": float(np.sqrt(np.mean((y_p - y_t) ** 2))),
            "mae": float(np.mean(np.abs(y_p - y_t))),
            "r2": _r2_score(y_t, y_p),
        }

    # Secondary-flow driver: normal stress anisotropy difference b_22 - b_33
    nd_ref = ref_np[:, 1, 1] - ref_np[:, 2, 2]
    nd_pred = pred_np[:, 1, 1] - pred_np[:, 2, 2]
    normal_diff_rmse = float(np.sqrt(np.mean((nd_pred - nd_ref) ** 2)))
    normal_diff_r2 = _r2_score(nd_ref, nd_pred)

    metrics: dict[str, Any] = {
        "rmse_frobenius": rmse_frob,
        "rmse_elementwise": rmse_elem,
        "mae_elementwise": mae_elem,
        "realizability_violation_rate": realizability_violation_rate(b_pred),
        "ref_realizability_violation_rate": realizability_violation_rate(b_ref),
        "normal_diff_b22_minus_b33": {
            "rmse": normal_diff_rmse,
            "r2": normal_diff_r2,
        },
        "components": per_component,
    }

    if b_boussinesq is not None:
        bous_np = b_boussinesq.detach().cpu().numpy()
        bous_frob = float(np.sqrt(np.mean(np.sum((bous_np - ref_np) ** 2, axis=(-2, -1)))))
        bous_nd_rmse = float(
            np.sqrt(np.mean(((bous_np[:, 1, 1] - bous_np[:, 2, 2]) - nd_ref) ** 2))
        )
        improvement = (1.0 - rmse_frob / max(bous_frob, 1e-12)) * 100.0
        metrics["boussinesq_baseline"] = {
            "rmse_frobenius": bous_frob,
            "normal_diff_b22_minus_b33_rmse": bous_nd_rmse,
            "realizability_violation_rate": realizability_violation_rate(b_boussinesq),
            "tbnn_frob_rmse_reduction_pct": float(improvement),
        }

    if b_rans_sst is not None:
        sst_np = b_rans_sst.detach().cpu().numpy()
        sst_frob = float(np.sqrt(np.mean(np.sum((sst_np - ref_np) ** 2, axis=(-2, -1)))))
        sst_nd_rmse = float(
            np.sqrt(np.mean(((sst_np[:, 1, 1] - sst_np[:, 2, 2]) - nd_ref) ** 2))
        )
        sst_improvement = (1.0 - rmse_frob / max(sst_frob, 1e-12)) * 100.0
        metrics["rans_sst_baseline"] = {
            "rmse_frobenius": sst_frob,
            "normal_diff_b22_minus_b33_rmse": sst_nd_rmse,
            "realizability_violation_rate": realizability_violation_rate(b_rans_sst),
            "tbnn_frob_rmse_reduction_pct": float(sst_improvement),
        }

    if k is not None:
        r_pred = reynolds_stress_from_anisotropy(b_pred, k).detach().cpu().numpy()
        r_ref_rans_k = reynolds_stress_from_anisotropy(b_ref, k).detach().cpu().numpy()
        metrics["reynolds_stress_rmse"] = float(np.sqrt(np.mean((r_pred - r_ref_rans_k) ** 2)))
        if k_ref is not None:
            # Physically consistent DNS Reynolds stress tau_DNS = 2 * k_DNS * (b_DNS + I/3)
            r_ref_dns_k = reynolds_stress_from_anisotropy(b_ref, k_ref).detach().cpu().numpy()
            metrics["reynolds_stress_rmse_dns_k"] = float(
                np.sqrt(np.mean((r_pred - r_ref_dns_k) ** 2))
            )

        if grid_shape is not None and coords is not None:
            ny, nz = grid_shape
            if ny * nz == pred_np.shape[0]:
                if coords.shape[1] >= 3:
                    yy = coords[:, 1].reshape(ny, nz)
                    zz = coords[:, 2].reshape(ny, nz)
                else:
                    yy = coords[:, 0].reshape(ny, nz)
                    zz = coords[:, 1].reshape(ny, nz)
                dy_diffs = np.abs(np.diff(yy[:, 0]))
                dz_diffs = np.abs(np.diff(zz[0, :]))
                is_uniform = (
                    float(dy_diffs.max() / max(float(dy_diffs.min()), 1e-12)) < 1.05
                    and float(dz_diffs.max() / max(float(dz_diffs.min()), 1e-12)) < 1.05
                )
                k_grid_pred = k.detach().cpu().numpy().reshape(ny, nz)
                k_grid_ref = (
                    k_ref.detach().cpu().numpy().reshape(ny, nz)
                    if k_ref is not None
                    else k_grid_pred
                )
                if is_uniform:
                    dy = float(np.mean(dy_diffs))
                    dz = float(np.mean(dz_diffs))
                    src_ref = compute_secondary_vorticity_source(
                        ref_np.reshape(ny, nz, 3, 3), k_grid_ref, dy, dz
                    )
                    src_pred = compute_secondary_vorticity_source(
                        pred_np.reshape(ny, nz, 3, 3), k_grid_pred, dy, dz
                    )
                else:
                    from src.solvers.duct_secondary_rans import compute_vorticity_source_stretched

                    y_vec = torch.tensor(yy[:, 0], dtype=torch.float64)
                    z_vec = torch.tensor(zz[0, :], dtype=torch.float64)
                    src_ref = compute_vorticity_source_stretched(
                        torch.tensor(ref_np.reshape(ny, nz, 3, 3), dtype=torch.float64),
                        torch.tensor(k_grid_ref, dtype=torch.float64),
                        y_vec,
                        z_vec,
                    ).numpy()
                    src_pred = compute_vorticity_source_stretched(
                        torch.tensor(pred_np.reshape(ny, nz, 3, 3), dtype=torch.float64),
                        torch.tensor(k_grid_pred, dtype=torch.float64),
                        y_vec,
                        z_vec,
                    ).numpy()
                # Exclude 2-cell border for clean 2nd-order finite differences
                sl = (slice(2, -2), slice(2, -2))
                metrics["secondary_vorticity_source"] = {
                    "rmse": float(np.sqrt(np.mean((src_pred[sl] - src_ref[sl]) ** 2))),
                    "r2": _r2_score(src_ref[sl].ravel(), src_pred[sl].ravel()),
                }

    return metrics


def fit_split_conformal_quantiles(
    b_mean_cal: torch.Tensor,
    total_std_cal: torch.Tensor,
    b_ref_cal: torch.Tensor,
    nominal_levels: tuple[float, ...] = (0.50, 0.682689, 0.80, 0.90, 0.95),
) -> dict[str, Any]:
    """Fit distribution-free 5-DoF split-conformal scaling quantiles on a calibration split.

    Computes normalized nonconformity scores ``s = |b_mean - b_ref| / sigma_tot`` on the
    5 linearly independent entries ``(b_11, b_22, b_12, b_13, b_23)`` of the held-out
    validation split and returns the finite-sample conformal quantiles
    ``q_{1-alpha} = Quantile_{ceil((n+1)(1-alpha))/n}(s)`` (Lei et al. 2018).
    """
    err = (b_mean_cal - b_ref_cal).detach().cpu().numpy()
    std_tot = np.maximum(total_std_cal.detach().cpu().numpy(), 1e-8)
    ind_rows = (0, 1, 0, 0, 1)
    ind_cols = (0, 1, 1, 2, 2)
    scores = (np.abs(err[..., ind_rows, ind_cols]) / std_tot[..., ind_rows, ind_cols]).ravel()
    n_cal = int(scores.shape[0])
    quantiles: list[float] = []
    for alpha_bar in nominal_levels:
        q_level = min(math.ceil((n_cal + 1) * float(alpha_bar)) / max(n_cal, 1), 1.0)
        quantiles.append(float(np.quantile(scores, q_level, method="higher")))
    return {
        "n_calibration_scores": n_cal,
        "nominal": [float(a) for a in nominal_levels],
        "quantiles": quantiles,
    }


def evaluate_uq_calibration(
    b_mean: torch.Tensor,
    total_std: torch.Tensor,
    epistemic_std: torch.Tensor,
    aleatoric_std: torch.Tensor,
    b_ref: torch.Tensor,
    conformal_calibration: dict[str, Any] | None = None,
    weighted_conformal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate probabilistic calibration on the 5 independent components of traceless symmetric b.

    Evaluates multi-level coverage, Expected Calibration Error (ECE), reliability curve,
    Gaussian NLL, and optional split-conformalized coverage exclusively on the 5 linearly
    independent entries ``(b_11, b_22, b_12, b_13, b_23)`` to avoid duplicating symmetric
    off-diagonals and the redundant zero-trace entry ``b_33 = -(b_11 + b_22)``.
    """
    err = (b_mean - b_ref).detach().cpu().numpy()
    std_tot = np.maximum(total_std.detach().cpu().numpy(), 1e-8)
    std_epi = epistemic_std.detach().cpu().numpy()
    std_alea = aleatoric_std.detach().cpu().numpy()

    ind_rows = (0, 1, 0, 0, 1)
    ind_cols = (0, 1, 1, 2, 2)
    err_ind = err[..., ind_rows, ind_cols]
    std_ind = std_tot[..., ind_rows, ind_cols]
    epi_ind = std_epi[..., ind_rows, ind_cols]
    alea_ind = std_alea[..., ind_rows, ind_cols]

    z = np.abs(err_ind) / std_ind
    nominal_levels = [0.50, 0.682689, 0.80, 0.90, 0.95]
    z_thresholds = [0.674490, 1.0, 1.281552, 1.644854, 1.959964]
    empirical_levels = [float(np.mean(z <= z_thr)) for z_thr in z_thresholds]
    cov_50, cov_68, cov_80, cov_90, cov_95 = empirical_levels
    cal_ece = float(
        np.mean([abs(emp - nom) for emp, nom in zip(empirical_levels, nominal_levels, strict=True)])
    )
    nll = float(np.mean(0.5 * (np.log(2.0 * np.pi * std_ind**2) + (err_ind / std_ind) ** 2)))

    # Cellwise correlation between Frobenius error and total predictive uncertainty
    cell_err = np.sqrt(np.sum(err**2, axis=(-2, -1)))
    cell_std = np.sqrt(np.sum(std_tot**2, axis=(-2, -1)))
    if np.std(cell_err) > 1e-12 and np.std(cell_std) > 1e-12:
        corr = float(np.corrcoef(cell_err, cell_std)[0, 1])
    else:
        corr = 0.0

    result: dict[str, Any] = {
        "gaussian_nll": nll,
        "coverage_50pct": cov_50,
        "coverage_68pct": cov_68,
        "coverage_80pct": cov_80,
        "coverage_90pct": cov_90,
        "coverage_95pct": cov_95,
        "calibration_ece": cal_ece,
        "reliability_curve": {
            "nominal": nominal_levels,
            "empirical": empirical_levels,
        },
        "mean_total_std": float(np.mean(std_ind)),
        "mean_epistemic_std": float(np.mean(epi_ind)),
        "mean_aleatoric_std": float(np.mean(alea_ind)),
        "error_uncertainty_corr": corr,
    }
    if weighted_conformal is not None:
        result["conformal_uq"] = dict(weighted_conformal)
        result["conformal_coverage_unweighted"] = float(
            weighted_conformal["conformal_coverage_unweighted"]
        )
        result["conformal_coverage_weighted"] = float(
            weighted_conformal["conformal_coverage_weighted"]
        )
        result["conformal_mpiw"] = float(weighted_conformal["conformal_mpiw"])
    elif conformal_calibration is not None:
        c_nom = [float(a) for a in conformal_calibration["nominal"]]
        c_q = [float(q) for q in conformal_calibration["quantiles"]]
        c_emp = [float(np.mean(z <= q_val)) for q_val in c_q]
        c_ece = float(np.mean([abs(emp - nom) for emp, nom in zip(c_emp, c_nom, strict=True)]))
        c_mpiw = float(np.mean(2.0 * c_q[-1] * std_ind))
        result["conformal_uq"] = {
            "n_calibration_scores": int(conformal_calibration["n_calibration_scores"]),
            "nominal": c_nom,
            "quantiles": c_q,
            "empirical": c_emp,
            "coverage_68pct": c_emp[1] if len(c_emp) > 1 else c_emp[0],
            "coverage_95pct": c_emp[-1],
            "calibration_ece": c_ece,
            "q95_scale_vs_gaussian": float(c_q[-1] / 1.959964),
            "conformal_coverage_unweighted": c_emp[-1],
            "conformal_coverage_weighted": c_emp[-1],
            "conformal_mpiw": c_mpiw,
            "conformal_mpiw_unweighted": c_mpiw,
        }
        result["conformal_coverage_unweighted"] = c_emp[-1]
        result["conformal_coverage_weighted"] = c_emp[-1]
        result["conformal_mpiw"] = c_mpiw
    return result


def evaluate_wu2019_conditioning(
    b_pred: torch.Tensor,
    b_imp_pred: torch.Tensor,
    b_exp_pred: torch.Tensor,
    nu_t_pred: torch.Tensor,
    b_ref: torch.Tensor,
    grad_u: torch.Tensor,
    k: torch.Tensor,
) -> dict[str, float]:
    """Evaluate Wu et al. (2019) optimal eddy-viscosity accuracy and conditioning diagnostics.

    Compares predicted implicit/explicit decomposition ``(nu_t_pred, b_imp_pred, b_exp_pred)``
    against the exact DNS optimal projection ``(nu_t*, b_opt_lin, b_perp*)``:
      - ``b_opt_lin_rmse``: Frobenius RMSE of the implicit linear part vs ``-(nu_t*/k) S``
      - ``b_perp_rmse``: Frobenius RMSE of the explicit nonlinear part vs ``b_perp*``
      - ``log_nut_star_rmse``: scale-invariant RMSE of ``log(1 + nu_t / nu_scale)``
      - ``pred_explicit_anisotropy_ratio`` / ``ref_explicit_anisotropy_ratio``:
        ``||b_exp||_F / (||b||_F + eps)``, a local RANS conditioning proxy (lower/closer to
        DNS indicates less explicit forcing amplification in coupled momentum solvers).
    """
    b_ref_d = b_ref.detach().cpu().double()
    grad_u_d = grad_u.detach().cpu().double()
    k_d = k.detach().cpu().double()

    nu_t_star, b_opt_lin, b_perp_star = compute_optimal_eddy_viscosity(b_ref_d, grad_u_d, k_d)

    b_pred_d = b_pred.detach().cpu().double()
    b_imp_d = b_imp_pred.detach().cpu().double()
    b_exp_d = b_exp_pred.detach().cpu().double()
    nu_t_p = nu_t_pred.detach().cpu().double().reshape(nu_t_star.shape).clamp_min(0.0)

    b_opt_lin_rmse = float(torch.sqrt(torch.mean(torch.sum((b_imp_d - b_opt_lin) ** 2, dim=(-2, -1)))))
    b_perp_rmse = float(torch.sqrt(torch.mean(torch.sum((b_exp_d - b_perp_star) ** 2, dim=(-2, -1)))))

    nu_scale = float(torch.median(nu_t_star[nu_t_star > 0.0]).item()) if torch.any(nu_t_star > 0.0) else 1.0
    nu_scale = max(nu_scale, 1e-12)
    log_nut_rmse = float(
        torch.sqrt(torch.mean((torch.log1p(nu_t_p / nu_scale) - torch.log1p(nu_t_star / nu_scale)) ** 2))
    )

    pred_b_norm = torch.linalg.matrix_norm(b_pred_d, ord="fro")
    pred_exp_norm = torch.linalg.matrix_norm(b_exp_d, ord="fro")
    ref_b_norm = torch.linalg.matrix_norm(b_ref_d, ord="fro")
    ref_exp_norm = torch.linalg.matrix_norm(b_perp_star, ord="fro")

    pred_ratio = float(torch.mean(pred_exp_norm / (pred_b_norm + 1e-8)).item())
    ref_ratio = float(torch.mean(ref_exp_norm / (ref_b_norm + 1e-8)).item())
    return {
        "b_opt_lin_rmse": b_opt_lin_rmse,
        "b_perp_rmse": b_perp_rmse,
        "log_nut_star_rmse": log_nut_rmse,
        "pred_explicit_anisotropy_ratio": pred_ratio,
        "ref_explicit_anisotropy_ratio": ref_ratio,
    }
