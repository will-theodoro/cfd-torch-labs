"""Weighted Split-Conformal UQ in the 5-DoF space of Sym_0(R^3) under Covariate Shift.

Implements Tibshirani, Foygel Barber, Candes & Ramdas (2019, NeurIPS) weighted conformal
prediction over the 5 linearly independent components ``(b_11, b_22, b_12, b_13, b_23)``
of symmetric traceless Reynolds-stress anisotropy tensors:
  1. Estimates likelihood-ratio weights ``w(x) = p_test(x) / p_cal(x)`` strictly from
     standardized invariants ``(inv_cal, inv_test)`` without accessing test labels
     (zero data leakage) via deterministic float64 L2-regularized Newton-IRLS logistic
     regression over ``[x, x^2]`` features.
  2. Evaluates finite-sample weighted ``(1 - alpha)`` quantiles of normalized 5-DoF
     nonconformity scores ``s = |b_mean - b_ref| / sigma_tot``.
  3. Reports unweighted vs. weighted empirical coverage (``conformal_coverage_unweighted``,
     ``conformal_coverage_weighted``), sharpness via Mean Prediction Interval Width
     (``conformal_mpiw``), and Kish Effective Sample Size (``weight_ess``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

_IND_ROWS = (0, 1, 0, 0, 1)
_IND_COLS = (0, 1, 1, 2, 2)
_DEGENERATE_STD_TOL = 1.0e-6
_Z95_GAUSSIAN = 1.959964


def _to_numpy_f64(arr: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        out = arr.detach().cpu().to(torch.float64).numpy()
    else:
        out = np.asarray(arr, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError("Conformal UQ inputs must be finite (no NaN or Inf values).")
    return out


def extract_5dof_components(tensor: torch.Tensor | np.ndarray) -> np.ndarray:
    """Extract the 5 linearly independent components (b_11, b_22, b_12, b_13, b_23)."""
    arr = _to_numpy_f64(tensor)
    if arr.ndim < 2 or arr.shape[-2:] != (3, 3):
        raise ValueError(f"Expected anisotropy tensor of shape (..., 3, 3), got {arr.shape}")
    return np.ascontiguousarray(arr[..., _IND_ROWS, _IND_COLS])


def _stable_sigmoid(z: np.ndarray) -> np.ndarray:
    pos = z >= 0.0
    out = np.empty_like(z, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _build_classifier_features(
    inv_cal: np.ndarray,
    inv_test: np.ndarray,
    *,
    include_quadratic: bool = True,
    degenerate_std_tol: float = _DEGENERATE_STD_TOL,
    feature_clip: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build well-conditioned design matrices with degenerate invariant masking & intercept."""
    x_cal = np.atleast_2d(inv_cal)
    x_test = np.atleast_2d(inv_test)
    if x_cal.shape[1] != x_test.shape[1]:
        raise ValueError(
            f"inv_cal and inv_test must have matching feature dim, got "
            f"{x_cal.shape[1]} vs {x_test.shape[1]}"
        )

    pooled = np.concatenate([x_cal, x_test], axis=0)
    mean = np.mean(pooled, axis=0)
    std = np.std(pooled, axis=0)
    active = std > degenerate_std_tol
    safe_std = np.where(active, std, 1.0)

    z_cal = np.where(active, (x_cal - mean) / safe_std, 0.0)
    z_test = np.where(active, (x_test - mean) / safe_std, 0.0)
    z_cal = np.clip(z_cal, -feature_clip, feature_clip)
    z_test = np.clip(z_test, -feature_clip, feature_clip)

    blocks_cal = [np.ones((x_cal.shape[0], 1), dtype=np.float64), z_cal]
    blocks_test = [np.ones((x_test.shape[0], 1), dtype=np.float64), z_test]

    if include_quadratic:
        q_cal_raw = z_cal * z_cal
        q_test_raw = z_test * z_test
        q_pooled = np.concatenate([q_cal_raw, q_test_raw], axis=0)
        q_mean = np.mean(q_pooled, axis=0)
        q_std = np.std(q_pooled, axis=0)
        q_active = q_std > degenerate_std_tol
        q_safe_std = np.where(q_active, q_std, 1.0)
        q_cal = np.where(q_active, (q_cal_raw - q_mean) / q_safe_std, 0.0)
        q_test = np.where(q_active, (q_test_raw - q_mean) / q_safe_std, 0.0)
        blocks_cal.append(np.clip(q_cal, -feature_clip, feature_clip))
        blocks_test.append(np.clip(q_test, -feature_clip, feature_clip))

    return np.concatenate(blocks_cal, axis=1), np.concatenate(blocks_test, axis=1)


def estimate_likelihood_ratio_weights(
    inv_cal: torch.Tensor | np.ndarray,
    inv_test: torch.Tensor | np.ndarray,
    *,
    l2_reg: float = 1.0,
    max_log_weight: float = 6.0,
    include_quadratic: bool = True,
    max_iter: int = 30,
    tol: float = 1.0e-7,
) -> dict[str, Any]:
    """Estimate covariate-shift likelihood ratios ``w(x) = p_test(x) / p_cal(x)``.

    Uses class-balanced L2-regularized logistic regression solved deterministically in
    ``float64`` via damped Newton-IRLS over standardized invariants (zero label leakage).
    Under i.i.d. draws ``p_test == p_cal``, the global optimum shrinks log-odds toward zero,
    yielding uniform weights ``w_i -> 1`` and ``ESS / n_cal -> 1``.
    """
    x_cal = _to_numpy_f64(inv_cal)
    x_test = _to_numpy_f64(inv_test)
    if x_cal.ndim != 2 or x_test.ndim != 2:
        raise ValueError(
            f"Expected 2D invariant arrays (N, d), got inv_cal={x_cal.shape}, inv_test={x_test.shape}"
        )
    n_cal, n_test = x_cal.shape[0], x_test.shape[0]
    if n_cal < 1 or n_test < 1:
        raise ValueError("inv_cal and inv_test must each contain at least one sample.")

    phi_cal, phi_test = _build_classifier_features(
        x_cal, x_test, include_quadratic=include_quadratic
    )
    phi = np.concatenate([phi_cal, phi_test], axis=0)
    y = np.concatenate(
        [np.zeros(n_cal, dtype=np.float64), np.ones(n_test, dtype=np.float64)], axis=0
    )
    # Class-balanced sample weights so class prior odds are 1:1 -> exp(logit) == p_test / p_cal
    sample_w = np.concatenate(
        [
            np.full(n_cal, 0.5 / n_cal, dtype=np.float64),
            np.full(n_test, 0.5 / n_test, dtype=np.float64),
        ],
        axis=0,
    )

    p_dim = phi.shape[1]
    n_eff = float(min(n_cal, n_test))
    reg_eff = max(float(l2_reg) / max(n_eff, 1.0), 1.0e-3)
    reg_diag = np.full(p_dim, reg_eff, dtype=np.float64)
    reg_diag[0] = 1.0e-8  # Intercept unpenalized up to tiny numerical jitter

    theta = np.zeros(p_dim, dtype=np.float64)

    def _objective(th: np.ndarray) -> float:
        eta = phi @ th
        # Numerically stable log(1 + exp(eta)) - y * eta
        loss = np.logaddexp(0.0, eta) - y * eta
        return float(np.dot(sample_w, loss) + 0.5 * np.dot(reg_diag, th * th))

    obj = _objective(theta)
    for _ in range(max_iter):
        eta = phi @ theta
        prob = _stable_sigmoid(eta)
        grad = phi.T @ (sample_w * (prob - y)) + reg_diag * theta
        hess_w = sample_w * np.maximum(prob * (1.0 - prob), 1.0e-12)
        hess = (phi.T * hess_w) @ phi
        hess[np.diag_indices(p_dim)] += reg_diag

        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]

        if not np.isfinite(step).all():
            break

        # Backtracking line search ensuring monotone descent on the strictly convex objective
        alpha_ls = 1.0
        accepted = False
        for _ in range(12):
            cand = theta - alpha_ls * step
            cand_obj = _objective(cand)
            if np.isfinite(cand_obj) and cand_obj <= obj + 1.0e-12:
                theta = cand
                obj = cand_obj
                accepted = True
                break
            alpha_ls *= 0.5
        if not accepted or float(np.max(np.abs(alpha_ls * step))) < tol:
            break

    log_w_cal = np.clip(phi_cal @ theta, -max_log_weight, max_log_weight)
    log_w_test = np.clip(phi_test @ theta, -max_log_weight, max_log_weight)
    w_cal_raw = np.exp(log_w_cal)
    w_test_raw = np.exp(log_w_test)

    # Rescale both cal and test weights by 1 / mean(w_cal) (leaves Tibshirani ratios invariant)
    scale = float(np.mean(w_cal_raw))
    if not math.isfinite(scale) or scale <= 0.0:
        w_cal = np.ones(n_cal, dtype=np.float64)
        w_test = np.ones(n_test, dtype=np.float64)
    else:
        w_cal = w_cal_raw / scale
        w_test = w_test_raw / scale

    sum_w = float(np.sum(w_cal))
    sum_w2 = float(np.sum(w_cal * w_cal))
    ess = (sum_w * sum_w) / max(sum_w2, 1.0e-12)
    return {
        "weights_cal": w_cal,
        "weights_test": w_test,
        "ess": float(ess),
        "ess_ratio": float(ess / n_cal),
        "weight_min": float(np.min(w_cal)),
        "weight_max": float(np.max(w_cal)),
        "weight_mean": float(np.mean(w_cal)),
        "weight_std": float(np.std(w_cal)),
    }


def weighted_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    alpha: float,
    test_weights: np.ndarray | float = 1.0,
) -> np.ndarray | float:
    """Compute exact Tibshirani et al. (2019) weighted ``(1 - alpha)`` conformal quantile.

    For sorted calibration scores ``s_(1) <= ... <= s_(N)`` with positive weights ``w_(k)``,
    evaluates ``inf { s_(k) : sum_{r<=k} w_(r) / (sum_r w_(r) + w_test) >= 1 - alpha }``,
    capping at ``s_(N)`` when ``w_test / (W + w_test) > alpha`` to guarantee finite widths.
    When all weights are uniform ``1.0``, this equals ``Quantile_{ceil((N+1)(1-alpha))/N}``.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    s_arr = np.asarray(scores, dtype=np.float64).ravel()
    w_arr = np.asarray(weights, dtype=np.float64).ravel()
    if s_arr.shape != w_arr.shape or s_arr.size == 0:
        raise ValueError("scores and weights must be non-empty 1D arrays of matching shape.")
    if not (np.isfinite(s_arr).all() and np.isfinite(w_arr).all() and np.all(w_arr > 0.0)):
        raise ValueError("scores must be finite and weights must be strictly positive and finite.")

    order = np.argsort(s_arr, kind="mergesort")
    s_sorted = s_arr[order]
    cum_w = np.cumsum(w_arr[order])
    total_w = float(cum_w[-1])
    target = 1.0 - float(alpha)

    if np.ndim(test_weights) == 0:
        w_t = float(test_weights)
        thresh = target * (total_w + w_t)
        idx = int(np.searchsorted(cum_w, thresh, side="left"))
        idx = min(idx, s_sorted.size - 1)
        return float(s_sorted[idx])

    w_t_arr = np.asarray(test_weights, dtype=np.float64)
    thresh_arr = target * (total_w + w_t_arr)
    idx_arr = np.clip(np.searchsorted(cum_w, thresh_arr, side="left"), 0, s_sorted.size - 1)
    return np.asarray(s_sorted[idx_arr], dtype=np.float64)


def evaluate_weighted_conformal_5dof(
    *,
    b_mean_cal: torch.Tensor | np.ndarray,
    total_std_cal: torch.Tensor | np.ndarray,
    b_ref_cal: torch.Tensor | np.ndarray,
    b_mean_test: torch.Tensor | np.ndarray,
    total_std_test: torch.Tensor | np.ndarray,
    b_ref_test: torch.Tensor | np.ndarray,
    inv_cal: torch.Tensor | np.ndarray | None = None,
    inv_test: torch.Tensor | np.ndarray | None = None,
    alpha: float = 0.05,
    nominal_levels: tuple[float, ...] = (0.50, 0.682689, 0.80, 0.90, 0.95),
    l2_reg: float = 1.0,
    max_log_weight: float = 6.0,
    include_quadratic: bool = True,
    std_floor: float = 1.0e-8,
) -> dict[str, Any]:
    """Evaluate unweighted and Tibshirani (2019) weighted split-conformal UQ in 5-DoF Sym_0(R^3).

    Returns metrics including:
      - ``conformal_coverage_unweighted``: empirical ``(1 - alpha)`` coverage with uniform weights
      - ``conformal_coverage_weighted``: empirical ``(1 - alpha)`` coverage with density-ratio weights
      - ``conformal_mpiw``: Mean Prediction Interval Width (sharpness) of weighted ``(1 - alpha)``
        intervals across the 5 independent components
      - ``conformal_mpiw_unweighted``: sharpness of unweighted ``(1 - alpha)`` intervals
      - Full multi-level reliability curve, ECE, and Kish ESS diagnostics.
    """
    err_cal = extract_5dof_components(b_mean_cal) - extract_5dof_components(b_ref_cal)
    std_cal = np.maximum(extract_5dof_components(total_std_cal), std_floor)
    scores_cal_2d = np.abs(err_cal) / std_cal  # (n_cal, 5)
    n_cal_cells = int(scores_cal_2d.shape[0])
    scores_cal = scores_cal_2d.ravel()  # (5 * n_cal,)
    n_cal_scores = int(scores_cal.size)

    err_test = extract_5dof_components(b_mean_test) - extract_5dof_components(b_ref_test)
    std_test = np.maximum(extract_5dof_components(total_std_test), std_floor)
    z_test = np.abs(err_test) / std_test  # (n_test, 5)
    n_test_cells = int(z_test.shape[0])

    if inv_cal is not None and inv_test is not None:
        w_info = estimate_likelihood_ratio_weights(
            inv_cal=inv_cal,
            inv_test=inv_test,
            l2_reg=l2_reg,
            max_log_weight=max_log_weight,
            include_quadratic=include_quadratic,
        )
        w_cal_cells = w_info["weights_cal"]
        w_test_cells = w_info["weights_test"]
        weighted_active = True
    else:
        w_cal_cells = np.ones(n_cal_cells, dtype=np.float64)
        w_test_cells = np.ones(n_test_cells, dtype=np.float64)
        w_info = {
            "ess": float(n_cal_cells),
            "ess_ratio": 1.0,
            "weight_min": 1.0,
            "weight_max": 1.0,
            "weight_mean": 1.0,
            "weight_std": 0.0,
        }
        weighted_active = False

    w_cal_5dof = np.repeat(w_cal_cells, 5)
    w_unif_5dof = np.ones(n_cal_scores, dtype=np.float64)

    # Multi-level curve (unweighted + weighted)
    nom_list = [float(lvl) for lvl in nominal_levels]
    q_unw_list: list[float] = []
    q_w_mean_list: list[float] = []
    emp_unw_list: list[float] = []
    emp_w_list: list[float] = []
    mpiw_unw_list: list[float] = []
    mpiw_w_list: list[float] = []

    for lvl in nom_list:
        lvl_alpha = 1.0 - lvl
        q_u = float(weighted_conformal_quantile(scores_cal, w_unif_5dof, lvl_alpha, 1.0))
        q_w_vec = np.asarray(
            weighted_conformal_quantile(scores_cal, w_cal_5dof, lvl_alpha, w_test_cells),
            dtype=np.float64,
        )
        q_unw_list.append(q_u)
        q_w_mean_list.append(float(np.mean(q_w_vec)))
        emp_unw_list.append(float(np.mean(z_test <= q_u)))
        emp_w_list.append(float(np.mean(z_test <= q_w_vec[:, None])))
        mpiw_unw_list.append(float(np.mean(2.0 * q_u * std_test)))
        mpiw_w_list.append(float(np.mean(2.0 * q_w_vec[:, None] * std_test)))

    # Target (1 - alpha) primary metrics
    q_unw_alpha = float(weighted_conformal_quantile(scores_cal, w_unif_5dof, alpha, 1.0))
    q_w_alpha_vec = np.asarray(
        weighted_conformal_quantile(scores_cal, w_cal_5dof, alpha, w_test_cells),
        dtype=np.float64,
    )
    cov_unweighted = float(np.mean(z_test <= q_unw_alpha))
    cov_weighted = float(np.mean(z_test <= q_w_alpha_vec[:, None]))
    mpiw_unweighted = float(np.mean(2.0 * q_unw_alpha * std_test))
    mpiw_weighted = float(np.mean(2.0 * q_w_alpha_vec[:, None] * std_test))

    ece_unw = float(
        np.mean([abs(emp - nom) for emp, nom in zip(emp_unw_list, nom_list, strict=True)])
    )
    ece_w = float(np.mean([abs(emp - nom) for emp, nom in zip(emp_w_list, nom_list, strict=True)]))

    return {
        "n_calibration_scores": n_cal_scores,
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "weighted_active": weighted_active,
        "nominal": nom_list,
        "quantiles": q_unw_list,
        "quantiles_weighted_mean": q_w_mean_list,
        "empirical": emp_unw_list,
        "empirical_weighted": emp_w_list,
        "mpiw_unweighted_curve": mpiw_unw_list,
        "mpiw_weighted_curve": mpiw_w_list,
        "coverage_68pct": emp_unw_list[1] if len(emp_unw_list) > 1 else emp_unw_list[0],
        "coverage_95pct": emp_unw_list[-1],
        "calibration_ece": ece_unw,
        "calibration_ece_weighted": ece_w,
        "q95_scale_vs_gaussian": float(q_unw_list[-1] / _Z95_GAUSSIAN),
        "q95_weighted_scale_vs_gaussian": float(q_w_mean_list[-1] / _Z95_GAUSSIAN),
        "conformal_coverage_unweighted": cov_unweighted,
        "conformal_coverage_weighted": cov_weighted,
        "conformal_mpiw": mpiw_weighted,
        "conformal_mpiw_unweighted": mpiw_unweighted,
        "quantile_unweighted": q_unw_alpha,
        "quantile_weighted_mean": float(np.mean(q_w_alpha_vec)),
        "weight_ess": float(w_info["ess"]),
        "weight_ess_ratio": float(w_info["ess_ratio"]),
        "weight_min": float(w_info["weight_min"]),
        "weight_max": float(w_info["weight_max"]),
        "weight_mean": float(w_info["weight_mean"]),
        "weight_std": float(w_info["weight_std"]),
    }
