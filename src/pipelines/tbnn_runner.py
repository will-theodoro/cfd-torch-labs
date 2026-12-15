"""End-to-end TBNN training, UQ calibration, leave-Re-out validation, and a posteriori duct RANS."""

from __future__ import annotations

import csv
import gc
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import TensorDataset

from src.benchmarks.duct_anisotropy import (
    evaluate_anisotropy_predictions,
    evaluate_uq_calibration,
    evaluate_wu2019_conditioning,
    fit_split_conformal_quantiles,
)
from src.core.registry import MODEL_REGISTRY
from src.data.turbulence_dataset import (
    TurbulenceCase,
    compute_geometry_sample_weights,
    generate_synthetic_square_duct_case,
    load_npz_case,
    prepare_tbnn_features,
    sanitize_standardize_std,
    validate_physical_split,
)
from src.models.turbulence import (
    BaseTBNN,
    DeepEnsembleTBNN,
    HeteroscedasticTBNN,
    Wu2019OptimalNutTBNN,
)
from src.physics.turbulence.conformal_uq import evaluate_weighted_conformal_5dof
from src.physics.turbulence.kinematics import (
    compute_boussinesq_anisotropy,
    compute_optimal_eddy_viscosity,
    compute_rans_eddy_viscosity_anisotropy,
    decompose_velocity_gradient,
    nondimensionalize_strain_rotation,
    split_implicit_explicit_anisotropy,
)
from src.physics.turbulence.pope_basis import (
    compute_pope_invariants,
    compute_pope_tensor_basis,
    normalize_invariants,
)
from src.physics.turbulence.realizability import (
    is_realizable,
    project_realizable,
    realizability_penalty_loss,
    realizability_violation_rate,
)
from src.physics.turbulence.wu2018_invariants import (
    compute_wu2018_invariants,
    nondimensionalize_pressure_tke_gradients,
)
from src.pipelines.tbnn_config import (
    TBNNExperimentConfig,
    save_tbnn_config,
    tbnn_config_from_dict,
    tbnn_config_to_dict,
)
from src.solvers.duct_secondary_rans import (
    evaluate_aposteriori_duct_flow,
    solve_duct_secondary_flow,
)
from src.solvers.implicit_diff_rans import solve_differentiable_duct_rans
from src.utils.reproducibility import (
    collect_environment_metadata,
    resolve_device,
    resolve_dtype,
    set_seed,
)
from src.utils.tbnn_visualization import (
    plot_anisotropy_parity,
    plot_aposteriori_secondary_flow,
    plot_barycentric_map,
    plot_duct_normal_anisotropy_section,
    plot_tbnn_history,
    plot_uq_diagnostics,
    plot_uq_reliability_diagram,
)
from src.utils.telemetry import HardwareTelemetry, save_telemetry


def build_tbnn_model(cfg: TBNNExperimentConfig) -> BaseTBNN:
    """Instantiate a registered TBNN model from configuration."""
    m = cfg.model
    model_cls = MODEL_REGISTRY.get(m.name)
    if m.name == "boussinesq":
        return model_cls(c_mu=m.c_mu, n_invariants=m.n_invariants, n_basis=m.n_basis)
    if m.name == "ling_tbnn":
        return model_cls(
            n_invariants=m.n_invariants,
            n_basis=m.n_basis,
            hidden_dim=m.hidden_dim,
            num_layers=m.num_layers,
            activation=m.activation,
            dropout=m.dropout,
        )
    if m.name in ("residual_tbnn", "wu2019_optimal_nut", "implicit_rans_tbnn"):
        return model_cls(
            n_invariants=m.n_invariants,
            n_basis=m.n_basis,
            hidden_dim=m.hidden_dim,
            num_blocks=m.num_blocks,
            activation=m.activation,
            dropout=m.dropout,
            c_mu_anchor=m.c_mu,
        )
    if m.name == "heteroscedastic_tbnn":
        return model_cls(
            n_invariants=m.n_invariants,
            n_basis=m.n_basis,
            hidden_dim=m.hidden_dim,
            num_blocks=m.num_blocks,
            activation=m.activation,
            dropout=m.dropout,
            c_mu_anchor=m.c_mu,
        )
    if m.name == "ensemble_tbnn":
        return model_cls(
            n_invariants=m.n_invariants,
            n_basis=m.n_basis,
            hidden_dim=m.hidden_dim,
            num_blocks=m.num_blocks,
            activation=m.activation,
            dropout=m.dropout,
            c_mu_anchor=m.c_mu,
            ensemble_size=m.ensemble_size,
        )
    return model_cls(n_invariants=m.n_invariants, n_basis=m.n_basis)


@dataclass(frozen=True)
class CoupledDuctClosureContext:
    """Grid geometry and base RANS fields required for two-way coupled duct closure evaluation."""

    base_grad_u: torch.Tensor  # (ny, nz, 3, 3) float64
    k_f64: torch.Tensor  # (ny * nz,) float64
    eps_f64: torch.Tensor  # (ny * nz,) float64
    grad_p_f64: torch.Tensor | None
    grad_k_f64: torch.Tensor | None
    base_u_mean: torch.Tensor | None  # (ny, nz, 3) float64
    dy: float
    dz: float
    ny: int
    nz: int
    device: torch.device
    dtype: torch.dtype


def _make_coupled_duct_closure(
    model: BaseTBNN,
    cfg: TBNNExperimentConfig,
    feature_stats: dict[str, Any],
    ctx: CoupledDuctClosureContext,
):
    """Build a two-way coupled closure callback re-evaluating TBNN on evolving (V, W).

    Uses ``split_implicit_explicit_anisotropy`` so that ``nu_t_eff >= 0`` everywhere while
    strictly conserving ``b_imp + b_exp == b_total`` even in antidiffusive cells (``g^(1) > 0``).
    """
    inv_mean_f64 = torch.tensor(feature_stats["mean"], dtype=torch.float64)
    inv_std_f64 = sanitize_standardize_std(torch.tensor(feature_stats["std"], dtype=torch.float64))

    def _coupled_closure(
        v_vel: torch.Tensor,
        w_vel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v_cpu = v_vel.detach().cpu().double()
        w_cpu = w_vel.detach().cpu().double()
        gu = ctx.base_grad_u.clone()
        gu[1:-1, :, 1, 1] = (v_cpu[2:, :] - v_cpu[:-2, :]) / (2.0 * ctx.dy)
        gu[:, 1:-1, 1, 2] = (v_cpu[:, 2:] - v_cpu[:, :-2]) / (2.0 * ctx.dz)
        gu[1:-1, :, 2, 1] = (w_cpu[2:, :] - w_cpu[:-2, :]) / (2.0 * ctx.dy)
        gu[:, 1:-1, 2, 2] = (w_cpu[:, 2:] - w_cpu[:, :-2]) / (2.0 * ctx.dz)
        gu_flat = gu.reshape(-1, 3, 3)

        s_t, r_t = decompose_velocity_gradient(gu_flat, enforce_traceless_s=True)
        s_hat, r_hat = nondimensionalize_strain_rotation(
            s_t,
            r_t,
            ctx.k_f64,
            ctx.eps_f64,
            scaling=cfg.features.scaling,
            max_norm=cfg.features.max_norm,
        )
        if cfg.features.invariant_set == "pope5":
            raw_inv = compute_pope_invariants(s_hat, r_hat)
        else:
            assert ctx.grad_p_f64 is not None and ctx.grad_k_f64 is not None
            u_m: torch.Tensor | None = None
            if ctx.base_u_mean is not None:
                u_upd = ctx.base_u_mean.clone()
                u_upd[:, :, 1] = v_cpu
                u_upd[:, :, 2] = w_cpu
                u_m = u_upd.reshape(-1, 3)
            a_p, a_k = nondimensionalize_pressure_tke_gradients(
                ctx.grad_p_f64, ctx.grad_k_f64, ctx.k_f64, ctx.eps_f64, u_mean=u_m, grad_u=gu_flat
            )
            raw_inv = compute_wu2018_invariants(s_hat, r_hat, a_p, a_k)
        inv_s = normalize_invariants(raw_inv, mode=cfg.features.invariant_norm)
        if cfg.features.standardize:
            inv_s = (inv_s - inv_mean_f64) / inv_std_f64
        bas_u = compute_pope_tensor_basis(s_hat, r_hat)
        with torch.no_grad():
            bl, bn, c = model.predict_decomposed(
                inv_s.to(device=ctx.device, dtype=ctx.dtype),
                bas_u.to(device=ctx.device, dtype=ctx.dtype),
            )
            bt = (bl + bn).cpu().double()
            if cfg.training.enforce_realizability_eval:
                bt = project_realizable(bt)
            _, b_exp, nt = split_implicit_explicit_anisotropy(
                b_total=bt,
                g1=c[:, 0].cpu().double(),
                grad_u=gu_flat,
                k=ctx.k_f64,
                epsilon=ctx.eps_f64,
                scaling=cfg.features.scaling,
                max_norm=cfg.features.max_norm,
            )
        return b_exp.reshape(ctx.ny, ctx.nz, 3, 3), nt.reshape(ctx.ny, ctx.nz)

    return _coupled_closure


def _is_uq_model(model: BaseTBNN) -> bool:
    return isinstance(model, (HeteroscedasticTBNN, DeepEnsembleTBNN))


def _load_split_cases(
    cfg: TBNNExperimentConfig,
) -> tuple[list[TurbulenceCase], list[TurbulenceCase], list[TurbulenceCase]]:
    ds = cfg.dataset
    if ds.source == "synthetic_duct":
        if not ds.val_reynolds:
            raise ValueError(
                "dataset.val_reynolds must be non-empty to prevent test-set leakage into "
                "early stopping / checkpoint selection."
            )
        train_cases = [
            generate_synthetic_square_duct_case(
                re, grid_size=ds.synthetic_grid_size, seed=cfg.seed
            )
            for re in ds.train_reynolds
        ]
        val_cases = [
            generate_synthetic_square_duct_case(
                re, grid_size=ds.synthetic_grid_size, seed=cfg.seed + 17
            )
            for re in ds.val_reynolds
        ]
        test_cases = [
            generate_synthetic_square_duct_case(
                re, grid_size=ds.synthetic_grid_size, seed=cfg.seed + 31
            )
            for re in ds.test_reynolds
        ]
        validate_physical_split(train_cases, val_cases, test_cases, protocol=ds.split_protocol)
        return train_cases, val_cases, test_cases

    if not ds.val_files:
        raise ValueError(
            "dataset.val_files must be non-empty to prevent test-set leakage into "
            "early stopping / checkpoint selection."
        )
    train_cases = [load_npz_case(p, openfoam_grad=ds.openfoam_grad) for p in ds.train_files]
    val_cases = [load_npz_case(p, openfoam_grad=ds.openfoam_grad) for p in ds.val_files]
    test_cases = [load_npz_case(p, openfoam_grad=ds.openfoam_grad) for p in ds.test_files]
    validate_physical_split(train_cases, val_cases, test_cases, protocol=ds.split_protocol)
    return train_cases, val_cases, test_cases


def _dataset_cache_key(cfg: TBNNExperimentConfig) -> tuple[Any, ...]:
    """Build a deterministic cache key for raw split cases (safe across multi-seed runs)."""
    ds = cfg.dataset
    if ds.source == "synthetic_duct":
        return (
            "synthetic_duct",
            int(cfg.seed),
            tuple(float(r) for r in ds.train_reynolds),
            tuple(float(r) for r in ds.val_reynolds),
            tuple(float(r) for r in ds.test_reynolds),
            int(ds.synthetic_grid_size),
            ds.split_protocol,
        )
    return (
        "npz",
        tuple(str(p) for p in ds.train_files),
        tuple(str(p) for p in ds.val_files),
        tuple(str(p) for p in ds.test_files),
        bool(ds.openfoam_grad),
        ds.split_protocol,
    )


def _feature_cache_key(cfg: TBNNExperimentConfig, dtype: torch.dtype) -> tuple[Any, ...]:
    """Build a deterministic cache key for prepared train/val/test TensorDatasets."""
    f = cfg.features
    return (
        _dataset_cache_key(cfg),
        f.scaling,
        f.invariant_set,
        f.invariant_norm,
        None if f.max_norm is None else float(f.max_norm),
        bool(f.standardize),
        str(dtype),
    )


def _load_or_cache_split_features(
    cfg: TBNNExperimentConfig,
    dtype: torch.dtype,
    split_cache: dict[str, Any] | None = None,
) -> tuple[
    list[TurbulenceCase],
    list[TurbulenceCase],
    list[TurbulenceCase],
    TensorDataset,
    TensorDataset,
    dict[str, TensorDataset],
    dict[str, Any],
]:
    """Load split cases and prepare train/val/test features once per unique dataset+feature key."""
    cases_key = _dataset_cache_key(cfg)
    feat_key = _feature_cache_key(cfg, dtype)

    if split_cache is not None and split_cache.get("cases_key") == cases_key:
        train_cases, val_cases, test_cases = split_cache["cases"]
    else:
        train_cases, val_cases, test_cases = _load_split_cases(cfg)
        if split_cache is not None:
            split_cache["cases_key"] = cases_key
            split_cache["cases"] = (train_cases, val_cases, test_cases)

    if split_cache is not None and split_cache.get("features_key") == feat_key:
        train_ds, val_ds, test_datasets, feature_stats = split_cache["features"]
        return train_cases, val_cases, test_cases, train_ds, val_ds, test_datasets, feature_stats

    if split_cache is not None and "features" in split_cache:
        # Evict previous feature representation (e.g., pope5 -> wu47) before allocating new tensors
        del split_cache["features"]
        split_cache.pop("features_key", None)
        gc.collect()

    train_ds, feature_stats = prepare_tbnn_features(
        train_cases,
        scaling=cfg.features.scaling,
        invariant_set=cfg.features.invariant_set,
        invariant_norm=cfg.features.invariant_norm,
        max_norm=cfg.features.max_norm,
        standardize=cfg.features.standardize,
        standardize_stats=None,
        dtype=dtype,
    )
    val_ds, _ = prepare_tbnn_features(
        val_cases,
        scaling=cfg.features.scaling,
        invariant_set=cfg.features.invariant_set,
        invariant_norm=cfg.features.invariant_norm,
        max_norm=cfg.features.max_norm,
        standardize=cfg.features.standardize,
        standardize_stats=feature_stats,
        dtype=dtype,
    )
    test_datasets: dict[str, TensorDataset] = {}
    for case in test_cases:
        ds_case, _ = prepare_tbnn_features(
            [case],
            scaling=cfg.features.scaling,
            invariant_set=cfg.features.invariant_set,
            invariant_norm=cfg.features.invariant_norm,
            max_norm=cfg.features.max_norm,
            openfoam_grad=False,
            standardize=cfg.features.standardize,
            standardize_stats=feature_stats,
            dtype=dtype,
        )
        test_datasets[case.name] = ds_case

    if split_cache is not None:
        split_cache["features_key"] = feat_key
        split_cache["features"] = (train_ds, val_ds, test_datasets, feature_stats)

    return train_cases, val_cases, test_cases, train_ds, val_ds, test_datasets, feature_stats


def _should_preload_to_device(
    tensors: tuple[torch.Tensor, ...],
    device: torch.device,
    override: bool | None = None,
) -> bool:
    """Decide safely whether training/validation tensors should reside permanently on ``device``.

    On CPU tensors are already resident in RAM (no transfer needed). On CUDA/MPS, auto mode
    preloads whenever the combined tensor footprint fits comfortably inside available VRAM
    (<= 50% of free CUDA memory and <= 2 GiB cap; <= 1 GiB cap on MPS).
    """
    if device.type == "cpu":
        return False
    if override is not None:
        return bool(override)
    total_bytes = sum(t.numel() * t.element_size() for t in tensors)
    if device.type == "cuda":
        try:
            free_bytes, _ = torch.cuda.mem_get_info(device)
        except Exception:
            free_bytes = 2 * 1024**3
        budget = min(int(free_bytes * 0.5), 2 * 1024**3)
        return total_bytes <= budget
    if device.type == "mps":
        return total_bytes <= 1 * 1024**3
    return False


def _evaluate_val_epoch(
    model: BaseTBNN,
    val_inv: torch.Tensor,
    val_basis: torch.Tensor,
    val_b_ref: torch.Tensor,
    device: torch.device,
    batch_size: int = 16384,
) -> tuple[float, float]:
    """Compute validation MSE and raw realizability violation rate on ``device`` with 1 sync."""
    model.eval()
    n_total = val_inv.shape[0]
    accum_dtype = torch.float32 if device.type == "mps" else torch.float64
    sq_err_sum = torch.zeros((), device=device, dtype=accum_dtype)
    valid_sum = torch.zeros((), device=device, dtype=accum_dtype)
    already_on_dev = val_inv.device == device

    with torch.inference_mode():
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            if already_on_dev:
                inv_d = val_inv[start:end]
                basis_d = val_basis[start:end]
                b_ref_d = val_b_ref[start:end]
            else:
                inv_d = val_inv[start:end].to(device, non_blocking=True)
                basis_d = val_basis[start:end].to(device, non_blocking=True)
                b_ref_d = val_b_ref[start:end].to(device, non_blocking=True)
            b_hat = model(inv_d, basis_d, enforce_realizability=False)
            diff = b_hat - b_ref_d
            sq_err_sum.add_(torch.sum(diff * diff, dtype=accum_dtype))
            valid_sum.add_(torch.sum(is_realizable(b_hat), dtype=accum_dtype))

    # Single host synchronization per epoch for both scalar validation metrics
    sq_val, valid_val = torch.stack([sq_err_sum, valid_sum]).tolist()
    val_mse = float(sq_val) / max(n_total * 9, 1)
    val_real_viol = float(1.0 - valid_val / max(n_total, 1))
    return val_mse, val_real_viol


def _predict_dataset(
    model: BaseTBNN,
    dataset: TensorDataset,
    device: torch.device,
    batch_size: int = 8192,
    enforce_realizability: bool = False,
) -> dict[str, torch.Tensor]:
    """Run vectorized batched inference returning b_pred (and UQ stds when supported) on CPU."""
    model.eval()
    inv_all, basis_all, b_ref_all, k_all = dataset.tensors
    n_total = inv_all.shape[0]
    preds: list[torch.Tensor] = []
    epi_stds, alea_stds, tot_stds = [], [], []
    uq = _is_uq_model(model)

    with torch.inference_mode():
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            inv_d = inv_all[start:end].to(device)
            basis_d = basis_all[start:end].to(device)
            if uq:
                assert isinstance(model, (HeteroscedasticTBNN, DeepEnsembleTBNN))
                out = model.predict_with_uncertainty(
                    inv_d, basis_d, enforce_realizability=enforce_realizability
                )
                preds.append(out.mean.cpu())
                epi_stds.append(out.epistemic_std.cpu())
                alea_stds.append(out.aleatoric_std.cpu())
                tot_stds.append(out.total_std.cpu())
            else:
                b_hat = model(inv_d, basis_d, enforce_realizability=enforce_realizability)
                preds.append(b_hat.cpu())

    result: dict[str, torch.Tensor] = {
        "b_pred": torch.cat(preds, dim=0),
        "b_ref": b_ref_all.cpu(),
        "k": k_all.cpu(),
    }
    if uq:
        result["epistemic_std"] = torch.cat(epi_stds, dim=0)
        result["aleatoric_std"] = torch.cat(alea_stds, dim=0)
        result["total_std"] = torch.cat(tot_stds, dim=0)
    return result


def _compute_batch_loss(
    model: BaseTBNN,
    inv: torch.Tensor | list[torch.Tensor],
    basis: torch.Tensor | list[torch.Tensor],
    b_ref: torch.Tensor | list[torch.Tensor],
    cfg: TBNNExperimentConfig,
) -> torch.Tensor:
    if isinstance(model, DeepEnsembleTBNN):
        loss, preds_list, coeffs_list = model.ensemble_beta_nll_loss(
            inv, basis, b_ref, beta=cfg.training.beta_nll
        )
        if cfg.training.lambda_realizability > 0.0:
            # Single batched eigvalsh over (M, B, 3, 3) — identical mean to per-member loop
            real_pen = realizability_penalty_loss(torch.stack(preds_list, dim=0))
            loss = loss + cfg.training.lambda_realizability * real_pen
        if cfg.training.lambda_coeff_l2 > 0.0:
            c_pen = torch.mean(torch.stack(coeffs_list, dim=0) ** 2)
            loss = loss + cfg.training.lambda_coeff_l2 * c_pen
        return loss

    assert isinstance(inv, torch.Tensor)
    assert isinstance(basis, torch.Tensor)
    assert isinstance(b_ref, torch.Tensor)

    if isinstance(model, HeteroscedasticTBNN):
        loss, b_pred, coeffs = model.beta_nll_loss(inv, basis, b_ref, beta=cfg.training.beta_nll)
        if cfg.training.lambda_realizability > 0.0:
            loss = loss + cfg.training.lambda_realizability * realizability_penalty_loss(b_pred)
        if cfg.training.lambda_coeff_l2 > 0.0:
            loss = loss + cfg.training.lambda_coeff_l2 * torch.mean(coeffs**2)
        return loss

    if isinstance(model, Wu2019OptimalNutTBNN):
        b_lin, b_perp, coeffs = model.predict_decomposed(inv, basis)
        b_pred = b_lin + b_perp
        # Exact optimal projection of b_ref onto T^(1) (mathematically identical to S projection)
        t1 = basis[..., 0, :, :]
        t1_norm_sq = torch.sum(t1 * t1, dim=(-2, -1), keepdim=True)
        proj_coeff = torch.clamp(
            torch.sum(b_ref * t1, dim=(-2, -1), keepdim=True) / (t1_norm_sq + 1e-12),
            max=0.0,
        )
        proj_coeff = torch.where(t1_norm_sq > 1e-12, proj_coeff, torch.zeros_like(proj_coeff))
        b_opt_lin_ref = proj_coeff * t1
        b_perp_ref = b_ref - b_opt_lin_ref

        loss = (
            torch.mean((b_pred - b_ref) ** 2)
            + cfg.training.lambda_nut_star * torch.mean((b_lin - b_opt_lin_ref) ** 2)
            + cfg.training.lambda_b_perp * torch.mean((b_perp - b_perp_ref) ** 2)
        )
        if cfg.training.lambda_realizability > 0.0:
            loss = loss + cfg.training.lambda_realizability * realizability_penalty_loss(b_pred)
        if cfg.training.lambda_coeff_l2 > 0.0:
            loss = loss + cfg.training.lambda_coeff_l2 * torch.mean(coeffs**2)
        return loss

    coeffs = model.predict_coefficients(inv)
    b_pred = torch.einsum("...n,...nij->...ij", coeffs, basis[..., : model.n_basis, :, :])
    loss = torch.mean((b_pred - b_ref) ** 2)
    if cfg.training.lambda_realizability > 0.0:
        loss = loss + cfg.training.lambda_realizability * realizability_penalty_loss(b_pred)
    if cfg.training.lambda_coeff_l2 > 0.0:
        loss = loss + cfg.training.lambda_coeff_l2 * torch.mean(coeffs**2)
    return loss


def _save_tbnn_checkpoint(
    path: Path,
    model: BaseTBNN,
    cfg: TBNNExperimentConfig,
    feature_stats: dict[str, Any],
    best_val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": tbnn_config_to_dict(cfg),
            "feature_stats": feature_stats,
            "best_val_loss": float(best_val_loss),
        },
        path,
    )


def evaluate_tbnn_cases(
    model: BaseTBNN,
    test_cases: list[TurbulenceCase],
    cfg: TBNNExperimentConfig,
    feature_stats: dict[str, Any],
    run_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    history: list[dict[str, Any]] | None = None,
    val_cases: list[TurbulenceCase] | None = None,
    val_ds: TensorDataset | None = None,
    test_datasets: dict[str, TensorDataset] | None = None,
) -> dict[str, Any]:
    """Evaluate TBNN vs Boussinesq (a priori + UQ calibration + a posteriori duct RANS)."""
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    uq_enabled = _is_uq_model(model)
    conformal_cal: dict[str, Any] | None = None
    cal_out: dict[str, torch.Tensor] | None = None
    cal_inv: torch.Tensor | None = None
    if uq_enabled and (val_ds is not None or val_cases):
        if val_ds is not None:
            val_ds_cal = val_ds
        else:
            assert val_cases is not None
            val_ds_cal, _ = prepare_tbnn_features(
                val_cases,
                scaling=cfg.features.scaling,
                invariant_set=cfg.features.invariant_set,
                invariant_norm=cfg.features.invariant_norm,
                max_norm=cfg.features.max_norm,
                openfoam_grad=False,
                standardize=cfg.features.standardize,
                standardize_stats=feature_stats,
                dtype=dtype,
            )
        cal_inv = val_ds_cal.tensors[0]
        cal_out = _predict_dataset(
            model,
            val_ds_cal,
            device=device,
            enforce_realizability=cfg.training.enforce_realizability_eval,
        )
        conformal_cal = fit_split_conformal_quantiles(
            b_mean_cal=cal_out["b_pred"],
            total_std_cal=cal_out["total_std"],
            b_ref_cal=cal_out["b_ref"],
        )
    case_reports: dict[str, Any] = {}
    all_pred_raw, all_pred_eval, all_ref, all_bous = [], [], [], []
    all_rans_sst: list[torch.Tensor] = []
    has_all_rans_sst = True
    all_b_imp, all_b_exp, all_nu_t, all_grad_u, all_k_f64 = [], [], [], [], []
    geom_buckets: dict[str, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    all_tot_std, all_epi_std, all_alea_std = [], [], []
    all_test_inv: list[torch.Tensor] = []

    for case in test_cases:
        if test_datasets is not None and case.name in test_datasets:
            ds = test_datasets[case.name]
        else:
            ds, _ = prepare_tbnn_features(
                [case],
                scaling=cfg.features.scaling,
                invariant_set=cfg.features.invariant_set,
                invariant_norm=cfg.features.invariant_norm,
                max_norm=cfg.features.max_norm,
                openfoam_grad=False,
                standardize=cfg.features.standardize,
                standardize_stats=feature_stats,
                dtype=dtype,
            )
        raw_out = _predict_dataset(model, ds, device=device, enforce_realizability=False)
        b_pred_raw = raw_out["b_pred"]
        b_ref = raw_out["b_ref"]
        k = raw_out["k"]

        if cfg.training.enforce_realizability_eval:
            if uq_enabled:
                eval_out = _predict_dataset(model, ds, device=device, enforce_realizability=True)
                b_pred_eval = eval_out["b_pred"]
            else:
                b_pred_eval = project_realizable(b_pred_raw)
                eval_out = raw_out
        else:
            b_pred_eval = b_pred_raw
            eval_out = raw_out

        # Exact physical k-epsilon Boussinesq baseline (independent of wu2018/ling2016 scaling)
        grad_u_f64 = torch.tensor(case.grad_u, dtype=torch.float64)
        k_f64 = torch.tensor(case.k, dtype=torch.float64)
        eps_f64 = torch.tensor(case.epsilon, dtype=torch.float64)
        b_bous = compute_boussinesq_anisotropy(
            grad_u_f64, k_f64, eps_f64, c_mu=cfg.model.c_mu
        ).to(dtype=b_ref.dtype)
        b_rans_sst: torch.Tensor | None = None
        if case.nut_rans is not None:
            nut_rans_f64 = torch.tensor(case.nut_rans, dtype=torch.float64)
            b_rans_sst = compute_rans_eddy_viscosity_anisotropy(
                grad_u_f64, k_f64, nut_rans_f64
            ).to(dtype=b_ref.dtype)
            all_rans_sst.append(b_rans_sst)
        else:
            has_all_rans_sst = False

        k_ref_t = (
            torch.tensor(case.k_ref, dtype=b_ref.dtype) if case.k_ref is not None else None
        )
        report = evaluate_anisotropy_predictions(
            b_pred=b_pred_eval,
            b_ref=b_ref,
            b_boussinesq=b_bous,
            b_rans_sst=b_rans_sst,
            k=k,
            k_ref=k_ref_t,
            coords=case.coords,
            grid_shape=case.grid_shape,
        )
        report["reynolds"] = case.reynolds
        report["geometry"] = case.geometry
        report["n_points"] = case.n_points
        report["raw_realizability_violation_rate"] = realizability_violation_rate(b_pred_raw)

        # Batched g^(1) extraction & conservative Wu (2018/2019) conditioning diagnostics
        inv_case_all = ds.tensors[0]
        g1_chunks: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, inv_case_all.shape[0], 8192):
                inv_b = inv_case_all[start : start + 8192].to(device=device, dtype=dtype)
                c_b = model.predict_coefficients(inv_b)
                g1_chunks.append(c_b[:, 0].cpu().double())
                del inv_b, c_b
        g1_case = torch.cat(g1_chunks, dim=0)
        b_imp_case, b_exp_case, nu_t_case = split_implicit_explicit_anisotropy(
            b_total=b_pred_eval.double(),
            g1=g1_case,
            grad_u=grad_u_f64,
            k=k_f64,
            epsilon=eps_f64,
            scaling=cfg.features.scaling,
            max_norm=cfg.features.max_norm,
        )
        report["wu2019_conditioning"] = evaluate_wu2019_conditioning(
            b_pred=b_pred_eval,
            b_imp_pred=b_imp_case,
            b_exp_pred=b_exp_case,
            nu_t_pred=nu_t_case,
            b_ref=b_ref,
            grad_u=grad_u_f64,
            k=k_f64,
        )
        all_b_imp.append(b_imp_case)
        all_b_exp.append(b_exp_case)
        all_nu_t.append(nu_t_case)
        all_grad_u.append(grad_u_f64)
        all_k_f64.append(k_f64)
        geom_buckets.setdefault(case.geometry, []).append((b_pred_eval, b_ref, b_bous))

        if uq_enabled:
            weighted_conf_case = (
                evaluate_weighted_conformal_5dof(
                    b_mean_cal=cal_out["b_pred"],
                    total_std_cal=cal_out["total_std"],
                    b_ref_cal=cal_out["b_ref"],
                    b_mean_test=b_pred_eval,
                    total_std_test=eval_out["total_std"],
                    b_ref_test=b_ref,
                    inv_cal=cal_inv,
                    inv_test=ds.tensors[0],
                )
                if cal_out is not None
                else None
            )
            uq_metrics = evaluate_uq_calibration(
                b_mean=b_pred_eval,
                total_std=eval_out["total_std"],
                epistemic_std=eval_out["epistemic_std"],
                aleatoric_std=eval_out["aleatoric_std"],
                b_ref=b_ref,
                conformal_calibration=conformal_cal,
                weighted_conformal=weighted_conf_case,
            )
            report["uq_calibration"] = uq_metrics
            all_tot_std.append(eval_out["total_std"])
            all_epi_std.append(eval_out["epistemic_std"])
            all_alea_std.append(eval_out["aleatoric_std"])
            all_test_inv.append(ds.tensors[0])

            plot_uq_diagnostics(
                b_ref=b_ref,
                b_mean=b_pred_eval,
                total_std=eval_out["total_std"],
                epistemic_std=eval_out["epistemic_std"],
                coords=case.coords,
                grid_shape=case.grid_shape,
                save_path=fig_dir / f"uq_diagnostics_{case.name}.png",
                title=f"TBNN-UQ Diagnostics & Calibration — {case.name} ({cfg.model.name})",
            )

        # Gridded cross-section plots and a posteriori secondary-flow RANS validation
        if case.grid_shape is not None and case.coords is not None:
            ny, nz = case.grid_shape
            if ny * nz == case.n_points:
                plot_duct_normal_anisotropy_section(
                    coords=case.coords,
                    grid_shape=case.grid_shape,
                    b_ref=b_ref,
                    b_pred=b_pred_eval,
                    b_boussinesq=b_bous,
                    save_path=fig_dir / f"duct_normal_anisotropy_{case.name}.png",
                    title=(
                        f"Square Duct Normal Anisotropy (b₂₂ − b₃₃) — "
                        f"{case.name} ({cfg.model.name})"
                    ),
                )

                if cfg.training.run_aposteriori_solver:
                    if case.coords.shape[1] >= 3:
                        yy = case.coords[:, 1].reshape(ny, nz)
                        zz = case.coords[:, 2].reshape(ny, nz)
                    else:
                        yy = case.coords[:, 0].reshape(ny, nz)
                        zz = case.coords[:, 1].reshape(ny, nz)
                    y_axis = yy[:, 0]
                    z_axis = zz[0, :]
                    is_separable = (
                        float(np.max(np.abs(yy - y_axis[:, None]))) < 1e-6
                        and float(np.max(np.abs(zz - z_axis[None, :]))) < 1e-6
                        and bool(np.all(np.diff(y_axis) > 0.0))
                        and bool(np.all(np.diff(z_axis) > 0.0))
                    )
                    dy_diffs = np.abs(np.diff(y_axis))
                    dz_diffs = np.abs(np.diff(z_axis))
                    is_uniform = is_separable and (
                        float(dy_diffs.max() / max(float(dy_diffs.min()), 1e-12)) < 1.05
                        and float(dz_diffs.max() / max(float(dz_diffs.min()), 1e-12)) < 1.05
                    )
                    dns_v_grid = (
                        case.u_ref[:, 1].reshape(ny, nz)
                        if (case.u_ref is not None and case.u_ref.shape[1] >= 3)
                        else None
                    )
                    dns_w_grid = (
                        case.u_ref[:, 2].reshape(ny, nz)
                        if (case.u_ref is not None and case.u_ref.shape[1] >= 3)
                        else None
                    )
                    k_ref_grid = case.k_ref.reshape(ny, nz) if case.k_ref is not None else None

                    if not is_separable:
                        print(
                            f"[cfd-torch-labs:tbnn] Skipping 2D duct solver for non-separable "
                            f"mesh {case.name}.",
                            flush=True,
                        )
                    elif not is_uniform:
                        # Stretched-grid exact spectral-preconditioned 2D RANS solver against real DNS u_ref
                        dy_w = np.gradient(y_axis)
                        dz_w = np.gradient(z_axis)
                        area_w = dy_w[:, None] * dz_w[None, :]
                        half_h = 0.5 * float(y_axis[-1] - y_axis[0])
                        if case.nu is not None and case.nu > 0:
                            nu_val = case.nu
                        elif case.u_ref is not None:
                            u_bulk = float(
                                np.sum(case.u_ref[:, 0].reshape(ny, nz) * area_w)
                                / max(float(np.sum(area_w)), 1e-12)
                            )
                            # Pinelli et al. (2010) / McConkey (2021) Re_b = U_b * h / nu
                            nu_val = abs(u_bulk) * half_h / max(case.reynolds, 100.0)
                        elif case.u_mean is not None:
                            u_bulk = float(
                                np.sum(case.u_mean[:, 0].reshape(ny, nz) * area_w)
                                / max(float(np.sum(area_w)), 1e-12)
                            )
                            nu_val = abs(u_bulk) * half_h / max(case.reynolds, 100.0)
                        else:
                            nu_val = 2.0 / max(case.reynolds, 100.0)

                        ap_metrics, ap_solutions = evaluate_aposteriori_duct_flow(
                            b_pred_grid=b_pred_eval.numpy().reshape(ny, nz, 3, 3),
                            b_ref_grid=b_ref.numpy().reshape(ny, nz, 3, 3),
                            b_boussinesq_grid=b_bous.numpy().reshape(ny, nz, 3, 3),
                            k_grid=case.k.reshape(ny, nz),
                            eps_grid=case.epsilon.reshape(ny, nz),
                            dy=float(np.mean(dy_diffs)),
                            dz=float(np.mean(dz_diffs)),
                            nu=nu_val,
                            c_mu=cfg.model.c_mu,
                            max_iter=cfg.training.aposteriori_max_iter,
                            device=device,
                            y_coords=y_axis,
                            z_coords=z_axis,
                            k_ref_grid=k_ref_grid,
                            dns_v_grid=dns_v_grid,
                            dns_w_grid=dns_w_grid,
                        )
                        report["aposteriori_secondary_flow"] = ap_metrics
                        plot_aposteriori_secondary_flow(
                            coords=case.coords,
                            grid_shape=case.grid_shape,
                            solutions=ap_solutions,
                            save_path=fig_dir / f"aposteriori_secondary_flow_{case.name}.png",
                            title=(
                                f"A Posteriori Stretched-Mesh Duct Flow — "
                                f"{case.name} ({cfg.model.name})"
                            ),
                            dns_v_mean=dns_v_grid,
                            dns_w_mean=dns_w_grid,
                        )
                    else:
                        dy = float(np.mean(dy_diffs))
                        dz = float(np.mean(dz_diffs))
                        nu_val = (
                            case.nu
                            if case.nu is not None and case.nu > 0
                            else (2.0 / max(case.reynolds, 100.0))
                        )
                        # Conservative Wu (2018) implicit nu_t_eff >= 0 and explicit b_perp split
                        with torch.inference_mode():
                            inv_all = ds.tensors[0].to(device=device, dtype=dtype)
                            bas_all = ds.tensors[1].to(device=device, dtype=dtype)
                            _, _, coeffs_all = model.predict_decomposed(inv_all, bas_all)
                            g1_cpu = coeffs_all[:, 0].cpu().double()
                            del inv_all, bas_all, coeffs_all
                        _, b_exp_t, nu_t_t = split_implicit_explicit_anisotropy(
                            b_total=b_pred_eval.double(),
                            g1=g1_cpu,
                            grad_u=grad_u_f64,
                            k=k_f64,
                            epsilon=eps_f64,
                            scaling=cfg.features.scaling,
                            max_norm=cfg.features.max_norm,
                        )
                        b_perp_pred = b_exp_t.numpy().reshape(ny, nz, 3, 3)
                        nu_t_pred = nu_t_t.numpy().reshape(ny, nz)

                        closure_ctx = CoupledDuctClosureContext(
                            base_grad_u=grad_u_f64.reshape(ny, nz, 3, 3).clone(),
                            k_f64=k_f64,
                            eps_f64=eps_f64,
                            grad_p_f64=(
                                torch.tensor(case.grad_p, dtype=torch.float64)
                                if case.grad_p is not None
                                else None
                            ),
                            grad_k_f64=(
                                torch.tensor(case.grad_k, dtype=torch.float64)
                                if case.grad_k is not None
                                else None
                            ),
                            base_u_mean=(
                                torch.tensor(case.u_mean, dtype=torch.float64)
                                .reshape(ny, nz, 3)
                                .clone()
                                if case.u_mean is not None
                                else None
                            ),
                            dy=dy,
                            dz=dz,
                            ny=ny,
                            nz=nz,
                            device=device,
                            dtype=dtype,
                        )
                        coupled_closure = _make_coupled_duct_closure(
                            model=model,
                            cfg=cfg,
                            feature_stats=feature_stats,
                            ctx=closure_ctx,
                        )

                        nu_t_ref_star, _, b_perp_ref_star = compute_optimal_eddy_viscosity(
                            b_ref.double(), grad_u_f64, k_f64
                        )
                        ap_metrics, ap_solutions = evaluate_aposteriori_duct_flow(
                            b_pred_grid=b_pred_eval.numpy().reshape(ny, nz, 3, 3),
                            b_ref_grid=b_ref.numpy().reshape(ny, nz, 3, 3),
                            b_boussinesq_grid=b_bous.numpy().reshape(ny, nz, 3, 3),
                            k_grid=case.k.reshape(ny, nz),
                            eps_grid=case.epsilon.reshape(ny, nz),
                            dy=dy,
                            dz=dz,
                            nu=nu_val,
                            c_mu=cfg.model.c_mu,
                            max_iter=cfg.training.aposteriori_max_iter,
                            device=device,
                            b_nonlinear_pred_grid=b_perp_pred,
                            nu_t_pred_grid=nu_t_pred,
                            b_nonlinear_ref_grid=b_perp_ref_star.numpy().reshape(ny, nz, 3, 3),
                            nu_t_ref_grid=nu_t_ref_star.numpy().reshape(ny, nz),
                            closure_fn=coupled_closure,
                            k_ref_grid=k_ref_grid,
                            dns_v_grid=dns_v_grid,
                            dns_w_grid=dns_w_grid,
                        )
                        report["aposteriori_secondary_flow"] = ap_metrics
                        plot_aposteriori_secondary_flow(
                            coords=case.coords,
                            grid_shape=case.grid_shape,
                            solutions=ap_solutions,
                            save_path=fig_dir / f"aposteriori_secondary_flow_{case.name}.png",
                            title=(
                                f"A Posteriori Square-Duct Secondary Flow — "
                                f"{case.name} ({cfg.model.name})"
                            ),
                            dns_v_mean=dns_v_grid,
                            dns_w_mean=dns_w_grid,
                        )

        case_reports[case.name] = report
        all_pred_raw.append(b_pred_raw)
        all_pred_eval.append(b_pred_eval)
        all_ref.append(b_ref)
        all_bous.append(b_bous)

    cat_pred = torch.cat(all_pred_eval, dim=0)
    cat_ref = torch.cat(all_ref, dim=0)
    cat_bous = torch.cat(all_bous, dim=0)
    cat_pred_raw = torch.cat(all_pred_raw, dim=0)
    cat_rans_sst = (
        torch.cat(all_rans_sst, dim=0) if (has_all_rans_sst and all_rans_sst) else None
    )

    overall = evaluate_anisotropy_predictions(
        b_pred=cat_pred,
        b_ref=cat_ref,
        b_boussinesq=cat_bous,
        b_rans_sst=cat_rans_sst,
    )
    overall["raw_realizability_violation_rate"] = realizability_violation_rate(cat_pred_raw)
    overall["wu2019_conditioning"] = evaluate_wu2019_conditioning(
        b_pred=cat_pred,
        b_imp_pred=torch.cat(all_b_imp, dim=0),
        b_exp_pred=torch.cat(all_b_exp, dim=0),
        nu_t_pred=torch.cat(all_nu_t, dim=0),
        b_ref=cat_ref,
        grad_u=torch.cat(all_grad_u, dim=0),
        k=torch.cat(all_k_f64, dim=0),
    )

    per_geometry: dict[str, dict[str, Any]] = {}
    for geom_name, items in sorted(geom_buckets.items()):
        g_pred = torch.cat([x[0] for x in items], dim=0)
        g_ref = torch.cat([x[1] for x in items], dim=0)
        g_bous = torch.cat([x[2] for x in items], dim=0)
        per_geometry[geom_name] = evaluate_anisotropy_predictions(
            b_pred=g_pred, b_ref=g_ref, b_boussinesq=g_bous
        )

    save_arrays: dict[str, np.ndarray] = {
        "b_ref": cat_ref.numpy(),
        "b_pred": cat_pred.numpy(),
        "b_pred_raw": cat_pred_raw.numpy(),
        "b_boussinesq": cat_bous.numpy(),
    }

    if uq_enabled:
        cat_tot = torch.cat(all_tot_std, dim=0)
        cat_epi = torch.cat(all_epi_std, dim=0)
        cat_alea = torch.cat(all_alea_std, dim=0)
        weighted_conf_overall = (
            evaluate_weighted_conformal_5dof(
                b_mean_cal=cal_out["b_pred"],
                total_std_cal=cal_out["total_std"],
                b_ref_cal=cal_out["b_ref"],
                b_mean_test=cat_pred,
                total_std_test=cat_tot,
                b_ref_test=cat_ref,
                inv_cal=cal_inv,
                inv_test=torch.cat(all_test_inv, dim=0),
            )
            if (cal_out is not None and all_test_inv)
            else None
        )
        overall["uq_calibration"] = evaluate_uq_calibration(
            b_mean=cat_pred,
            total_std=cat_tot,
            epistemic_std=cat_epi,
            aleatoric_std=cat_alea,
            b_ref=cat_ref,
            conformal_calibration=conformal_cal,
            weighted_conformal=weighted_conf_overall,
        )
        plot_uq_reliability_diagram(
            reliability_curve=overall["uq_calibration"]["reliability_curve"],
            calibration_ece=overall["uq_calibration"]["calibration_ece"],
            save_path=fig_dir / "uq_reliability_diagram.png",
            title=f"5-DoF Reliability Diagram ({cfg.model.name}, {cfg.features.invariant_set})",
        )
        save_arrays["total_std"] = cat_tot.numpy()
        save_arrays["epistemic_std"] = cat_epi.numpy()
        save_arrays["aleatoric_std"] = cat_alea.numpy()

    plot_barycentric_map(
        b_ref=cat_ref,
        b_pred=cat_pred,
        b_boussinesq=cat_bous,
        save_path=fig_dir / "barycentric_map.png",
        title=f"Barycentric Anisotropy Map ({cfg.model.name}, {cfg.features.invariant_set})",
    )
    plot_anisotropy_parity(
        b_ref=cat_ref,
        b_pred=cat_pred,
        b_boussinesq=cat_bous,
        save_path=fig_dir / "anisotropy_parity.png",
        title=f"Reynolds Stress Anisotropy Parity ({cfg.model.name}, {cfg.features.invariant_set})",
    )

    if history is None:
        hist_path = run_dir / "history.json"
        if hist_path.exists():
            history = json.loads(hist_path.read_text(encoding="utf-8"))
    if history:
        plot_tbnn_history(history, fig_dir / "training_history.png")

    np.savez_compressed(run_dir / "predictions.npz", **save_arrays)

    metrics: dict[str, Any] = {
        "experiment_name": cfg.experiment_name,
        "model": cfg.model.name,
        "invariant_set": cfg.features.invariant_set,
        "scaling": cfg.features.scaling,
        "invariant_norm": cfg.features.invariant_norm,
        "split_protocol": cfg.dataset.split_protocol,
        "coupling_regime": cfg.training.coupling_regime,
        "solver_in_the_loop": bool(cfg.training.solver_in_the_loop),
        "overall_test": overall,
        "per_geometry": per_geometry,
        "cases": case_reports,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def train_tbnn(
    cfg: TBNNExperimentConfig,
    device_str: str = "auto",
    run_dir: str | Path | None = None,
    skip_eval: bool = False,
    split_cache: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any] | None]:
    """Train a TBNN turbulence closure with leave-Re-out validation and provenance capture."""
    device = resolve_device(device_str)
    dtype = resolve_dtype(cfg.training.dtype)
    set_seed(cfg.seed, deterministic=cfg.deterministic)

    if run_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(cfg.output_root) / f"{cfg.experiment_name}_{timestamp}"
    else:
        out_dir = Path(run_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    save_tbnn_config(cfg, out_dir / "config.yaml")
    metadata = collect_environment_metadata(cfg.seed, device)
    metadata["method"] = "tbnn"
    metadata["model_name"] = cfg.model.name
    metadata["invariant_set"] = cfg.features.invariant_set
    metadata["coupling_regime"] = cfg.training.coupling_regime
    metadata["solver_in_the_loop"] = bool(cfg.training.solver_in_the_loop)

    train_cases, val_cases, test_cases, train_ds, val_ds, test_datasets, feature_stats = (
        _load_or_cache_split_features(cfg, dtype=dtype, split_cache=split_cache)
    )
    (out_dir / "feature_stats.json").write_text(
        json.dumps(feature_stats, indent=2), encoding="utf-8"
    )

    model = build_tbnn_model(cfg).to(device=device, dtype=dtype)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable_params)
    metadata["trainable_parameters"] = n_params

    print(f"[cfd-torch-labs:tbnn] Experiment: {cfg.experiment_name}", flush=True)
    print(
        f"[cfd-torch-labs:tbnn] Model: {cfg.model.name} ({n_params:,} params) | "
        f"Invariants: {cfg.features.invariant_set} ({cfg.model.n_invariants}) | "
        f"Device: {device} | Scaling: {cfg.features.scaling}",
        flush=True,
    )
    print(
        f"[cfd-torch-labs:tbnn] Splits ({cfg.dataset.split_protocol}) — "
        f"Train: {[c.name for c in train_cases]} ({len(train_ds)} pts) | "
        f"Val: {[c.name for c in val_cases]} ({len(val_ds)} pts) | "
        f"Test: {[c.name for c in test_cases]}",
        flush=True,
    )

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    # Keep best_state snapshot on CPU so extra model copies never occupy GPU VRAM
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Pre-declare GPU-resident references so finally: can always release VRAM cleanly
    train_inv_d: torch.Tensor | None = None
    train_basis_d: torch.Tensor | None = None
    train_b_ref_d: torch.Tensor | None = None
    val_inv_d: torch.Tensor | None = None
    val_basis_d: torch.Tensor | None = None
    val_b_ref_d: torch.Tensor | None = None
    sample_weights_d: torch.Tensor | None = None
    shuffle_gen: torch.Generator | None = None
    optimizer: torch.optim.Optimizer | None = None
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
    cuda_graph: torch.cuda.CUDAGraph | None = None
    static_idx: torch.Tensor | None = None
    static_idxs: list[torch.Tensor] | None = None
    static_loss_t: torch.Tensor | None = None
    lr_tensor: torch.Tensor | None = None
    metrics: dict[str, Any] | None = None

    # Keep lightweight OS RSS + CUDA VRAM telemetry always on; disable CPython tracemalloc
    # hook on CUDA runs where per-allocation stack capture adds ~20% CPU loop overhead.
    track_py_alloc = device.type != "cuda"
    telemetry = HardwareTelemetry(
        device=device,
        dtype=dtype,
        label="tbnn",
        track_tracemalloc=track_py_alloc,
        reset_cuda_peak=True,
    )

    try:
        telemetry.start()
        t_start = time.perf_counter()

        if trainable_params and cfg.training.epochs > 0:
            train_inv, train_basis, train_b_ref, _ = train_ds.tensors
            val_inv, val_basis, val_b_ref, _ = val_ds.tensors
            n_train = train_inv.shape[0]
            batch_size = int(cfg.training.batch_size)
            use_geom_weights = (
                cfg.training.balance_geometries and len({c.geometry for c in train_cases}) > 1
            )
            sample_weights: torch.Tensor | None = (
                compute_geometry_sample_weights(train_cases) if use_geom_weights else None
            )

            # Preload full train + val tensors onto GPU once when they safely fit in VRAM,
            # eliminating per-batch CPU gather + H2D transfer overhead while preserving CPU fallback.
            preload_tensors = _should_preload_to_device(
                (train_inv, train_basis, train_b_ref, val_inv, val_basis, val_b_ref),
                device=device,
                override=cfg.training.preload_to_device,
            )
            if preload_tensors:
                train_inv_d = train_inv.to(device=device, dtype=dtype).contiguous()
                train_basis_d = train_basis.to(device=device, dtype=dtype).contiguous()
                train_b_ref_d = train_b_ref.to(device=device, dtype=dtype).contiguous()
                val_inv_d = val_inv.to(device=device, dtype=dtype).contiguous()
                val_basis_d = val_basis.to(device=device, dtype=dtype).contiguous()
                val_b_ref_d = val_b_ref.to(device=device, dtype=dtype).contiguous()
                sample_weights_d = (
                    sample_weights.to(device=device, dtype=torch.float32)
                    if sample_weights is not None
                    else None
                )
                shuffle_dev = device
            else:
                train_inv_d, train_basis_d, train_b_ref_d = train_inv, train_basis, train_b_ref
                val_inv_d, val_basis_d, val_b_ref_d = val_inv, val_basis, val_b_ref
                sample_weights_d = sample_weights
                shuffle_dev = torch.device("cpu")

            # Dedicated deterministic RNG on the active shuffle device for seed reproducibility
            if shuffle_dev.type in ("cpu", "cuda"):
                shuffle_gen = torch.Generator(device=shuffle_dev)
                shuffle_gen.manual_seed(int(cfg.seed))

            # Use PyTorch's CUDA fused AdamW kernel (1 launch vs O(num_params)) when supported
            use_fused = device.type == "cuda" and all(
                p.is_cuda and p.is_floating_point() for p in trainable_params
            )
            use_ensemble_bootstrap = (
                isinstance(model, DeepEnsembleTBNN) and cfg.training.ensemble_bootstrap
            )
            accum_dtype = torch.float32 if device.type == "mps" else torch.float64

            # Optional Gen-5 Solver-in-the-Loop precomputation of reference (V_ref, W_ref)
            sitl_cases: list[dict[str, Any]] = []
            if (
                cfg.training.solver_in_the_loop
                and cfg.training.lambda_velocity_aposteriori > 0.0
            ):
                offset = 0
                for c_item in train_cases:
                    n_pts_c = c_item.n_points
                    if c_item.grid_shape is not None and c_item.coords is not None:
                        ny_c, nz_c = c_item.grid_shape
                        if ny_c * nz_c == n_pts_c:
                            yy_c = (
                                c_item.coords[:, 1].reshape(ny_c, nz_c)
                                if c_item.coords.shape[1] >= 3
                                else c_item.coords[:, 0].reshape(ny_c, nz_c)
                            )
                            zz_c = (
                                c_item.coords[:, 2].reshape(ny_c, nz_c)
                                if c_item.coords.shape[1] >= 3
                                else c_item.coords[:, 1].reshape(ny_c, nz_c)
                            )
                            dy_c = float(abs(yy_c[1, 0] - yy_c[0, 0]))
                            dz_c = float(abs(zz_c[0, 1] - zz_c[0, 0]))
                            nu_c = (
                                float(c_item.nu)
                                if c_item.nu is not None
                                else 2.0 / max(c_item.reynolds, 100.0)
                            )
                            k_grid_c = torch.tensor(
                                c_item.k.reshape(ny_c, nz_c), device=device, dtype=dtype
                            )
                            b_ref_grid_c = c_item.b_ref.reshape(ny_c, nz_c, 3, 3)
                            sol_ref_c = solve_duct_secondary_flow(
                                b_grid=b_ref_grid_c,
                                k_grid=c_item.k.reshape(ny_c, nz_c),
                                dy=dy_c,
                                dz=dz_c,
                                nu=nu_c,
                                nu_t_grid=None,
                                max_iter=cfg.training.implicit_solver_max_iter,
                                tol=cfg.training.implicit_solver_tol,
                                device=device,
                            )
                            sitl_cases.append(
                                {
                                    "slice": slice(offset, offset + n_pts_c),
                                    "ny": ny_c,
                                    "nz": nz_c,
                                    "dy": dy_c,
                                    "dz": dz_c,
                                    "nu": nu_c,
                                    "k_grid": k_grid_c,
                                    "v_ref": torch.tensor(
                                        sol_ref_c.v_mean, device=device, dtype=dtype
                                    ),
                                    "w_ref": torch.tensor(
                                        sol_ref_c.w_mean, device=device, dtype=dtype
                                    ),
                                }
                            )
                    offset += n_pts_c

            can_cuda_graph = (
                device.type == "cuda"
                and preload_tensors
                and use_fused
                and not sitl_cases
                and float(cfg.model.dropout) == 0.0
                and n_train >= batch_size
            )
            use_cuda_graph = False
            if can_cuda_graph:
                try:
                    init_params_snapshot = [p.detach().clone() for p in trainable_params]
                    lr_tensor = torch.tensor(
                        float(cfg.training.lr), device=device, dtype=torch.float32
                    )
                    optimizer = torch.optim.AdamW(
                        trainable_params,
                        lr=lr_tensor,
                        weight_decay=cfg.training.weight_decay,
                        fused=True,
                        capturable=True,
                    )
                    static_loss_t = torch.zeros((), device=device, dtype=accum_dtype)
                    if use_ensemble_bootstrap:
                        assert isinstance(model, DeepEnsembleTBNN)
                        static_idxs = [
                            torch.zeros(batch_size, device=device, dtype=torch.long)
                            for _ in range(model.ensemble_size)
                        ]
                    else:
                        static_idx = torch.zeros(batch_size, device=device, dtype=torch.long)

                    # Warm up cuBLAS / autograd buffers on a side stream before graph capture
                    warmup_stream = torch.cuda.Stream(device=device)
                    warmup_stream.wait_stream(torch.cuda.current_stream(device=device))
                    model.train()
                    _set_stream_warn = getattr(
                        torch.autograd.graph,
                        "set_warn_on_accumulate_grad_stream_mismatch",
                        None,
                    )
                    if callable(_set_stream_warn):
                        _set_stream_warn(False)
                    try:
                        with torch.cuda.stream(warmup_stream):
                            for _ in range(3):
                                optimizer.zero_grad(set_to_none=False)
                                if use_ensemble_bootstrap:
                                    assert static_idxs is not None
                                    l_w = _compute_batch_loss(
                                        model,
                                        [train_inv_d[si] for si in static_idxs],
                                        [train_basis_d[si] for si in static_idxs],
                                        [train_b_ref_d[si] for si in static_idxs],
                                        cfg,
                                    )
                                else:
                                    assert static_idx is not None
                                    l_w = _compute_batch_loss(
                                        model,
                                        train_inv_d[static_idx],
                                        train_basis_d[static_idx],
                                        train_b_ref_d[static_idx],
                                        cfg,
                                    )
                                l_w.backward()
                                if cfg.training.grad_clip is not None:
                                    torch.nn.utils.clip_grad_norm_(
                                        trainable_params, cfg.training.grad_clip
                                    )
                                optimizer.step()
                                del l_w
                        torch.cuda.current_stream(device=device).wait_stream(warmup_stream)

                        cuda_graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(cuda_graph, stream=warmup_stream):
                            optimizer.zero_grad(set_to_none=False)
                            if use_ensemble_bootstrap:
                                assert static_idxs is not None
                                l_g = _compute_batch_loss(
                                    model,
                                    [train_inv_d[si] for si in static_idxs],
                                    [train_basis_d[si] for si in static_idxs],
                                    [train_b_ref_d[si] for si in static_idxs],
                                    cfg,
                                )
                            else:
                                assert static_idx is not None
                                l_g = _compute_batch_loss(
                                    model,
                                    train_inv_d[static_idx],
                                    train_basis_d[static_idx],
                                    train_b_ref_d[static_idx],
                                    cfg,
                                )
                            l_g.backward()
                            if cfg.training.grad_clip is not None:
                                torch.nn.utils.clip_grad_norm_(
                                    trainable_params, cfg.training.grad_clip
                                )
                            optimizer.step()
                            static_loss_t.add_(l_g.detach().to(accum_dtype))
                    finally:
                        if callable(_set_stream_warn):
                            _set_stream_warn(True)

                    # Restore exact initial weights & zero optimizer state in-place so epoch 1
                    # starts bit-for-bit identical to eager execution
                    with torch.no_grad():
                        for p_cur, p_init in zip(trainable_params, init_params_snapshot, strict=True):
                            p_cur.copy_(p_init)
                            if p_cur.grad is not None:
                                p_cur.grad.zero_()
                        for st_dict in optimizer.state.values():
                            for st_val in st_dict.values():
                                if isinstance(st_val, torch.Tensor):
                                    st_val.zero_()
                    del init_params_snapshot
                    static_loss_t.zero_()
                    use_cuda_graph = True
                except RuntimeError:
                    cuda_graph = None
                    static_idx = None
                    static_idxs = None
                    static_loss_t = None
                    lr_tensor = None
                    use_cuda_graph = False

            if not use_cuda_graph:
                optimizer = torch.optim.AdamW(
                    trainable_params,
                    lr=cfg.training.lr,
                    weight_decay=cfg.training.weight_decay,
                    fused=use_fused,
                )
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=max(cfg.training.epochs, 1),
                    eta_min=cfg.training.min_lr,
                )
            metadata["preload_to_device"] = preload_tensors
            metadata["fused_adamw"] = use_fused
            metadata["cuda_graph"] = use_cuda_graph

            t_max_epochs = max(cfg.training.epochs, 1)
            n_full_batches_end = (n_train // batch_size) * batch_size

            for epoch in range(1, cfg.training.epochs + 1):
                model.train()
                if use_cuda_graph:
                    assert static_loss_t is not None and cuda_graph is not None
                    static_loss_t.zero_()
                    running_loss_t = static_loss_t
                else:
                    running_loss_t = torch.zeros((), device=device, dtype=accum_dtype)
                n_batches = 0
                if use_ensemble_bootstrap:
                    assert isinstance(model, DeepEnsembleTBNN)
                    if sample_weights_d is not None:
                        member_perms = [
                            torch.multinomial(
                                sample_weights_d,
                                num_samples=n_train,
                                replacement=True,
                                generator=shuffle_gen,
                            )
                            for _ in range(model.ensemble_size)
                        ]
                    else:
                        # Independent bootstrap + minibatch order per ensemble member (Lakshminarayanan 2017)
                        member_perms = [
                            torch.randint(
                                0,
                                n_train,
                                (n_train,),
                                device=shuffle_dev,
                                generator=shuffle_gen,
                            )
                            for _ in range(model.ensemble_size)
                        ]
                    if use_cuda_graph:
                        assert static_idxs is not None and cuda_graph is not None
                        for start in range(0, n_full_batches_end, batch_size):
                            end = start + batch_size
                            for si, p_m in zip(static_idxs, member_perms, strict=True):
                                si.copy_(p_m[start:end])
                            cuda_graph.replay()
                            n_batches += 1
                        if n_full_batches_end < n_train:
                            inv_list = [train_inv_d[p[n_full_batches_end:n_train]] for p in member_perms]
                            basis_list = [train_basis_d[p[n_full_batches_end:n_train]] for p in member_perms]
                            b_ref_list = [train_b_ref_d[p[n_full_batches_end:n_train]] for p in member_perms]
                            optimizer.zero_grad(set_to_none=False)
                            loss = _compute_batch_loss(model, inv_list, basis_list, b_ref_list, cfg)
                            loss.backward()
                            if cfg.training.grad_clip is not None:
                                torch.nn.utils.clip_grad_norm_(
                                    trainable_params, cfg.training.grad_clip
                                )
                            optimizer.step()
                            running_loss_t.add_(loss.detach().to(accum_dtype))
                            del loss, inv_list, basis_list, b_ref_list
                            n_batches += 1
                    else:
                        for start in range(0, n_train, batch_size):
                            end = min(start + batch_size, n_train)
                            if preload_tensors:
                                inv_list = [train_inv_d[p[start:end]] for p in member_perms]
                                basis_list = [train_basis_d[p[start:end]] for p in member_perms]
                                b_ref_list = [train_b_ref_d[p[start:end]] for p in member_perms]
                            else:
                                inv_list = [
                                    train_inv_d[p[start:end]].to(device, non_blocking=True)
                                    for p in member_perms
                                ]
                                basis_list = [
                                    train_basis_d[p[start:end]].to(device, non_blocking=True)
                                    for p in member_perms
                                ]
                                b_ref_list = [
                                    train_b_ref_d[p[start:end]].to(device, non_blocking=True)
                                    for p in member_perms
                                ]

                            optimizer.zero_grad(set_to_none=True)
                            loss = _compute_batch_loss(model, inv_list, basis_list, b_ref_list, cfg)
                            loss.backward()
                            if cfg.training.grad_clip is not None:
                                torch.nn.utils.clip_grad_norm_(
                                    trainable_params, cfg.training.grad_clip
                                )
                            optimizer.step()

                            running_loss_t.add_(loss.detach().to(accum_dtype))
                            del loss, inv_list, basis_list, b_ref_list
                            n_batches += 1
                    del member_perms
                else:
                    if sample_weights_d is not None:
                        perm = torch.multinomial(
                            sample_weights_d,
                            num_samples=n_train,
                            replacement=True,
                            generator=shuffle_gen,
                        )
                    else:
                        perm = torch.randperm(n_train, device=shuffle_dev, generator=shuffle_gen)

                    if use_cuda_graph:
                        assert static_idx is not None and cuda_graph is not None
                        for start in range(0, n_full_batches_end, batch_size):
                            static_idx.copy_(perm[start : start + batch_size])
                            cuda_graph.replay()
                            n_batches += 1
                        if n_full_batches_end < n_train:
                            idx = perm[n_full_batches_end:n_train]
                            inv_d = train_inv_d[idx]
                            basis_d = train_basis_d[idx]
                            b_ref_d = train_b_ref_d[idx]
                            optimizer.zero_grad(set_to_none=False)
                            loss = _compute_batch_loss(model, inv_d, basis_d, b_ref_d, cfg)
                            loss.backward()
                            if cfg.training.grad_clip is not None:
                                torch.nn.utils.clip_grad_norm_(
                                    trainable_params, cfg.training.grad_clip
                                )
                            optimizer.step()
                            running_loss_t.add_(loss.detach().to(accum_dtype))
                            del loss, inv_d, basis_d, b_ref_d
                            n_batches += 1
                    else:
                        # Gather per mini-batch directly in VRAM (avoids duplicating the full training
                        # dataset on GPU while keeping H2D traffic at zero when preload_tensors=True)
                        for start in range(0, n_train, batch_size):
                            idx = perm[start : start + batch_size]
                            if preload_tensors:
                                inv_d = train_inv_d[idx]
                                basis_d = train_basis_d[idx]
                                b_ref_d = train_b_ref_d[idx]
                            else:
                                inv_d = train_inv_d[idx].to(device, non_blocking=True)
                                basis_d = train_basis_d[idx].to(device, non_blocking=True)
                                b_ref_d = train_b_ref_d[idx].to(device, non_blocking=True)

                            optimizer.zero_grad(set_to_none=True)
                            loss = _compute_batch_loss(model, inv_d, basis_d, b_ref_d, cfg)
                            loss.backward()
                            if cfg.training.grad_clip is not None:
                                torch.nn.utils.clip_grad_norm_(
                                    trainable_params, cfg.training.grad_clip
                                )
                            optimizer.step()

                            running_loss_t.add_(loss.detach().to(accum_dtype))
                            del loss, inv_d, basis_d, b_ref_d
                            n_batches += 1
                    del perm

                vel_ap_loss_val: float | None = None
                if sitl_cases:
                    vel_losses: list[float] = []
                    for sc in sitl_cases:
                        sl = sc["slice"]
                        inv_sc = (
                            train_inv_d[sl]
                            if preload_tensors
                            else train_inv_d[sl].to(device, non_blocking=True)
                        )
                        bas_sc = (
                            train_basis_d[sl]
                            if preload_tensors
                            else train_basis_d[sl].to(device, non_blocking=True)
                        )
                        optimizer.zero_grad(set_to_none=True)
                        b_pred_sc = model(inv_sc, bas_sc).reshape(sc["ny"], sc["nz"], 3, 3)
                        out_sc = solve_differentiable_duct_rans(
                            b_grid=b_pred_sc,
                            k_grid=sc["k_grid"],
                            dy=sc["dy"],
                            dz=sc["dz"],
                            nu=sc["nu"],
                            nu_t_grid=None,
                            max_iter=cfg.training.implicit_solver_max_iter,
                            tol=cfg.training.implicit_solver_tol,
                            adjoint_max_iter=cfg.training.implicit_adjoint_max_iter,
                            adjoint_tol=cfg.training.implicit_adjoint_tol,
                            adjoint_damping=cfg.training.implicit_adjoint_damping,
                        )
                        vel_mse = torch.mean(
                            (out_sc["v_mean"] - sc["v_ref"]) ** 2
                        ) + torch.mean((out_sc["w_mean"] - sc["w_ref"]) ** 2)
                        sitl_loss = float(cfg.training.lambda_velocity_aposteriori) * vel_mse
                        sitl_loss.backward()
                        if cfg.training.grad_clip is not None:
                            torch.nn.utils.clip_grad_norm_(trainable_params, cfg.training.grad_clip)
                        optimizer.step()
                        vel_losses.append(float(vel_mse.detach().item()))
                        del inv_sc, bas_sc, b_pred_sc, out_sc, vel_mse, sitl_loss
                    vel_ap_loss_val = float(np.mean(vel_losses))

                if use_cuda_graph:
                    assert lr_tensor is not None
                    lr_now = float(
                        cfg.training.min_lr
                        + 0.5
                        * (cfg.training.lr - cfg.training.min_lr)
                        * (1.0 + math.cos(math.pi * epoch / t_max_epochs))
                    )
                    lr_tensor.fill_(lr_now)
                else:
                    assert scheduler is not None
                    scheduler.step()
                    lr_now = float(optimizer.param_groups[0]["lr"])
                # Synchronize with CPU only once per epoch (training loss + validation metrics)
                train_loss = float(running_loss_t.item()) / max(n_batches, 1)
                if not use_cuda_graph:
                    del running_loss_t
                val_mse, val_real_viol = _evaluate_val_epoch(
                    model, val_inv_d, val_basis_d, val_b_ref_d, device=device
                )

                if val_mse < best_val_loss:
                    best_val_loss = val_mse
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }

                hist_entry: dict[str, Any] = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_mse,
                    "val_realizability_violation": val_real_viol,
                    "lr": lr_now,
                }
                if vel_ap_loss_val is not None:
                    hist_entry["vel_aposteriori_mse"] = vel_ap_loss_val
                history.append(hist_entry)
                telemetry.record_epoch(epoch, sync_cuda=False)

                if epoch == 1 or epoch % cfg.training.log_every == 0 or epoch == cfg.training.epochs:
                    print(
                        f"[TBNN {epoch:04d}/{cfg.training.epochs}] "
                        f"Train: {train_loss:.3e} | Val MSE: {val_mse:.3e} | "
                        f"Val Unrealizable: {val_real_viol:.2%} | lr: {lr_now:.2e}",
                        flush=True,
                    )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t_start
        metadata["training_time_seconds"] = round(elapsed, 3)
        metadata["best_val_mse"] = float(best_val_loss)
        train_epochs = int(cfg.training.epochs) if trainable_params else 0
        train_ms_per_epoch = (elapsed * 1000.0) / train_epochs if train_epochs > 0 else None
        train_stage_report: dict[str, Any] = {
            "wall_time_s": round(elapsed, 4),
            "epochs": train_epochs,
            "ms_per_epoch": round(train_ms_per_epoch, 4) if train_ms_per_epoch is not None else None,
        }
        if device.type == "cuda":
            train_stage_report["peak_vram_mb"] = round(
                float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 4
            )
            train_stage_report["reserved_vram_mb"] = round(
                float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0), 4
            )
        telemetry.record_stage("training", train_stage_report)

        # Release training/validation VRAM buffers, CUDA graph pool, and optimizer state before eval
        cuda_graph = None
        static_idx = None
        static_idxs = None
        static_loss_t = None
        lr_tensor = None
        train_inv_d = train_basis_d = train_b_ref_d = None
        val_inv_d = val_basis_d = val_b_ref_d = None
        sample_weights_d = None
        shuffle_gen = None
        optimizer = None
        scheduler = None
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

        _save_tbnn_checkpoint(ckpt_dir / "last.pt", model, cfg, feature_stats, best_val_loss)
        model.load_state_dict({k: v.to(device=device) for k, v in best_state.items()})
        _save_tbnn_checkpoint(ckpt_dir / "best.pt", model, cfg, feature_stats, best_val_loss)

        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if history:
            with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
                writer.writeheader()
                writer.writerows(history)
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        if not skip_eval:
            with HardwareTelemetry(
                device=device,
                dtype=dtype,
                label="tbnn_eval",
                track_tracemalloc=track_py_alloc,
                reset_cuda_peak=False,
            ) as eval_tel:
                metrics = evaluate_tbnn_cases(
                    model=model,
                    test_cases=test_cases,
                    cfg=cfg,
                    feature_stats=feature_stats,
                    run_dir=out_dir,
                    device=device,
                    dtype=dtype,
                    history=history,
                    val_cases=val_cases,
                    val_ds=val_ds,
                    test_datasets=test_datasets,
                )
            telemetry.record_stage("evaluation", eval_tel.report)
            ov = metrics["overall_test"]
            bous = ov["boussinesq_baseline"]
            msg = (
                f"[TBNN Test] Frob RMSE: {ov['rmse_frobenius']:.5f} "
                f"(Boussinesq: {bous['rmse_frobenius']:.5f}, "
                f"reduction: {bous['tbnn_frob_rmse_reduction_pct']:.1f}%"
            )
            if "rans_sst_baseline" in ov:
                sst = ov["rans_sst_baseline"]
                msg += (
                    f" | RANS SST nut: {sst['rmse_frobenius']:.5f}, "
                    f"reduction: {sst['tbnn_frob_rmse_reduction_pct']:.1f}%"
                )
            msg += f") | b22-b33 R²: {ov['normal_diff_b22_minus_b33']['r2']:.4f}"
            if "uq_calibration" in ov:
                uq = ov["uq_calibration"]
                conf_str = ""
                if "conformal_uq" in uq:
                    cuq = uq["conformal_uq"]
                    w_str = ""
                    if "conformal_coverage_weighted" in cuq:
                        w_str = (
                            f", W-95%: {cuq['conformal_coverage_weighted']:.1%}, "
                            f"MPIW: {cuq['conformal_mpiw']:.4f}"
                        )
                    conf_str = (
                        f" | Conformal 68/95%: {cuq['coverage_68pct']:.1%}/{cuq['coverage_95pct']:.1%} "
                        f"(ECE: {cuq['calibration_ece']:.3f}, q95/z95: {cuq['q95_scale_vs_gaussian']:.2f}x{w_str})"
                    )
                msg += (
                    f" | UQ 68/95%-cov: {uq['coverage_68pct']:.1%}/{uq['coverage_95pct']:.1%}, "
                    f"ECE: {uq['calibration_ece']:.3f}, std_tot: {uq['mean_total_std']:.4f}{conf_str}"
                )
            print(msg, flush=True)
            for cname, crep in metrics["cases"].items():
                if "aposteriori_secondary_flow" in crep:
                    ap = crep["aposteriori_secondary_flow"]
                    oneway_str = ""
                    if "tbnn_oneway_speed_rel_l2" in ap and ap["coupling_mode"] == "two_way_coupled":
                        oneway_str = f" (1-way={ap['tbnn_oneway_speed_rel_l2']:.2%})"
                    print(
                        f"[A Posteriori {cname}] Secondary speed rel-L2: "
                        f"TBNN={ap['tbnn_speed_rel_l2']:.2%}{oneway_str} vs "
                        f"Boussinesq={ap['boussinesq_speed_rel_l2']:.2%} | "
                        f"Peak |V_sec|: ref={ap['peak_secondary_speed_ref']:.4f}, "
                        f"TBNN={ap['peak_secondary_speed_tbnn']:.4f}, "
                        f"Bous={ap['peak_secondary_speed_boussinesq']:.4f}",
                        flush=True,
                    )
                    if "dns_u_ref_validation" in ap:
                        dns_v = ap["dns_u_ref_validation"]
                        print(
                            f"[A Posteriori vs Real DNS u_ref {cname}] "
                            f"TBNN rel-L2={dns_v['tbnn_vs_dns_speed_rel_l2']:.2%} "
                            f"(corr={dns_v['tbnn_vs_dns_vw_corr']:.4f}) | "
                            f"DNS-b_ref solver rel-L2={dns_v['ref_solver_vs_dns_speed_rel_l2']:.2%} "
                            f"(corr={dns_v['ref_solver_vs_dns_vw_corr']:.4f}) | "
                            f"Boussinesq={dns_v['boussinesq_vs_dns_speed_rel_l2']:.2%} | "
                            f"Peak DNS={dns_v['peak_secondary_speed_dns']:.4f}",
                            flush=True,
                        )
                    conv_flags = ap.get("solver_converged", {})
                    non_conv = [k for k, ok in conv_flags.items() if not ok]
                    if non_conv:
                        res_map = ap.get("solver_pde_residual", {})
                        details = ", ".join(
                            f"{k}(res={res_map.get(k, float('nan')):.2e})" for k in non_conv
                        )
                        print(
                            f"[A Posteriori WARNING {cname}] Solver did NOT converge within "
                            f"max_iter={cfg.training.aposteriori_max_iter}: {details}",
                            flush=True,
                        )
            print(f"[cfd-torch-labs:tbnn] Artifacts saved under: {out_dir}", flush=True)

        telemetry.set_num_epochs(train_epochs)
        tel_report = telemetry.stop()
        if train_ms_per_epoch is not None:
            tel_report["ms_per_epoch"] = round(train_ms_per_epoch, 4)
        save_telemetry(out_dir / "hardware_telemetry.json", tel_report)
        print(telemetry.format_summary(tel_report), flush=True)
    finally:
        if telemetry.is_active:
            telemetry.stop()
        # Release all GPU references and return cached blocks to CUDA between suite/pytest runs
        del (
            cuda_graph,
            static_idx,
            static_idxs,
            static_loss_t,
            lr_tensor,
            train_inv_d,
            train_basis_d,
            train_b_ref_d,
            val_inv_d,
            val_basis_d,
            val_b_ref_d,
            sample_weights_d,
            shuffle_gen,
            optimizer,
            scheduler,
            best_state,
            model,
            trainable_params,
        )
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    return out_dir, metrics


def evaluate_tbnn_checkpoint(
    checkpoint_path: str | Path,
    device_str: str = "auto",
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load a saved TBNN checkpoint and evaluate it on the configured test split."""
    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"TBNN checkpoint not found: {ckpt}")

    device = resolve_device(device_str)
    payload = torch.load(ckpt, map_location=device, weights_only=True)
    cfg = tbnn_config_from_dict(payload["config"])
    feature_stats = payload["feature_stats"]
    dtype = resolve_dtype(cfg.training.dtype)

    model = build_tbnn_model(cfg).to(device=device, dtype=dtype)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    _, val_cases, test_cases = _load_split_cases(cfg)
    if output_dir is not None:
        out_dir = Path(output_dir)
    elif ckpt.parent.name == "checkpoints":
        out_dir = ckpt.parent.parent
    else:
        out_dir = ckpt.parent

    return evaluate_tbnn_cases(
        model=model,
        test_cases=test_cases,
        cfg=cfg,
        feature_stats=feature_stats,
        run_dir=out_dir,
        device=device,
        dtype=dtype,
        val_cases=val_cases,
    )
