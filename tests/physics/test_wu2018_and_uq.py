"""Verification tests for Wu (2018) 47 invariants, UQ TBNN equivariance, and McConkey ingestion."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from scripts.data.prepare_mcconkey_duct import convert_csv_case, convert_npy_case
from src.core.registry import MODEL_REGISTRY
from src.data.turbulence_dataset import generate_synthetic_square_duct_case, load_npz_case
from src.models.turbulence.uq_ensemble import DeepEnsembleTBNN, HeteroscedasticTBNN
from src.physics.turbulence.kinematics import decompose_velocity_gradient
from src.physics.turbulence.pope_basis import compute_pope_invariants, compute_pope_tensor_basis
from src.physics.turbulence.realizability import reynolds_stress_from_anisotropy
from src.physics.turbulence.wu2018_invariants import (
    WU2018_INVARIANT_NAMES,
    compute_wu2018_invariants,
    nondimensionalize_pressure_tke_gradients,
    vector_to_antisymmetric,
)
from src.pipelines.tbnn_config import tbnn_config_from_dict
from src.pipelines.tbnn_runner import train_tbnn


def _random_so3(n: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn((n, 3, 3), generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(a)
    det = torch.linalg.det(q)
    sign = torch.where(det < 0, -1.0, 1.0).unsqueeze(-1)
    q[:, :, 0] = q[:, :, 0] * sign
    return q


def test_wu2018_47_invariants_so3_invariance_rank_and_pope_consistency() -> None:
    assert len(WU2018_INVARIANT_NAMES) == 47

    gen = torch.Generator().manual_seed(12)
    n = 128
    grad_u = torch.randn((n, 3, 3), generator=gen, dtype=torch.float64)
    s, r = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
    gp = torch.randn((n, 3), generator=gen, dtype=torch.float64)
    gk = torch.randn((n, 3), generator=gen, dtype=torch.float64)
    ap = vector_to_antisymmetric(gp)
    ak = vector_to_antisymmetric(gk)

    # Antisymmetry check
    assert torch.allclose(ap, -ap.transpose(-1, -2), atol=1e-14)
    assert torch.allclose(ak, -ak.transpose(-1, -2), atol=1e-14)

    inv47 = compute_wu2018_invariants(s, r, ap, ak)
    assert inv47.shape == (n, 47)
    assert torch.linalg.matrix_rank(inv47).item() == 47

    # Exact consistency of Pope (1975) 5 invariants inside Wu (2018) 47 invariants
    inv5 = compute_pope_invariants(s, r)
    assert torch.allclose(inv47[:, 0], inv5[:, 0], atol=1e-13)  # tr(S^2)
    assert torch.allclose(inv47[:, 2], inv5[:, 1], atol=1e-13)  # tr(R^2)
    assert torch.allclose(inv47[:, 1], inv5[:, 2], atol=1e-13)  # tr(S^3)
    assert torch.allclose(inv47[:, 9], inv5[:, 3], atol=1e-13)  # tr(R^2 S)
    assert torch.allclose(inv47[:, 12], inv5[:, 4], atol=1e-13)  # tr(R^2 S^2)

    # Exact SO(3) rotational invariance across all 47 invariants
    q = _random_so3(n, seed=19)
    qt = q.transpose(-1, -2)
    s_rot = q @ s @ qt
    r_rot = q @ r @ qt
    ap_rot = vector_to_antisymmetric(torch.einsum("nij,nj->ni", q, gp))
    ak_rot = vector_to_antisymmetric(torch.einsum("nij,nj->ni", q, gk))
    assert torch.allclose(ap_rot, q @ ap @ qt, atol=1e-13)
    assert torch.allclose(ak_rot, q @ ak @ qt, atol=1e-13)

    inv47_rot = compute_wu2018_invariants(s_rot, r_rot, ap_rot, ak_rot)
    assert torch.allclose(inv47, inv47_rot, atol=1e-11, rtol=1e-11)


def test_uq_tbnn_predictive_distribution_so3_equivariance() -> None:
    assert "heteroscedastic_tbnn" in MODEL_REGISTRY
    assert "ensemble_tbnn" in MODEL_REGISTRY

    gen = torch.Generator().manual_seed(5)
    n = 24
    grad_u = torch.randn((n, 3, 3), generator=gen, dtype=torch.float64)
    s, r = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
    gp = torch.randn((n, 3), generator=gen, dtype=torch.float64)
    gk = torch.randn((n, 3), generator=gen, dtype=torch.float64)
    k = torch.full((n,), 0.05, dtype=torch.float64)
    eps = torch.full((n,), 0.02, dtype=torch.float64)
    ap, ak = nondimensionalize_pressure_tke_gradients(gp, gk, k, eps)

    q = _random_so3(n, seed=23)
    qt = q.transpose(-1, -2)
    s_rot = q @ s @ qt
    r_rot = q @ r @ qt
    ap_rot, ak_rot = nondimensionalize_pressure_tke_gradients(
        torch.einsum("nij,nj->ni", q, gp),
        torch.einsum("nij,nj->ni", q, gk),
        k,
        eps,
    )

    inv = compute_wu2018_invariants(s, r, ap, ak)
    inv_rot = compute_wu2018_invariants(s_rot, r_rot, ap_rot, ak_rot)
    basis = compute_pope_tensor_basis(s, r)
    basis_rot = compute_pope_tensor_basis(s_rot, r_rot)

    torch.manual_seed(7)
    for model in (
        HeteroscedasticTBNN(n_invariants=47, hidden_dim=16, num_blocks=2).double(),
        DeepEnsembleTBNN(n_invariants=47, hidden_dim=16, num_blocks=2, ensemble_size=3).double(),
    ):
        model.eval()
        pred = model.predict_with_uncertainty(inv, basis)
        pred_rot = model.predict_with_uncertainty(inv_rot, basis_rot)

        # Predictive mean is SO(3)-equivariant; aleatoric scalar std is SO(3)-invariant
        assert torch.allclose(pred_rot.mean, q @ pred.mean @ qt, atol=1e-10, rtol=1e-10)
        assert torch.allclose(pred_rot.aleatoric_std, pred.aleatoric_std, atol=1e-10, rtol=1e-10)


def test_wu47_ensemble_uq_and_aposteriori_end_to_end_smoke(tmp_path: Path) -> None:
    cfg = tbnn_config_from_dict(
        {
            "experiment_name": "smoke_wu47_uq",
            "seed": 42,
            "dataset": {
                "source": "synthetic_duct",
                "train_reynolds": [1800.0, 3500.0],
                "val_reynolds": [2500.0],
                "test_reynolds": [2000.0],
                "synthetic_grid_size": 16,
            },
            "features": {
                "scaling": "wu2018",
                "invariant_set": "wu47",
                "invariant_norm": "signed_log",
                "max_norm": None,
            },
            "model": {
                "name": "ensemble_tbnn",
                "hidden_dim": 16,
                "num_blocks": 2,
                "ensemble_size": 3,
                "activation": "silu",
            },
            "training": {
                "epochs": 4,
                "batch_size": 64,
                "lr": 2e-3,
                "beta_nll": 0.5,
                "lambda_realizability": 0.5,
                "run_aposteriori_solver": True,
                "aposteriori_max_iter": 200,
                "log_every": 2,
            },
        }
    )

    run_dir = tmp_path / "wu47_uq"
    _, metrics = train_tbnn(cfg, device_str="cpu", run_dir=run_dir, skip_eval=False)

    assert metrics is not None
    assert metrics["invariant_set"] == "wu47"
    assert "uq_calibration" in metrics["overall_test"]
    uq_ov = metrics["overall_test"]["uq_calibration"]
    for key in (
        "conformal_coverage_unweighted",
        "conformal_coverage_weighted",
        "conformal_mpiw",
    ):
        assert key in uq_ov
        assert np.isfinite(uq_ov[key])
    assert uq_ov["conformal_mpiw"] > 0.0
    case_rep = metrics["cases"]["synthetic_duct_Re2000"]
    assert "aposteriori_secondary_flow" in case_rep
    assert (run_dir / "figures" / "uq_diagnostics_synthetic_duct_Re2000.png").exists()
    assert (run_dir / "figures" / "aposteriori_secondary_flow_synthetic_duct_Re2000.png").exists()

    with np.load(run_dir / "predictions.npz") as pred_data:
        assert "total_std" in pred_data
        assert "epistemic_std" in pred_data
        assert "aleatoric_std" in pred_data


def test_mcconkey_npy_and_csv_converters(tmp_path: Path) -> None:
    case = generate_synthetic_square_duct_case(2000.0, grid_size=12, seed=3)
    raw_dir = tmp_path / "raw_mcconkey"
    model_dir = raw_dir / "komegasst"
    labels_dir = raw_dir / "labels"
    model_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    prefix = "komegasst_DUCT_2000"
    np.save(model_dir / f"{prefix}_gradU.npy", case.grad_u.reshape(-1, 9))
    np.save(model_dir / f"{prefix}_k.npy", case.k)
    omega = case.epsilon / (0.09 * np.maximum(case.k, 1e-12))
    np.save(model_dir / f"{prefix}_omega.npy", omega)
    assert case.grad_p is not None and case.grad_k is not None and case.u_mean is not None
    np.save(model_dir / f"{prefix}_gradp.npy", case.grad_p)
    np.save(model_dir / f"{prefix}_gradk.npy", case.grad_k)
    np.save(model_dir / f"{prefix}_U.npy", case.u_mean)
    assert case.coords is not None
    c3 = np.column_stack([np.zeros(case.n_points), case.coords])
    np.save(model_dir / f"{prefix}_C.npy", c3)

    tau = reynolds_stress_from_anisotropy(torch.tensor(case.b_ref), torch.tensor(case.k)).numpy()
    np.save(labels_dir / "DUCT_2000_tau.npy", tau)

    out_dir = tmp_path / "processed"
    npz_path = convert_npy_case(raw_dir, "komegasst", "DUCT_2000", out_dir)
    loaded = load_npz_case(npz_path)

    assert loaded.reynolds == 2000.0
    assert loaded.grid_shape == (12, 12)
    assert loaded.grad_p is not None and loaded.grad_k is not None
    assert np.allclose(loaded.b_ref, case.b_ref, atol=1e-6)

    # Also test CSV converter on a small tabular slice
    csv_path = tmp_path / "DUCT_2000.csv"
    axes = ("x", "y", "z")
    header = (
        [f"gradU_{a}{b}" for a in axes for b in axes]
        + ["k", "omega"]
        + [f"b_{i}{j}" for i in range(3) for j in range(i, 3)]
        + [f"gradp{a}" for a in axes]
        + [f"gradk{a}" for a in axes]
    )
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for idx in range(20):
            row = (
                [case.grad_u[idx, i, j] for i in range(3) for j in range(3)]
                + [case.k[idx], omega[idx]]
                + [case.b_ref[idx, i, j] for i in range(3) for j in range(i, 3)]
                + list(case.grad_p[idx])
                + list(case.grad_k[idx])
            )
            writer.writerow(row)

    csv_npz = convert_csv_case(csv_path, tmp_path / "processed_csv")
    loaded_csv = load_npz_case(csv_npz)
    assert loaded_csv.n_points == 20
    assert loaded_csv.reynolds == 2000.0
    assert loaded_csv.grad_p is not None


def test_split_conformal_5dof_uq_calibration() -> None:
    """Split conformal 5-DoF calibration restores ~95% coverage under heavy-tailed errors."""
    from src.benchmarks.duct_anisotropy import (
        evaluate_uq_calibration,
        fit_split_conformal_quantiles,
    )

    rng = np.random.default_rng(2026)
    n_cal, n_test = 4000, 4000
    # Heavy-tailed Student-t (df=3) noise where raw Gaussian sigma undercovers 95% intervals
    raw_cal = rng.standard_t(df=3, size=(n_cal, 3, 3)) * 0.05
    raw_test = rng.standard_t(df=3, size=(n_test, 3, 3)) * 0.05
    err_cal = 0.5 * (raw_cal + np.swapaxes(raw_cal, -1, -2))
    err_test = 0.5 * (raw_test + np.swapaxes(raw_test, -1, -2))
    std_cal = torch.full((n_cal, 3, 3), 0.05, dtype=torch.float64)
    std_test = torch.full((n_test, 3, 3), 0.05, dtype=torch.float64)

    cal = fit_split_conformal_quantiles(
        b_mean_cal=torch.zeros((n_cal, 3, 3), dtype=torch.float64),
        total_std_cal=std_cal,
        b_ref_cal=torch.tensor(err_cal, dtype=torch.float64),
    )
    res = evaluate_uq_calibration(
        b_mean=torch.zeros((n_test, 3, 3), dtype=torch.float64),
        total_std=std_test,
        epistemic_std=std_test * 0.5,
        aleatoric_std=std_test * 0.866,
        b_ref=torch.tensor(err_test, dtype=torch.float64),
        conformal_calibration=cal,
    )
    assert res["coverage_95pct"] < 0.90  # Raw Gaussian intervals undercover heavy tails
    conf = res["conformal_uq"]
    assert 0.93 <= conf["coverage_95pct"] <= 0.97
    assert conf["calibration_ece"] < res["calibration_ece"]
    assert conf["q95_scale_vs_gaussian"] > 1.3


def _make_sym_traceless_errors(raw_5: np.ndarray) -> np.ndarray:
    """Embed 5 independent entries (b11, b22, b12, b13, b23) into Sym_0(R^3)."""
    n = raw_5.shape[0]
    b = np.zeros((n, 3, 3), dtype=np.float64)
    b[:, 0, 0] = raw_5[:, 0]
    b[:, 1, 1] = raw_5[:, 1]
    b[:, 2, 2] = -(raw_5[:, 0] + raw_5[:, 1])
    b[:, 0, 1] = b[:, 1, 0] = raw_5[:, 2]
    b[:, 0, 2] = b[:, 2, 0] = raw_5[:, 3]
    b[:, 1, 2] = b[:, 2, 1] = raw_5[:, 4]
    return b


def test_weighted_conformal_5dof_iid_recovers_standard_split_conformal() -> None:
    """Under i.i.d. invariants (even with degenerate columns), weights -> uniform & match split-conformal."""
    from src.physics.turbulence.conformal_uq import (
        estimate_likelihood_ratio_weights,
        evaluate_weighted_conformal_5dof,
    )

    rng = np.random.default_rng(101)
    n_cal, n_test = 3000, 3000
    # 5 invariants with 2 degenerate identically-zero columns (like lambda_3, lambda_4 in 2D shear)
    inv_cal = np.zeros((n_cal, 5), dtype=np.float64)
    inv_test = np.zeros((n_test, 5), dtype=np.float64)
    inv_cal[:, [0, 1, 4]] = rng.normal(0.0, 1.0, size=(n_cal, 3))
    inv_test[:, [0, 1, 4]] = rng.normal(0.0, 1.0, size=(n_test, 3))

    w_info = estimate_likelihood_ratio_weights(inv_cal, inv_test)
    assert np.isfinite(w_info["weights_cal"]).all()
    assert np.isfinite(w_info["weights_test"]).all()
    assert w_info["ess_ratio"] > 0.90
    assert w_info["weight_std"] < 0.35

    err_cal = _make_sym_traceless_errors(rng.standard_t(df=4, size=(n_cal, 5)) * 0.04)
    err_test = _make_sym_traceless_errors(rng.standard_t(df=4, size=(n_test, 5)) * 0.04)
    std_cal = np.full((n_cal, 3, 3), 0.04, dtype=np.float64)
    std_test = np.full((n_test, 3, 3), 0.04, dtype=np.float64)

    res = evaluate_weighted_conformal_5dof(
        b_mean_cal=np.zeros_like(err_cal),
        total_std_cal=std_cal,
        b_ref_cal=err_cal,
        b_mean_test=np.zeros_like(err_test),
        total_std_test=std_test,
        b_ref_test=err_test,
        inv_cal=inv_cal,
        inv_test=inv_test,
        alpha=0.05,
    )
    assert np.isfinite(res["conformal_coverage_unweighted"])
    assert np.isfinite(res["conformal_coverage_weighted"])
    assert np.isfinite(res["conformal_mpiw"]) and res["conformal_mpiw"] > 0.0
    assert 0.93 <= res["conformal_coverage_unweighted"] <= 0.97
    assert 0.93 <= res["conformal_coverage_weighted"] <= 0.97
    assert abs(res["conformal_coverage_weighted"] - res["conformal_coverage_unweighted"]) < 0.015
    assert (
        abs(res["quantile_weighted_mean"] - res["quantile_unweighted"])
        / max(res["quantile_unweighted"], 1e-12)
        < 0.08
    )


def test_weighted_conformal_5dof_covariate_shift_recovers_nominal_coverage() -> None:
    """Under synthetic covariate shift, weighted conformal restores ~1-alpha coverage without NaN."""
    from src.physics.turbulence.conformal_uq import evaluate_weighted_conformal_5dof

    rng = np.random.default_rng(2027)
    n_cal, n_test = 5000, 3000

    # Location shift along invariant 0: cal ~ N(0, I_5), test ~ N([1.5, 0, 0, 0, 0], I_5)
    inv_cal = rng.normal(0.0, 1.0, size=(n_cal, 5))
    inv_test = rng.normal(0.0, 1.0, size=(n_test, 5))
    inv_test[:, 0] += 1.5

    # Heteroscedastic true error grows strongly in the shifted region while predicted sigma is flat
    scale_cal = 0.03 * (1.0 + 1.5 * np.log1p(np.exp(inv_cal[:, 0])))
    scale_test = 0.03 * (1.0 + 1.5 * np.log1p(np.exp(inv_test[:, 0])))
    err_cal = _make_sym_traceless_errors(
        rng.normal(0.0, 1.0, size=(n_cal, 5)) * scale_cal[:, None]
    )
    err_test = _make_sym_traceless_errors(
        rng.normal(0.0, 1.0, size=(n_test, 5)) * scale_test[:, None]
    )
    std_cal = np.full((n_cal, 3, 3), 0.05, dtype=np.float64)
    std_test = np.full((n_test, 3, 3), 0.05, dtype=np.float64)

    res = evaluate_weighted_conformal_5dof(
        b_mean_cal=np.zeros_like(err_cal),
        total_std_cal=std_cal,
        b_ref_cal=err_cal,
        b_mean_test=np.zeros_like(err_test),
        total_std_test=std_test,
        b_ref_test=err_test,
        inv_cal=inv_cal,
        inv_test=inv_test,
        alpha=0.05,
    )
    cov_u = res["conformal_coverage_unweighted"]
    cov_w = res["conformal_coverage_weighted"]
    assert np.isfinite(cov_u) and np.isfinite(cov_w)
    assert np.isfinite(res["conformal_mpiw"]) and res["conformal_mpiw"] > 0.0
    assert np.isfinite(res["weight_ess"]) and res["weight_ess_ratio"] < 0.75

    # Standard split-conformal undercovers substantially under shift; weighted restores ~0.95
    assert cov_u < 0.86
    assert 0.91 <= cov_w <= 0.99
    assert abs(cov_w - 0.95) < abs(cov_u - 0.95)
    assert res["conformal_mpiw"] > res["conformal_mpiw_unweighted"]

    # Also verify pure scale/variance covariate shift (tests quadratic [x, x^2] density-ratio terms)
    inv_cal_s = rng.normal(0.0, 1.0, size=(4000, 5))
    inv_test_s = rng.normal(0.0, 1.6, size=(2500, 5))
    r_cal = 0.02 * (1.0 + 0.6 * np.sum(inv_cal_s**2, axis=1))
    r_test = 0.02 * (1.0 + 0.6 * np.sum(inv_test_s**2, axis=1))
    res_scale = evaluate_weighted_conformal_5dof(
        b_mean_cal=np.zeros((4000, 3, 3), dtype=np.float64),
        total_std_cal=np.full((4000, 3, 3), 0.05, dtype=np.float64),
        b_ref_cal=_make_sym_traceless_errors(
            rng.normal(0.0, 1.0, size=(4000, 5)) * r_cal[:, None]
        ),
        b_mean_test=np.zeros((2500, 3, 3), dtype=np.float64),
        total_std_test=np.full((2500, 3, 3), 0.05, dtype=np.float64),
        b_ref_test=_make_sym_traceless_errors(
            rng.normal(0.0, 1.0, size=(2500, 5)) * r_test[:, None]
        ),
        inv_cal=inv_cal_s,
        inv_test=inv_test_s,
        alpha=0.05,
    )
    assert np.isfinite(res_scale["conformal_coverage_weighted"])
    assert np.isfinite(res_scale["conformal_mpiw"]) and res_scale["conformal_mpiw"] > 0.0
    assert abs(res_scale["conformal_coverage_weighted"] - 0.95) < abs(
        res_scale["conformal_coverage_unweighted"] - 0.95
    )
