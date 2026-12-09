"""Phase 1 float64 verification tests: Wu (2019) optimal nu_t* and Leave-Geometry-Out splits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.data.prepare_mcconkey_all import (
    classify_mcconkey_case,
    convert_mcconkey_all_geometries,
)
from src.data.turbulence_dataset import (
    TurbulenceCase,
    compute_geometry_sample_weights,
    generate_synthetic_square_duct_case,
    load_npz_case,
    validate_physical_split,
)
from src.models.turbulence import Wu2019OptimalNutTBNN
from src.physics.turbulence.kinematics import (
    compute_optimal_eddy_viscosity,
    decompose_velocity_gradient,
    nondimensionalize_strain_rotation,
)
from src.physics.turbulence.pope_basis import compute_pope_invariants, compute_pope_tensor_basis
from src.pipelines.tbnn_config import tbnn_config_from_dict
from src.pipelines.tbnn_runner import train_tbnn


def _random_so3_matrix(rng: np.random.Generator) -> torch.Tensor:
    a = rng.normal(size=(3, 3))
    q, _ = np.linalg.qr(a)
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return torch.tensor(q, dtype=torch.float64)


def test_wu2019_optimal_nut_orthogonality_invariance_and_reconstruction_float64() -> None:
    rng = np.random.default_rng(2019)
    n = 64
    grad_u = torch.tensor(rng.normal(size=(n, 3, 3)), dtype=torch.float64)
    k = torch.tensor(rng.uniform(0.02, 0.8, size=(n,)), dtype=torch.float64)
    eps = torch.tensor(rng.uniform(0.01, 0.5, size=(n,)), dtype=torch.float64)
    raw_b = torch.tensor(rng.normal(scale=0.1, size=(n, 3, 3)), dtype=torch.float64)
    b_ref = 0.5 * (raw_b + raw_b.transpose(-1, -2))
    eye = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    b_ref = b_ref - (b_ref.diagonal(dim1=-2, dim2=-1).sum(-1) / 3.0)[:, None, None] * eye

    s_t, r_t = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
    nu_t_star, b_opt_lin, b_perp = compute_optimal_eddy_viscosity(b_ref, grad_u, k)

    # 1. Positivity & exact reconstruction
    assert torch.all(nu_t_star >= 0.0)
    assert torch.allclose(b_opt_lin + b_perp, b_ref, atol=1e-14)

    # 2. Exact orthogonality <b_perp, S>_F == 0 on all active diffusive cells (nu_t* > 0)
    pos = nu_t_star > 0.0
    assert torch.any(pos)
    inner = torch.sum(b_perp[pos] * s_t[pos], dim=(-2, -1))
    assert torch.allclose(inner, torch.zeros_like(inner), atol=1e-12)

    # 3. Exact SO(3) invariance of nu_t* and equivariance of b_opt_lin / b_perp
    q = _random_so3_matrix(rng)
    grad_rot = q @ grad_u @ q.T
    b_rot = q @ b_ref @ q.T
    nu_t_rot, b_opt_rot, b_perp_rot = compute_optimal_eddy_viscosity(b_rot, grad_rot, k)
    assert torch.allclose(nu_t_rot, nu_t_star, atol=1e-12)
    assert torch.allclose(b_opt_rot, q @ b_opt_lin @ q.T, atol=1e-12)
    assert torch.allclose(b_perp_rot, q @ b_perp @ q.T, atol=1e-12)

    # 4. Equivalence between S-projection and T^(1)-projection for both ling2016 and wu2018
    for scaling in ("ling2016", "wu2018"):
        s_hat, r_hat = nondimensionalize_strain_rotation(s_t, r_t, k, eps, scaling=scaling)
        basis = compute_pope_tensor_basis(s_hat, r_hat)
        t1 = basis[:, 0]
        t1_norm_sq = torch.sum(t1 * t1, dim=(-2, -1), keepdim=True)
        proj = torch.clamp(torch.sum(b_ref * t1, dim=(-2, -1), keepdim=True) / (t1_norm_sq + 1e-12), max=0.0)
        b_opt_via_t1 = proj * t1
        assert torch.allclose(b_opt_via_t1, b_opt_lin, atol=1e-11)


def test_wu2019_optimal_nut_tbnn_equivariance_orthogonality_and_positivity_float64() -> None:
    rng = np.random.default_rng(77)
    n = 32
    grad_u = torch.tensor(rng.normal(size=(n, 3, 3)), dtype=torch.float64)
    k = torch.tensor(rng.uniform(0.05, 0.5, size=(n,)), dtype=torch.float64)
    eps = torch.tensor(rng.uniform(0.02, 0.4, size=(n,)), dtype=torch.float64)

    s_t, r_t = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
    s_hat, r_hat = nondimensionalize_strain_rotation(s_t, r_t, k, eps, scaling="wu2018")
    inv = compute_pope_invariants(s_hat, r_hat)
    basis = compute_pope_tensor_basis(s_hat, r_hat)

    model = Wu2019OptimalNutTBNN(n_invariants=5, hidden_dim=16, num_blocks=2, c_mu_anchor=0.09).double()
    model.eval()

    # At initialization: exact Boussinesq equilibrium (g1 == -0.09, b_perp == 0)
    b_lin0, b_perp0, coeffs0 = model.predict_decomposed(inv, basis)
    assert torch.allclose(coeffs0[:, 0], torch.full((n,), -0.09, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(b_perp0, torch.zeros_like(b_perp0), atol=1e-14)
    assert torch.allclose(b_lin0 + b_perp0, model(inv, basis), atol=1e-14)

    # Perturb heads to large random values -> g1 must remain strictly <= 0 & b_perp orthogonal to S
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(mean=0.0, std=1.5)

    b_lin, b_perp, coeffs = model.predict_decomposed(inv, basis)
    assert torch.all(coeffs[:, 0] <= 0.0)
    assert torch.allclose(b_lin + b_perp, model(inv, basis), atol=1e-13)
    # Exact symmetry, zero trace, and orthogonality <b_perp, S>_F == 0
    assert torch.allclose(b_perp, b_perp.transpose(-1, -2), atol=1e-13)
    assert torch.allclose(b_perp.diagonal(dim1=-2, dim2=-1).sum(-1), torch.zeros(n, dtype=torch.float64), atol=1e-13)
    assert torch.allclose(torch.sum(b_perp * s_t, dim=(-2, -1)), torch.zeros(n, dtype=torch.float64), atol=1e-12)

    # Exact SO(3) equivariance
    q = _random_so3_matrix(rng)
    s_rot, r_rot = decompose_velocity_gradient(q @ grad_u @ q.T, enforce_traceless_s=True)
    sh_r, rh_r = nondimensionalize_strain_rotation(s_rot, r_rot, k, eps, scaling="wu2018")
    inv_r = compute_pope_invariants(sh_r, rh_r)
    basis_r = compute_pope_tensor_basis(sh_r, rh_r)
    b_lin_r, b_perp_r, _ = model.predict_decomposed(inv_r, basis_r)
    assert torch.allclose(b_lin_r, q @ b_lin @ q.T, atol=1e-11)
    assert torch.allclose(b_perp_r, q @ b_perp @ q.T, atol=1e-11)


def test_leave_geometry_out_guard_and_geometry_balancing() -> None:
    def _dummy_case(name: str, geom: str, n_pts: int) -> TurbulenceCase:
        return TurbulenceCase(
            name=name,
            reynolds=2000.0,
            grad_u=np.zeros((n_pts, 3, 3)),
            k=np.ones(n_pts),
            epsilon=np.ones(n_pts),
            b_ref=np.zeros((n_pts, 3, 3)),
            geometry=geom,
        )

    c_duct = _dummy_case("duct_1", "square_duct", 10)
    c_bump = _dummy_case("bump_1", "parametric_bumps", 100)
    c_val = _dummy_case("duct_2", "square_duct", 10)
    c_hills = _dummy_case("hills_1", "periodic_hills", 20)

    # Valid Leave-Geometry-Out split passes cleanly
    validate_physical_split([c_duct, c_bump], [c_val], [c_hills], protocol="leave_geometry_out")

    # Geometry leakage into train or val must raise ValueError
    with pytest.raises(ValueError, match="Leave-Geometry-Out violation"):
        validate_physical_split([c_duct, c_hills], [c_val], [_dummy_case("hills_2", "periodic_hills", 10)], protocol="leave_geometry_out")

    # Geometry sample weights equalize total weight per geometry family
    weights = compute_geometry_sample_weights([c_duct, c_bump])
    assert weights.shape == (110,)
    assert pytest.approx(float(weights[:10].sum()), rel=1e-12) == float(weights[10:].sum())


def test_prepare_mcconkey_all_geometries_csv_conversion(tmp_path: Path) -> None:
    assert classify_mcconkey_case("case_1p0")[0] == "periodic_hills"
    assert classify_mcconkey_case("cbfs13700")[0] == "curved_backward_facing_step"
    assert classify_mcconkey_case("convdiv12600")[0] == "converging_diverging_channel"
    assert classify_mcconkey_case("h31")[0] == "parametric_bumps"
    assert classify_mcconkey_case("squareDuctAve_Re_2000")[0] == "square_duct"

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    rans_cols = [
        "komegasst_U_1", "komegasst_U_2", "komegasst_U_3",
        "komegasst_k", "komegasst_epsilon", "komegasst_omega", "komegasst_nut",
        "komegasst_gradU_11", "komegasst_gradU_12", "komegasst_gradU_13",
        "komegasst_gradU_21", "komegasst_gradU_22", "komegasst_gradU_23",
        "komegasst_gradU_31", "komegasst_gradU_32", "komegasst_gradU_33",
        "komegasst_gradp_1", "komegasst_gradp_2", "komegasst_gradp_3",
        "komegasst_gradk_1", "komegasst_gradk_2", "komegasst_gradk_3",
        "komegasst_wallDistance",
        "komegasst_C_1", "komegasst_C_2", "komegasst_C_3",
        "Case",
    ]
    ref_cols = ["REF_b_11", "REF_b_12", "REF_b_13", "REF_b_22", "REF_b_23", "REF_b_33", "REF_k", "Case"]
    r_lines = [",".join(rans_cols)]
    f_lines = [",".join(ref_cols)]

    for cname in ("case_1p0", "cbfs13700", "squareDuctAve_Re_2000"):
        for idx in range(4):
            y = -0.25 if idx < 2 else 0.25
            z = -0.25 if idx % 2 == 0 else 0.25
            r_lines.append(
                f"1.0,0.0,0.0,0.05,0.02,4.0,0.001,0.0,1.5,0.2,0.0,0.0,0.0,0.0,0.0,0.0,"
                f"-0.01,0.0,0.0,0.0,0.01,0.01,0.12,0.0,{y},{z},{cname}"
            )
            f_lines.append(f"0.1,0.04,0.01,-0.04,0.01,-0.06,0.06,{cname}")
    # Add 1 missing-value row to confirm clean finite filtering
    r_lines.append(
        "1.0,0.0,0.0,0.05,0.02,4.0,0.001,0.0,1.5,0.2,0.0,0.0,0.0,0.0,0.0,0.0,"
        "-0.01,0.0,0.0,0.0,0.01,0.01,0.12,0.0,0.0,0.0,cbfs13700"
    )
    f_lines.append(",0.04,0.01,-0.04,0.01,-0.06,0.06,cbfs13700")

    (raw_dir / "komegasst.csv").write_text("\n".join(r_lines) + "\n", encoding="utf-8")
    (raw_dir / "REF.csv").write_text("\n".join(f_lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "processed"
    written = convert_mcconkey_all_geometries(raw_dir, out_dir, rans_model="komegasst")
    assert set(written.keys()) == {"periodic_hills", "curved_backward_facing_step", "square_duct"}
    assert (out_dir / "mcconkey_manifest.json").is_file()

    cbfs = load_npz_case(written["curved_backward_facing_step"][0])
    assert cbfs.geometry == "curved_backward_facing_step"
    assert cbfs.n_points == 4  # 1 incomplete row dropped
    assert cbfs.wall_dist is not None and cbfs.wall_dist.shape == (4,)


def test_wu2019_optimal_nut_end_to_end_training_and_conditioning_metrics(tmp_path: Path) -> None:
    cfg = tbnn_config_from_dict(
        {
            "experiment_name": "test_wu2019_e2e",
            "seed": 13,
            "dataset": {
                "source": "synthetic_duct",
                "train_reynolds": [1800.0, 2400.0],
                "val_reynolds": [2200.0],
                "test_reynolds": [2000.0],
                "synthetic_grid_size": 12,
            },
            "features": {
                "scaling": "wu2018",
                "invariant_set": "wu47",
                "invariant_norm": "signed_log",
                "max_norm": None,
            },
            "model": {
                "name": "wu2019_optimal_nut",
                "hidden_dim": 16,
                "num_blocks": 2,
                "activation": "silu",
            },
            "training": {
                "epochs": 2,
                "batch_size": 32,
                "lambda_nut_star": 1.0,
                "lambda_b_perp": 1.0,
                "run_aposteriori_solver": False,
                "log_every": 2,
            },
        }
    )
    run_dir = tmp_path / "run_wu2019"
    train_tbnn(cfg, device_str="cpu", run_dir=run_dir, skip_eval=False)

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["model"] == "wu2019_optimal_nut"
    assert "wu2019_conditioning" in metrics["overall_test"]
    assert "square_duct" in metrics["per_geometry"]
    cond = metrics["overall_test"]["wu2019_conditioning"]
    assert cond["b_opt_lin_rmse"] >= 0.0
    assert cond["b_perp_rmse"] >= 0.0
    assert 0.0 <= cond["pred_explicit_anisotropy_ratio"] <= 1.5
    assert generate_synthetic_square_duct_case(2000.0, grid_size=12).geometry == "square_duct"
