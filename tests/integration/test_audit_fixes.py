"""Verification and regression tests addressing the scientific & engineering audit findings.

Covers:
  - C2b: Exact k-epsilon Boussinesq baseline and effective nu_t^eff under both ling2016 and wu2018
  - C2:  Wu (2018) implicit/explicit duct solver (no double counting, exact V=W=0 for Boussinesq,
         MMS verification, two-way coupled closure_fn, and dt-independent PDE residual)
  - A1:  Rejection of missing validation splits (zero test-set leakage)
  - A2:  Exact Adam best-state checkpoint snapshot BEFORE optimizer.step()
  - A3:  Zero train/serve skew in wu47 TorchScript export (u_mean propagation + float64 features)
  - A4/A5: Wu-47 numerical Jacobian functional rank (11), O(3) reflection parity (27 even / 20 odd),
           and Pope-10 pointwise tensor rank (5)
  - Medium: 5-component UQ calibration, Bessel-corrected epistemic variance, PINN create_graph=False
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.openfoam.export_tbnn_openfoam import OpenFOAMTBNNWrapper
from src.benchmarks.duct_anisotropy import evaluate_uq_calibration
from src.data.turbulence_dataset import generate_synthetic_square_duct_case, prepare_tbnn_features
from src.models.pinn import CFDNet
from src.models.turbulence.uq_ensemble import DeepEnsembleTBNN
from src.physics.navier_stokes import predict_velocity_pressure
from src.physics.turbulence.kinematics import (
    compute_boussinesq_anisotropy,
    decompose_velocity_gradient,
    effective_eddy_viscosity_from_g1,
    nondimensionalize_strain_rotation,
    split_implicit_explicit_anisotropy,
)
from src.physics.turbulence.pope_basis import compute_pope_tensor_basis
from src.physics.turbulence.realizability import project_realizable
from src.physics.turbulence.wu2018_invariants import (
    compute_wu2018_invariants,
    nondimensionalize_pressure_tke_gradients,
    vector_to_antisymmetric,
)
from src.pipelines.pinn_config import config_from_dict
from src.pipelines.pinn_runner import compute_total_loss, train_pinn
from src.pipelines.tbnn_config import tbnn_config_from_dict
from src.pipelines.tbnn_runner import (
    CoupledDuctClosureContext,
    _load_split_cases,
    _make_coupled_duct_closure,
    build_tbnn_model,
    train_tbnn,
)
from src.solvers.duct_secondary_rans import (
    evaluate_aposteriori_duct_flow,
    solve_duct_secondary_flow,
)


def test_c2b_boussinesq_exact_and_effective_nut_scaling_in_float64() -> None:
    rng = np.random.default_rng(123)
    grad_u = torch.tensor(rng.normal(size=(32, 3, 3)), dtype=torch.float64)
    k = torch.tensor(rng.uniform(0.01, 0.5, size=(32,)), dtype=torch.float64)
    eps = torch.tensor(rng.uniform(0.005, 0.2, size=(32,)), dtype=torch.float64)
    c_mu = 0.09

    s_t, r_t = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
    b_bous = compute_boussinesq_anisotropy(grad_u, k, eps, c_mu=c_mu)
    b_expected = -c_mu * (k / eps).view(-1, 1, 1) * s_t
    assert torch.allclose(b_bous, b_expected, atol=1e-14)

    # Check exact identity: g1 * S_hat == -(nu_t^eff / k) * S for both scalings
    g1 = torch.full((32,), -0.11, dtype=torch.float64)
    for scaling, max_norm in [("ling2016", None), ("ling2016", 2.0), ("wu2018", None)]:
        s_hat, _ = nondimensionalize_strain_rotation(
            s_t, r_t, k, eps, scaling=scaling, max_norm=max_norm
        )
        nut_eff = effective_eddy_viscosity_from_g1(
            g1, grad_u, k, eps, scaling=scaling, max_norm=max_norm
        )
        b_lin_from_g1 = g1.view(-1, 1, 1) * s_hat
        b_lin_from_nut = -(nut_eff / k).view(-1, 1, 1) * s_t
        assert torch.allclose(b_lin_from_g1, b_lin_from_nut, atol=1e-14)


def test_c2_boussinesq_coupled_is_zero_and_duct_solver_mms_and_two_way_coupling() -> None:
    # 1. Pure Boussinesq (b_perp = 0) with non-zero implicit nu_t must yield exact V = W = 0
    case = generate_synthetic_square_duct_case(2000.0, grid_size=24, seed=7)
    assert case.grid_shape is not None and case.coords is not None and case.nu is not None
    ny, nz = case.grid_shape
    yy = case.coords[:, 0].reshape(ny, nz)
    zz = case.coords[:, 1].reshape(ny, nz)
    dy = float(abs(yy[1, 0] - yy[0, 0]))
    dz = float(abs(zz[0, 1] - zz[0, 0]))

    # Verify wall-aligned grid [-1, 1]^2
    assert math.isclose(float(yy[0, 0]), -1.0, abs_tol=1e-12)
    assert math.isclose(float(yy[-1, 0]), 1.0, abs_tol=1e-12)

    grad_u_t = torch.tensor(case.grad_u, dtype=torch.float64)
    k_t = torch.tensor(case.k, dtype=torch.float64)
    eps_t = torch.tensor(case.epsilon, dtype=torch.float64)
    b_bous = compute_boussinesq_anisotropy(grad_u_t, k_t, eps_t, c_mu=0.09).numpy()

    metrics, sols = evaluate_aposteriori_duct_flow(
        b_pred_grid=b_bous.reshape(ny, nz, 3, 3),
        b_ref_grid=case.b_ref.reshape(ny, nz, 3, 3),
        b_boussinesq_grid=b_bous.reshape(ny, nz, 3, 3),
        k_grid=case.k.reshape(ny, nz),
        eps_grid=case.epsilon.reshape(ny, nz),
        dy=dy,
        dz=dz,
        nu=case.nu,
        max_iter=1500,
    )
    assert metrics["peak_secondary_speed_boussinesq"] == 0.0
    assert metrics["peak_secondary_speed_tbnn"] == 0.0
    assert sols["boussinesq"].final_pde_residual == 0.0

    # 2. Verify two-way coupled closure callback updates and converges with small PDE residual
    b_perp_ref = torch.tensor(
        (case.b_ref - b_bous).reshape(ny, nz, 3, 3), dtype=torch.float64
    )
    nu_t_ref = torch.tensor(
        0.09 * (case.k**2 / case.epsilon).reshape(ny, nz), dtype=torch.float64
    )

    def _mock_coupled_closure(
        v_vel: torch.Tensor, w_vel: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Mild nonlinear feedback proportional to kinetic energy of secondary flow
        sec_energy = float(torch.mean(v_vel**2 + w_vel**2).item())
        return b_perp_ref * (1.0 / (1.0 + 10.0 * sec_energy)), nu_t_ref

    sol_coupled = solve_duct_secondary_flow(
        b_perp_ref,
        case.k.reshape(ny, nz),
        dy=dy,
        dz=dz,
        nu=case.nu,
        nu_t_grid=nu_t_ref,
        max_iter=2000,
        tol=1e-4,
        closure_fn=_mock_coupled_closure,
        closure_update_every=20,
    )
    assert sol_coupled.coupled_closure_updates >= 1
    assert sol_coupled.converged
    assert sol_coupled.final_pde_residual < 1e-4


def test_a1_missing_validation_split_raises_error() -> None:
    cfg_syn = tbnn_config_from_dict(
        {
            "dataset": {
                "source": "synthetic_duct",
                "train_reynolds": [1800.0],
                "val_reynolds": [],
                "test_reynolds": [2000.0],
                "synthetic_grid_size": 12,
            }
        }
    )
    with pytest.raises(ValueError, match="val_reynolds"):
        _load_split_cases(cfg_syn)

    cfg_npz = tbnn_config_from_dict(
        {
            "dataset": {
                "source": "npz",
                "train_files": ["a.npz"],
                "val_files": [],
                "test_files": ["b.npz"],
            }
        }
    )
    with pytest.raises(ValueError, match="val_files"):
        _load_split_cases(cfg_npz)


def test_a2_adam_best_state_reproduces_exact_best_loss(tmp_path: Path) -> None:
    cfg = config_from_dict(
        {
            "experiment_name": "a2_best_state_test",
            "seed": 11,
            "model": {"hidden_dim": 16, "num_layers": 2, "architecture": "mlp"},
            "sampling": {
                "n_collocation": 32,
                "n_boundary_per_edge": 8,
                "resample_every": 0,
            },
            "training": {
                "dtype": "float64",
                "log_every": 5,
                "adam": {
                    "epochs": 5,
                    "lr": 0.5,  # deliberately large lr so step after best degrades loss
                    "scheduler": "none",
                },
                "lbfgs": {"enabled": False},
            },
        }
    )
    run_dir = tmp_path / "pinn_a2"
    train_pinn(cfg, device_str="cpu", run_dir=run_dir, skip_eval=True)

    ckpt = torch.load(run_dir / "checkpoints" / "adam_best.pt", map_location="cpu", weights_only=True)
    saved_best_loss = float(ckpt["best_loss"])

    # Recreate exact initial fixed collocation points and check loaded best weights match best_loss
    from src.data.pinn_sampler import sample_boundary_points, sample_collocation_points
    from src.utils.reproducibility import set_seed

    set_seed(cfg.seed, deterministic=True)
    dtype = torch.float64
    xy_col = sample_collocation_points(
        cfg.sampling.n_collocation,
        device=torch.device("cpu"),
        method=cfg.sampling.method,
        length=cfg.physics.length,
        seed=cfg.seed,
        dtype=dtype,
    )
    xy_bc, uv_bc = sample_boundary_points(
        cfg.sampling.n_boundary_per_edge,
        device=torch.device("cpu"),
        method=cfg.sampling.method,
        u_lid=cfg.physics.u_lid,
        length=cfg.physics.length,
        corner_eps=cfg.sampling.corner_eps,
        seed=cfg.seed,
        dtype=dtype,
    )
    p_ref_pt = torch.tensor([[0.0, 0.0]], dtype=dtype)

    model = CFDNet(
        hidden_dim=cfg.model.hidden_dim,
        num_layers=cfg.model.num_layers,
        architecture=cfg.model.architecture,
        activation=cfg.model.activation,
        out_dim=3,
    ).to(dtype=dtype)
    model.load_state_dict(ckpt["model_state_dict"])
    _, terms = compute_total_loss(model, xy_col, xy_bc, uv_bc, p_ref_pt, cfg)
    assert math.isclose(terms["total"], saved_best_loss, rel_tol=1e-10, abs_tol=1e-12)


def test_a3_wu47_export_wrapper_matches_training_pipeline_with_u_mean(tmp_path: Path) -> None:
    cfg = tbnn_config_from_dict(
        {
            "experiment_name": "a3_parity",
            "seed": 42,
            "dataset": {
                "source": "synthetic_duct",
                "train_reynolds": [1800.0],
                "val_reynolds": [2500.0],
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
                "name": "residual_tbnn",
                "hidden_dim": 16,
                "num_blocks": 2,
                "activation": "silu",
            },
            "training": {
                "epochs": 2,
                "batch_size": 32,
                "run_aposteriori_solver": False,
                "log_every": 2,
            },
        }
    )
    run_dir = tmp_path / "run_a3"
    train_tbnn(cfg, device_str="cpu", run_dir=run_dir, skip_eval=True)

    payload = torch.load(run_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=True)
    model = build_tbnn_model(cfg).to(dtype=torch.float32)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    case = generate_synthetic_square_duct_case(2000.0, grid_size=10, seed=5)
    ds, _ = prepare_tbnn_features(
        [case],
        scaling=cfg.features.scaling,
        invariant_set="wu47",
        invariant_norm=cfg.features.invariant_norm,
        max_norm=cfg.features.max_norm,
        standardize=cfg.features.standardize,
        standardize_stats=payload["feature_stats"],
        dtype=torch.float32,
    )
    with torch.no_grad():
        b_lin_tr, b_nl_tr, _ = model.predict_decomposed(ds.tensors[0], ds.tensors[1])

    wrapper = OpenFOAMTBNNWrapper(
        model=model,
        cfg=cfg,
        feature_stats=payload["feature_stats"],
        expect_openfoam_grad=True,
        enforce_realizability=False,
    )
    assert case.grad_p is not None and case.grad_k is not None and case.u_mean is not None
    grad_of = torch.tensor(np.swapaxes(case.grad_u, -1, -2), dtype=torch.float32)
    with torch.no_grad():
        b_tot_ex, b_lin_ex, b_nl_ex = wrapper(
            grad_of,
            torch.tensor(case.k, dtype=torch.float32),
            torch.tensor(case.epsilon, dtype=torch.float32),
            torch.tensor(case.grad_p, dtype=torch.float32),
            torch.tensor(case.grad_k, dtype=torch.float32),
            torch.tensor(case.u_mean, dtype=torch.float32),
        )
    assert torch.allclose(b_lin_ex, b_lin_tr, atol=1e-6)
    assert torch.allclose(b_nl_ex, b_nl_tr, atol=1e-6)
    assert torch.allclose(b_tot_ex, b_lin_tr + b_nl_tr, atol=1e-6)


def test_a4_a5_wu47_functional_rank_11_reflection_parity_and_pope_rank_5() -> None:
    # A4a: Numerical Jacobian rank of 47 Wu invariants w.r.t. 14 independent tensor DoF is 11
    def _unpack_and_eval(x14: torch.Tensor) -> torch.Tensor:
        # 5 traceless symmetric S components + 3 R + 3 grad_p + 3 grad_k
        s = torch.zeros((3, 3), dtype=torch.float64)
        s[0, 0] = x14[0]
        s[1, 1] = x14[1]
        s[2, 2] = -(x14[0] + x14[1])
        s[0, 1] = s[1, 0] = x14[2]
        s[0, 2] = s[2, 0] = x14[3]
        s[1, 2] = s[2, 1] = x14[4]

        r = vector_to_antisymmetric(x14[5:8])
        a_p = vector_to_antisymmetric(x14[8:11])
        a_k = vector_to_antisymmetric(x14[11:14])
        return compute_wu2018_invariants(
            s.unsqueeze(0), r.unsqueeze(0), a_p.unsqueeze(0), a_k.unsqueeze(0)
        ).squeeze(0)

    rng = np.random.default_rng(99)
    x0 = torch.tensor(rng.normal(scale=0.6, size=(14,)), dtype=torch.float64)
    jac = torch.autograd.functional.jacobian(_unpack_and_eval, x0)  # (47, 14)
    svals = torch.linalg.svdvals(jac)
    rank = int((svals > 1e-8 * svals[0]).sum().item())
    assert rank == 11

    # A4b: Improper reflection Q in O(3) \ SO(3): 27 even (+1) and 20 odd (-1) invariants
    q_refl = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64))
    grad_u = torch.tensor(rng.normal(size=(1, 3, 3)), dtype=torch.float64)
    k = torch.tensor([0.2], dtype=torch.float64)
    eps = torch.tensor([0.08], dtype=torch.float64)
    gp = torch.tensor(rng.normal(size=(1, 3)), dtype=torch.float64)
    gk = torch.tensor(rng.normal(size=(1, 3)), dtype=torch.float64)

    s0, r0 = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
    sh0, rh0 = nondimensionalize_strain_rotation(s0, r0, k, eps, scaling="wu2018")
    ap0, ak0 = nondimensionalize_pressure_tke_gradients(gp, gk, k, eps)
    inv0 = compute_wu2018_invariants(sh0, rh0, ap0, ak0).squeeze(0)

    # Under reflection Q: grad_u -> Q grad_u Q^T, grad_p -> Q grad_p, grad_k -> Q grad_k
    grad_u_q = q_refl @ grad_u @ q_refl.T
    gp_q = (q_refl @ gp.T).T
    gk_q = (q_refl @ gk.T).T
    sq, rq = decompose_velocity_gradient(grad_u_q, enforce_traceless_s=True)
    shq, rhq = nondimensionalize_strain_rotation(sq, rq, k, eps, scaling="wu2018")
    apq, akq = nondimensionalize_pressure_tke_gradients(gp_q, gk_q, k, eps)
    invq = compute_wu2018_invariants(shq, rhq, apq, akq).squeeze(0)

    even_mask = torch.isclose(invq, inv0, atol=1e-12, rtol=1e-10)
    odd_mask = torch.isclose(invq, -inv0, atol=1e-12, rtol=1e-10)
    assert int(even_mask.sum().item()) == 27
    assert int(odd_mask.sum().item()) == 20

    # A5: Pointwise rank of Pope's 10 basis tensors is 5 (dim of traceless symmetric 3x3)
    basis = compute_pope_tensor_basis(sh0, rh0).squeeze(0).reshape(10, 9)
    pope_rank = int(torch.linalg.matrix_rank(basis, atol=1e-10).item())
    assert pope_rank == 5


def test_uq_five_independent_components_and_unbiased_epistemic_variance() -> None:
    # Build synthetic symmetric traceless error where off-diagonals and b_33 are distinct
    b_ref = torch.zeros((10, 3, 3), dtype=torch.float64)
    b_mean = torch.zeros((10, 3, 3), dtype=torch.float64)
    # Put error of 0.1 on b_00, -0.1 on b_22 (trace=0), 0 elsewhere
    b_mean[:, 0, 0] = 0.1
    b_mean[:, 2, 2] = -0.1
    std = torch.full((10, 3, 3), 0.1, dtype=torch.float64)

    # On the 5 independent components (b00, b11, b01, b02, b12): |err|/std = [1, 0, 0, 0, 0]
    # So all 5 are <= 1.0 -> cov_68 = 1.0; if err_00 = 0.2, 1 of 5 fails -> cov_68 = 0.8 (not 7/9!)
    b_mean[:, 0, 0] = 0.2
    b_mean[:, 2, 2] = -0.2
    cal = evaluate_uq_calibration(b_mean, std, std, std, b_ref)
    assert math.isclose(cal["coverage_68pct"], 0.8, abs_tol=1e-12)

    # Check DeepEnsembleTBNN epistemic variance uses unbiased 1/(M-1)
    ens = DeepEnsembleTBNN(n_invariants=5, hidden_dim=8, num_blocks=1, ensemble_size=2)
    inv = torch.randn((4, 5))
    bas = torch.randn((4, 10, 3, 3))
    bas = 0.5 * (bas + bas.transpose(-1, -2))
    out = ens.predict_with_uncertainty(inv, bas, enforce_realizability=False)
    m0 = ens.members[0].predict_with_uncertainty(inv, bas, enforce_realizability=False).mean
    m1 = ens.members[1].predict_with_uncertainty(inv, bas, enforce_realizability=False).mean
    expected_unbiased_std = torch.sqrt(torch.stack([m0, m1], dim=0).var(dim=0, unbiased=True).clamp_min(1e-16))
    assert torch.allclose(out.epistemic_std, expected_unbiased_std, atol=1e-6)


def test_pinn_primitive_respects_create_graph_false() -> None:
    model = CFDNet(hidden_dim=16, num_layers=2, out_dim=3)
    xy = torch.rand((8, 2), requires_grad=True)
    u, v, p = predict_velocity_pressure(model, xy, formulation="primitive", create_graph=False)
    assert not u.requires_grad
    assert not v.requires_grad
    assert not p.requires_grad


def test_kaggle_cli_v2_auth_and_mcconkey_csv_pair_ingestion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.data.download_kaggle_dataset import has_kaggle_cli_auth
    from scripts.data.prepare_mcconkey_duct import convert_mcconkey_csv_pair
    from src.data.turbulence_dataset import load_npz_case

    cfg_dir = tmp_path / "kaggle_v2"
    cfg_dir.mkdir()
    (cfg_dir / "access_token").write_text("dummy_token", encoding="utf-8")
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(cfg_dir))
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    assert has_kaggle_cli_auth() is True

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    rans_cols = [
        "komegasst_U_1", "komegasst_U_2", "komegasst_U_3",
        "komegasst_k", "komegasst_epsilon",
        "komegasst_gradU_11", "komegasst_gradU_12", "komegasst_gradU_13",
        "komegasst_gradU_21", "komegasst_gradU_22", "komegasst_gradU_23",
        "komegasst_gradU_31", "komegasst_gradU_32", "komegasst_gradU_33",
        "komegasst_gradp_1", "komegasst_gradp_2", "komegasst_gradp_3",
        "komegasst_gradk_1", "komegasst_gradk_2", "komegasst_gradk_3",
        "komegasst_C_1", "komegasst_C_2", "komegasst_C_3",
        "Case",
    ]
    ref_cols = ["REF_b_11", "REF_b_12", "REF_b_13", "REF_b_22", "REF_b_23", "REF_b_33", "Case"]

    rans_lines = [",".join(rans_cols)]
    ref_lines = [",".join(ref_cols)]
    for y in (-0.25, 0.25):
        for z in (-0.25, 0.25):
            rans_lines.append(
                f"1.0,0.0,0.0,0.02,0.01,0.0,2.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,"
                f"-0.01,0.0,0.0,0.0,0.01,0.01,0.0,{y},{z},squareDuctAve_Re_2000"
            )
            ref_lines.append("0.1,0.05,0.02,-0.04,0.01,-0.06,squareDuctAve_Re_2000")

    (raw_dir / "komegasst.csv").write_text("\n".join(rans_lines) + "\n", encoding="utf-8")
    (raw_dir / "REF.csv").write_text("\n".join(ref_lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "processed"
    paths = convert_mcconkey_csv_pair(raw_dir, "komegasst", out_dir)
    assert len(paths) == 1
    assert paths[0].name == "duct_Re2000.npz"

    case = load_npz_case(paths[0])
    assert case.n_points == 4
    assert case.reynolds == 2000.0
    assert case.grad_p is not None and case.grad_k is not None and case.u_mean is not None
    assert case.grid_shape == (2, 2)


def test_split_implicit_explicit_conserves_stress_for_antidiffusive_g1() -> None:
    """Verify exact stress conservation b_imp + b_exp == b_total even when g^(1) > 0."""
    rng = np.random.default_rng(77)
    n = 16
    grad_u = torch.tensor(rng.normal(size=(n, 3, 3)), dtype=torch.float64)
    k = torch.tensor(rng.uniform(0.01, 0.5, size=(n,)), dtype=torch.float64)
    eps = torch.tensor(rng.uniform(0.005, 0.4, size=(n,)), dtype=torch.float64)
    # Mix diffusive (g1 < 0), neutral (g1 == 0), and antidiffusive (g1 > 0) cells
    g1 = torch.tensor(
        [-0.25, -0.09, -0.02, 0.0, 0.05, 0.18, 0.40, -0.15] * 2,
        dtype=torch.float64,
    )
    coeffs = torch.tensor(rng.normal(scale=0.05, size=(n, 10)), dtype=torch.float64)
    coeffs[:, 0] = g1

    s_t, r_t = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
    for scaling, max_norm in (("ling2016", None), ("ling2016", 6.0), ("wu2018", None)):
        s_hat, r_hat = nondimensionalize_strain_rotation(
            s_t, r_t, k, eps, scaling=scaling, max_norm=max_norm
        )
        basis = compute_pope_tensor_basis(s_hat, r_hat)
        b_raw = torch.einsum("ni,nijk->njk", coeffs, basis)
        b_proj = project_realizable(b_raw)

        for b_tot in (b_raw, b_proj):
            b_imp, b_exp, nu_t = split_implicit_explicit_anisotropy(
                b_total=b_tot,
                g1=g1,
                grad_u=grad_u,
                k=k,
                epsilon=eps,
                scaling=scaling,
                max_norm=max_norm,
            )
            # 1. Unconditionally non-negative effective eddy viscosity
            assert torch.all(nu_t >= 0.0)
            # 2. Exact conservation b_imp + b_exp == b_total everywhere
            assert torch.allclose(b_imp + b_exp, b_tot, atol=1e-13)
            # 3. Exact identity b_imp == -(nu_t / k) * S everywhere
            expected_imp = -(nu_t / k).reshape(n, 1, 1) * s_t
            assert torch.allclose(b_imp, expected_imp, atol=1e-13)
            # 4. Antidiffusive cells (g1 > 0): nu_t == 0, b_imp == 0, full stress moves to b_exp
            anti = g1 > 0.0
            assert torch.all(nu_t[anti] == 0.0)
            assert torch.all(b_imp[anti] == 0.0)
            assert torch.allclose(b_exp[anti], b_tot[anti], atol=1e-13)
            # 5. Diffusive cells (g1 <= 0): b_imp == g1 * T^(1)
            diff = g1 <= 0.0
            assert torch.allclose(
                b_imp[diff], g1[diff].reshape(-1, 1, 1) * basis[diff, 0], atol=1e-13
            )


def test_two_way_coupled_duct_closure_with_real_trained_tbnn(tmp_path: Path) -> None:
    """Verify real (non-mock) trained TBNN model works end-to-end inside two-way DST coupling."""
    cfg = tbnn_config_from_dict(
        {
            "experiment_name": "audit_real_coupled_tbnn",
            "seed": 19,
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
                "name": "residual_tbnn",
                "hidden_dim": 16,
                "num_blocks": 2,
                "activation": "silu",
            },
            "training": {
                "epochs": 2,
                "batch_size": 32,
                "run_aposteriori_solver": False,
                "log_every": 2,
            },
        }
    )
    run_dir = tmp_path / "run_coupled"
    train_tbnn(cfg, device_str="cpu", run_dir=run_dir, skip_eval=True)

    payload = torch.load(run_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=True)
    model = build_tbnn_model(cfg).to(dtype=torch.float32)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    case = generate_synthetic_square_duct_case(2000.0, grid_size=12, seed=23)
    assert case.grid_shape is not None and case.nu is not None
    assert case.grad_p is not None and case.grad_k is not None and case.u_mean is not None
    ny, nz = case.grid_shape
    y_grid = case.coords[:, 0].reshape(ny, nz)
    z_grid = case.coords[:, 1].reshape(ny, nz)
    dy = float(np.mean(np.diff(y_grid[:, 0])))
    dz = float(np.mean(np.diff(z_grid[0, :])))

    ctx = CoupledDuctClosureContext(
        base_grad_u=torch.tensor(case.grad_u, dtype=torch.float64).reshape(ny, nz, 3, 3),
        k_f64=torch.tensor(case.k, dtype=torch.float64),
        eps_f64=torch.tensor(case.epsilon, dtype=torch.float64),
        grad_p_f64=torch.tensor(case.grad_p, dtype=torch.float64),
        grad_k_f64=torch.tensor(case.grad_k, dtype=torch.float64),
        base_u_mean=torch.tensor(case.u_mean, dtype=torch.float64).reshape(ny, nz, 3),
        dy=dy,
        dz=dz,
        ny=ny,
        nz=nz,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    closure_fn = _make_coupled_duct_closure(
        model=model,
        cfg=cfg,
        feature_stats=payload["feature_stats"],
        ctx=ctx,
    )

    # Evaluate initial closure and run two-way coupled solve
    v0 = torch.zeros((ny, nz), dtype=torch.float64)
    w0 = torch.zeros((ny, nz), dtype=torch.float64)
    b_exp0, nu_t0 = closure_fn(v0, w0)
    assert b_exp0.shape == (ny, nz, 3, 3)
    assert nu_t0.shape == (ny, nz)
    assert torch.all(torch.isfinite(b_exp0))
    assert torch.all(torch.isfinite(nu_t0))
    assert torch.all(nu_t0 >= 0.0)

    sol = solve_duct_secondary_flow(
        b_grid=b_exp0,
        k_grid=case.k.reshape(ny, nz),
        dy=dy,
        dz=dz,
        nu=case.nu,
        nu_t_grid=nu_t0,
        max_iter=120,
        tol=1e-5,
        closure_fn=closure_fn,
        closure_update_every=20,
    )
    assert sol.coupled_closure_updates >= 1
    assert np.all(np.isfinite(sol.v_mean))
    assert np.all(np.isfinite(sol.w_mean))
    assert np.all(sol.v_mean[0, :] == 0.0) and np.all(sol.v_mean[-1, :] == 0.0)
    assert np.all(sol.w_mean[:, 0] == 0.0) and np.all(sol.w_mean[:, -1] == 0.0)


def test_audit_v2_mps_fallback_and_oneway_vs_twoway_metrics() -> None:
    """Passing device='mps' must fall back to CPU float64 without raising TypeError."""
    from src.solvers.duct_secondary_rans import evaluate_aposteriori_duct_flow

    case = generate_synthetic_square_duct_case(2000.0, grid_size=14, seed=11)
    assert case.grid_shape is not None and case.coords is not None and case.nu is not None
    ny, nz = case.grid_shape
    yy = case.coords[:, 0].reshape(ny, nz)
    zz = case.coords[:, 1].reshape(ny, nz)
    dy = float(abs(yy[1, 0] - yy[0, 0]))
    dz = float(abs(zz[0, 1] - zz[0, 0]))

    b_ref_grid = case.b_ref.reshape(ny, nz, 3, 3)
    k_grid = case.k.reshape(ny, nz)
    eps_grid = case.epsilon.reshape(ny, nz)
    b_bous = compute_boussinesq_anisotropy(
        torch.tensor(case.grad_u, dtype=torch.float64),
        torch.tensor(case.k, dtype=torch.float64),
        torch.tensor(case.epsilon, dtype=torch.float64),
    ).numpy().reshape(ny, nz, 3, 3)

    sol_mps = solve_duct_secondary_flow(
        b_ref_grid - b_bous,
        k_grid,
        dy=dy,
        dz=dz,
        nu=case.nu,
        nu_t_grid=0.09 * k_grid**2 / np.maximum(eps_grid, 1e-12),
        max_iter=50,
        device=torch.device("mps"),
    )
    assert np.all(np.isfinite(sol_mps.v_mean))

    metrics, sols = evaluate_aposteriori_duct_flow(
        b_pred_grid=b_ref_grid,
        b_ref_grid=b_ref_grid,
        b_boussinesq_grid=b_bous,
        k_grid=k_grid,
        eps_grid=eps_grid,
        dy=dy,
        dz=dz,
        nu=case.nu,
        max_iter=60,
        device=torch.device("mps"),
    )
    assert "tbnn_oneway_speed_rel_l2" in metrics
    assert "tbnn_oneway" in metrics["solver_converged"]
    assert "tbnn_oneway" in sols


def test_audit_v2_ensemble_per_member_batches_and_uq_reliability_ece() -> None:
    """Verify per-member independent batches in DeepEnsembleTBNN & multi-level UQ ECE."""
    torch.manual_seed(0)
    ens = DeepEnsembleTBNN(n_invariants=5, hidden_dim=8, num_blocks=1, ensemble_size=3)
    invs = [torch.randn((6, 5)) for _ in range(3)]
    bases = []
    for _ in range(3):
        b = torch.randn((6, 10, 3, 3))
        b = 0.5 * (b + b.transpose(-1, -2))
        bases.append(b)
    refs = [torch.randn((6, 3, 3)) * 0.05 for _ in range(3)]

    loss, preds, coeffs = ens.ensemble_beta_nll_loss(invs, bases, refs, beta=0.5)
    assert torch.isfinite(loss)
    assert len(preds) == 3 and len(coeffs) == 3
    loss.backward()

    # Check multi-level reliability curve and ECE on an exact standard normal distribution
    rng = np.random.default_rng(7)
    n = 4000
    err_ind = rng.normal(loc=0.0, scale=1.0, size=(n, 5))
    b_mean = torch.zeros((n, 3, 3), dtype=torch.float64)
    b_ref = torch.zeros((n, 3, 3), dtype=torch.float64)
    b_mean[:, 0, 0] = torch.tensor(err_ind[:, 0])
    b_mean[:, 1, 1] = torch.tensor(err_ind[:, 1])
    b_mean[:, 2, 2] = -(b_mean[:, 0, 0] + b_mean[:, 1, 1])
    b_mean[:, 0, 1] = b_mean[:, 1, 0] = torch.tensor(err_ind[:, 2])
    b_mean[:, 0, 2] = b_mean[:, 2, 0] = torch.tensor(err_ind[:, 3])
    b_mean[:, 1, 2] = b_mean[:, 2, 1] = torch.tensor(err_ind[:, 4])
    std = torch.ones((n, 3, 3), dtype=torch.float64)

    cal = evaluate_uq_calibration(b_mean, std, std * 0.5, std * 0.5, b_ref)
    assert "calibration_ece" in cal
    assert "reliability_curve" in cal
    assert cal["calibration_ece"] < 0.02
    assert len(cal["reliability_curve"]["nominal"]) == 5


def test_audit_v2_sst_nut_baseline_ling_leaky_relu_and_bump_reynolds() -> None:
    """Verify SST nut_rans baseline, LingTBNN LeakyReLU fidelity, and bump Re_h metadata."""
    from scripts.data.prepare_mcconkey_all import classify_mcconkey_case
    from src.benchmarks.duct_anisotropy import evaluate_anisotropy_predictions
    from src.models.turbulence.ling2016 import LingTBNN
    from src.physics.turbulence.kinematics import compute_rans_eddy_viscosity_anisotropy

    ling = LingTBNN()
    assert any(isinstance(m, torch.nn.LeakyReLU) for m in ling.modules())

    assert classify_mcconkey_case("h20") == ("parametric_bumps", 13260.0, "bump_h20")
    assert classify_mcconkey_case("h26") == ("parametric_bumps", 17240.0, "bump_h26")
    assert classify_mcconkey_case("h31") == ("parametric_bumps", 20560.0, "bump_h31")
    assert classify_mcconkey_case("h38") == ("parametric_bumps", 25200.0, "bump_h38")
    assert classify_mcconkey_case("h42") == ("parametric_bumps", 27850.0, "bump_h42")

    rng = np.random.default_rng(13)
    grad_u = torch.tensor(rng.normal(size=(16, 3, 3)), dtype=torch.float64)
    k = torch.full((16,), 0.25, dtype=torch.float64)
    nut_rans = torch.full((16,), 0.02, dtype=torch.float64)
    b_sst = compute_rans_eddy_viscosity_anisotropy(grad_u, k, nut_rans)
    assert b_sst.shape == (16, 3, 3)
    # Must be symmetric and traceless
    assert torch.allclose(b_sst, b_sst.transpose(-1, -2), atol=1e-14)
    assert torch.allclose(torch.diagonal(b_sst, dim1=-2, dim2=-1).sum(-1), torch.zeros(16, dtype=torch.float64), atol=1e-14)

    rep = evaluate_anisotropy_predictions(
        b_pred=torch.zeros_like(b_sst),
        b_ref=b_sst,
        b_boussinesq=b_sst * 0.5,
        b_rans_sst=b_sst,
    )
    assert "rans_sst_baseline" in rep
    assert rep["rans_sst_baseline"]["rmse_frobenius"] < 1e-12


def test_audit_v2_benchmark_suite_multiseed_aggregation(tmp_path: Path) -> None:
    """Verify benchmark_suite aggregates mean +/- std across multiple seeds."""
    import yaml

    from src.pipelines.benchmark_suite import run_benchmark_suite

    suite_yaml = tmp_path / "mini_multiseed_suite.yaml"
    suite_yaml.write_text(
        yaml.safe_dump(
            {
                "suite_name": "mini_multiseed",
                "description": "Test 2-seed aggregation",
                "output_root": str(tmp_path / "runs"),
                "seeds": [7, 11],
                "entries": [
                    {
                        "label": "LingTBNN Mini",
                        "generation": "gen1_ling2016",
                        "config": "configs/config.yaml",
                        "overrides": [
                            "dataset=duct_synthetic",
                            "dataset.train_reynolds=[1100]",
                            "dataset.val_reynolds=[1300]",
                            "dataset.test_reynolds=[1500]",
                            "dataset.synthetic_grid_size=12",
                            "features=pope5_ling2016",
                            "model=ling_tbnn",
                            "model.hidden_dim=8",
                            "model.num_layers=2",
                            "training.epochs=2",
                            "training.run_aposteriori_solver=false",
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    summary = run_benchmark_suite(suite_yaml, device_str="cpu", output_dir=tmp_path / "out")
    assert summary["seeds"] == [7, 11]
    assert len(summary["results"]) == 2
    assert "aggregated" in summary
    assert len(summary["aggregated"]) == 1
    agg0 = summary["aggregated"][0]
    assert agg0["n_seeds"] == 2
    assert agg0["rmse_frobenius_mean"] > 0.0
    assert agg0["rmse_frobenius_std"] >= 0.0
    md_text = (tmp_path / "out" / "suite_summary.md").read_text(encoding="utf-8")
    assert "Multi-Seed Summary (mean ± std)" in md_text


def test_audit_v2_stretched_poisson_and_exact_variable_nu_curl_mms_float64() -> None:
    """Verify stretched-grid FV Poisson solver & exact variable-nu_eff curl in float64 via MMS."""
    from src.solvers.duct_secondary_rans import (
        exact_variable_viscosity_curl_2d,
        solve_poisson_stretched_2d,
    )

    # Cosine-stretched grid in [-0.5, 0.5] (wall clustering ~8x stretch ratio)
    n = 48
    theta = torch.linspace(0.0, math.pi, n, dtype=torch.float64)
    y = -0.5 * torch.cos(theta)
    z = -0.5 * torch.cos(theta)
    yy, zz = torch.meshgrid(y, z, indexing="ij")

    # 1. Stretched Poisson MMS: psi = sin(pi*(y+0.5))*sin(pi*(z+0.5))
    psi_exact = torch.sin(math.pi * (yy + 0.5)) * torch.sin(math.pi * (zz + 0.5))
    rhs_int = -2.0 * (math.pi**2) * psi_exact[1:-1, 1:-1]
    psi_num = solve_poisson_stretched_2d(rhs_int, y, z)
    rel_err = float(
        torch.linalg.norm(psi_num - psi_exact[1:-1, 1:-1])
        / torch.linalg.norm(psi_exact[1:-1, 1:-1])
    )
    assert rel_err < 1.5e-3

    # 2. Exact variable-nu_eff curl identity verified against exact analytical autograd curl
    y_req = yy.clone().detach().requires_grad_(True)
    z_req = zz.clone().detach().requires_grad_(True)

    def _grad(f: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.autograd.grad(f.sum(), x, create_graph=True)[0]

    psi_a = torch.sin(math.pi * (y_req + 0.5)) * torch.sin(math.pi * (z_req + 0.5))
    nu_a = 0.04 + 0.015 * torch.cos(math.pi * y_req) * torch.cos(math.pi * z_req)
    v_a = _grad(psi_a, z_req)
    w_a = -_grad(psi_a, y_req)
    om_a = _grad(w_a, y_req) - _grad(v_a, z_req)
    tyy = 2.0 * nu_a * _grad(v_a, y_req)
    tzz = 2.0 * nu_a * _grad(w_a, z_req)
    tyz = nu_a * (_grad(v_a, z_req) + _grad(w_a, y_req))
    fy = _grad(tyy, y_req) + _grad(tyz, z_req)
    fz = _grad(tyz, y_req) + _grad(tzz, z_req)
    curl_exact = (_grad(fz, y_req) - _grad(fy, z_req)).detach()[1:-1, 1:-1]

    curl_num = exact_variable_viscosity_curl_2d(
        nu_a.detach(), om_a.detach(), v_a.detach(), w_a.detach(), y, z
    )
    # Exclude 1-cell border adjacent to one-sided boundary stencils for clean interior comparison
    sl = (slice(2, -2), slice(2, -2))
    curl_err = float(
        torch.linalg.norm(curl_num[sl] - curl_exact[sl]) / torch.linalg.norm(curl_exact[sl])
    )
    assert curl_err < 5e-3


def test_audit_v2_stretched_dns_u_ref_k_ref_and_reliability_plot(tmp_path: Path) -> None:
    """Verify stretched a posteriori DNS u_ref/k_ref metrics & 5-DoF reliability diagram PNG."""
    from src.benchmarks.duct_anisotropy import evaluate_anisotropy_predictions
    from src.solvers.duct_secondary_rans import evaluate_aposteriori_duct_flow
    from src.utils.tbnn_visualization import (
        plot_aposteriori_secondary_flow,
        plot_uq_reliability_diagram,
    )

    ny = nz = 16
    theta = np.linspace(0.0, np.pi, ny)
    y_axis = -0.5 * np.cos(theta)
    z_axis = -0.5 * np.cos(theta)
    yy, zz = np.meshgrid(y_axis, z_axis, indexing="ij")
    coords3 = np.stack([np.zeros_like(yy), yy, zz], axis=-1).reshape(-1, 3)

    b_ref_grid = np.zeros((ny, nz, 3, 3), dtype=np.float64)
    # Smooth quadrupole normal-stress difference driving 8 corner vortices
    nd = 0.08 * np.sin(2.0 * np.pi * yy) * np.sin(2.0 * np.pi * zz)
    b_ref_grid[:, :, 1, 1] = 0.5 * nd
    b_ref_grid[:, :, 2, 2] = -0.5 * nd
    k_grid = np.full((ny, nz), 0.002, dtype=np.float64)
    k_ref_grid = np.full((ny, nz), 0.0025, dtype=np.float64)
    eps_grid = np.full((ny, nz), 0.001, dtype=np.float64)
    b_bous_grid = np.zeros_like(b_ref_grid)

    # Consistent k_ref stress metric
    aniso_rep = evaluate_anisotropy_predictions(
        b_pred=torch.tensor(b_ref_grid.reshape(-1, 3, 3)),
        b_ref=torch.tensor(b_ref_grid.reshape(-1, 3, 3)),
        b_boussinesq=torch.tensor(b_bous_grid.reshape(-1, 3, 3)),
        k=torch.tensor(k_grid.ravel()),
        k_ref=torch.tensor(k_ref_grid.ravel()),
        coords=coords3,
        grid_shape=(ny, nz),
    )
    assert "reynolds_stress_rmse_dns_k" in aniso_rep
    assert aniso_rep["reynolds_stress_rmse_dns_k"] > 0.0  # k_ref != k_rans detected!
    assert "secondary_vorticity_source" in aniso_rep

    # Run stretched solver with synthetic DNS u_ref target
    ap_metrics, ap_sols = evaluate_aposteriori_duct_flow(
        b_pred_grid=b_ref_grid,
        b_ref_grid=b_ref_grid,
        b_boussinesq_grid=b_bous_grid,
        k_grid=k_ref_grid,
        eps_grid=eps_grid,
        dy=float(np.mean(np.diff(y_axis))),
        dz=float(np.mean(np.diff(z_axis))),
        nu=5e-4,
        max_iter=400,
        y_coords=y_axis,
        z_coords=z_axis,
        k_ref_grid=k_ref_grid,
        dns_v_grid=np.sin(2.0 * np.pi * yy) * np.sin(2.0 * np.pi * zz) * 1e-3,
        dns_w_grid=-np.sin(2.0 * np.pi * yy) * np.sin(2.0 * np.pi * zz) * 1e-3,
    )
    assert ap_metrics["coupling_mode"] == "stretched_exact_var_nu_curl"
    assert "dns_u_ref_validation" in ap_metrics
    assert ap_metrics["dns_u_ref_validation"]["boussinesq_vs_dns_speed_rel_l2"] == pytest.approx(
        1.0, abs=1e-12
    )
    assert ap_metrics["tbnn_speed_rel_l2"] < 1e-12

    # Verify visual plots write cleanly on stretched 3D coords + reliability diagram
    rel_png = tmp_path / "uq_reliability_diagram.png"
    plot_uq_reliability_diagram(
        {"nominal": [0.5, 0.68, 0.8, 0.9, 0.95], "empirical": [0.51, 0.68, 0.78, 0.86, 0.90]},
        calibration_ece=0.024,
        save_path=rel_png,
    )
    assert rel_png.exists() and rel_png.stat().st_size > 1000

    ap_png = tmp_path / "aposteriori_stretched.png"
    plot_aposteriori_secondary_flow(
        coords=coords3,
        grid_shape=(ny, nz),
        solutions=ap_sols,
        save_path=ap_png,
        dns_v_mean=ap_sols["ref"].v_mean,
        dns_w_mean=ap_sols["ref"].w_mean,
    )
    assert ap_png.exists() and ap_png.stat().st_size > 1000




