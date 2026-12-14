"""Tests for TBNN registries, dataset loaders, decomposition, and end-to-end training CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import run as unified_runner
from eval_tbnn import main as eval_tbnn_main
from src.core.registry import METHOD_REGISTRY, MODEL_REGISTRY
from src.data.turbulence_dataset import generate_synthetic_square_duct_case, load_npz_case
from src.models.tbnn import LingTBNN, ResidualTBNN
from src.physics.turbulence.kinematics import (
    decompose_velocity_gradient,
    nondimensionalize_strain_rotation,
)
from src.physics.turbulence.pope_basis import (
    compute_pope_invariants,
    compute_pope_tensor_basis,
)
from src.tbnn_config import tbnn_config_from_dict
from src.tbnn_pipeline import train_tbnn


def test_registries_expose_pinn_and_tbnn() -> None:
    assert "pinn" in METHOD_REGISTRY
    assert "tbnn" in METHOD_REGISTRY
    assert "boussinesq" in MODEL_REGISTRY
    assert "ling_tbnn" in MODEL_REGISTRY
    assert "residual_tbnn" in MODEL_REGISTRY


def test_predict_decomposed_matches_full_forward() -> None:
    case = generate_synthetic_square_duct_case(2000.0, grid_size=12, seed=0)
    grad_t = torch.tensor(case.grad_u, dtype=torch.float32)
    k_t = torch.tensor(case.k, dtype=torch.float32)
    eps_t = torch.tensor(case.epsilon, dtype=torch.float32)
    s, r = decompose_velocity_gradient(grad_t, enforce_traceless_s=True)
    s_hat, r_hat = nondimensionalize_strain_rotation(s, r, k_t, eps_t)
    inv = compute_pope_invariants(s_hat, r_hat)
    basis = compute_pope_tensor_basis(s_hat, r_hat)

    for model in (LingTBNN(hidden_dim=16, num_layers=2), ResidualTBNN(hidden_dim=16, num_blocks=2)):
        model.eval()
        b_full = model(inv, basis)
        b_lin, b_nonlin, coeffs = model.predict_decomposed(inv, basis)
        assert coeffs.shape == (case.n_points, 10)
        assert torch.allclose(b_lin + b_nonlin, b_full, atol=1e-6)


def test_load_npz_case_roundtrip_with_openfoam_transpose(tmp_path: Path) -> None:
    case = generate_synthetic_square_duct_case(2500.0, grid_size=12, seed=1)
    npz_path = tmp_path / "duct_2500.npz"
    np.savez(
        npz_path,
        grad_u=np.swapaxes(case.grad_u, -1, -2),  # store in OpenFOAM transposed layout
        k=case.k,
        epsilon=case.epsilon,
        b_ref=case.b_ref,
        coords=case.coords,
        grid_shape=np.array(case.grid_shape),
        reynolds=np.array(case.reynolds),
    )

    loaded = load_npz_case(npz_path, openfoam_grad=True)
    assert loaded.reynolds == 2500.0
    assert loaded.grid_shape == (12, 12)
    assert np.allclose(loaded.grad_u, case.grad_u)
    assert np.allclose(loaded.b_ref, case.b_ref)


@pytest.mark.parametrize("model_name", ["ling_tbnn", "residual_tbnn"])
def test_tbnn_end_to_end_smoke(tmp_path: Path, model_name: str) -> None:
    cfg = tbnn_config_from_dict(
        {
            "experiment_name": f"smoke_{model_name}",
            "seed": 42,
            "dataset": {
                "source": "synthetic_duct",
                "train_reynolds": [1800.0, 3500.0],
                "val_reynolds": [2500.0],
                "test_reynolds": [2000.0],
                "synthetic_grid_size": 14,
            },
            "features": {"scaling": "ling2016", "invariant_norm": "rational"},
            "model": {
                "name": model_name,
                "hidden_dim": 16,
                "num_layers": 3,
                "num_blocks": 2,
                "activation": "tanh",
            },
            "training": {
                "epochs": 4,
                "batch_size": 64,
                "lr": 2e-3,
                "lambda_realizability": 0.5,
                "log_every": 2,
            },
        }
    )

    run_dir = tmp_path / model_name
    out_dir, metrics = train_tbnn(cfg, device_str="cpu", run_dir=run_dir, skip_eval=False)

    assert out_dir == run_dir
    assert metrics is not None
    assert "overall_test" in metrics
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "metadata.json").exists()
    assert (run_dir / "feature_stats.json").exists()
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "predictions.npz").exists()
    assert (run_dir / "checkpoints" / "best.pt").exists()
    assert (run_dir / "figures" / "barycentric_map.png").exists()
    assert (run_dir / "figures" / "anisotropy_parity.png").exists()
    assert (run_dir / "figures" / "training_history.png").exists()

    # Re-evaluate standalone via eval_tbnn.py CLI
    eval_dir = tmp_path / f"{model_name}_eval"
    eval_tbnn_main(
        [
            "--checkpoint",
            str(run_dir / "checkpoints" / "best.pt"),
            "--output-dir",
            str(eval_dir),
            "--device",
            "cpu",
        ]
    )
    eval_metrics = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
    assert eval_metrics["model"] == model_name
    assert eval_metrics["overall_test"]["realizability_violation_rate"] == 0.0


def test_unified_runner_list_methods(capsys: pytest.CaptureFixture[str]) -> None:
    unified_runner.main(["--list-methods"])
    captured = capsys.readouterr().out
    assert "pinn" in captured
    assert "tbnn" in captured
    assert "ling_tbnn" in captured


def test_preload_policy_and_val_epoch_parity() -> None:
    """Verify VRAM preload guard (CPU-safe) and exact parity of _evaluate_val_epoch."""
    from src.models.turbulence import LingTBNN
    from src.physics.turbulence.realizability import realizability_violation_rate
    from src.pipelines.tbnn_runner import (
        _evaluate_val_epoch,
        _predict_dataset,
        _should_preload_to_device,
    )

    dummy = (torch.zeros((32, 5)), torch.zeros((32, 10, 3, 3)))
    assert _should_preload_to_device(dummy, torch.device("cpu"), override=None) is False
    assert _should_preload_to_device(dummy, torch.device("cpu"), override=True) is False
    assert _should_preload_to_device(dummy, torch.device("cuda"), override=False) is False
    assert _should_preload_to_device(dummy, torch.device("cuda"), override=True) is True

    torch.manual_seed(7)
    model = LingTBNN(n_invariants=5, n_basis=10, hidden_dim=16, num_layers=2).double()
    inv = torch.randn((128, 5), dtype=torch.float64)
    bas = torch.randn((128, 10, 3, 3), dtype=torch.float64)
    bas = 0.5 * (bas + bas.transpose(-1, -2))
    b_ref = torch.randn((128, 3, 3), dtype=torch.float64)
    k = torch.ones((128,), dtype=torch.float64)
    ds = torch.utils.data.TensorDataset(inv, bas, b_ref, k)

    ref_out = _predict_dataset(model, ds, device=torch.device("cpu"), enforce_realizability=False)
    ref_mse = float(torch.mean((ref_out["b_pred"] - ref_out["b_ref"]) ** 2).item())
    ref_viol = realizability_violation_rate(ref_out["b_pred"])

    fast_mse, fast_viol = _evaluate_val_epoch(
        model, inv, bas, b_ref, device=torch.device("cpu"), batch_size=32
    )
    assert abs(fast_mse - ref_mse) < 1e-12
    assert abs(fast_viol - ref_viol) < 1e-12
