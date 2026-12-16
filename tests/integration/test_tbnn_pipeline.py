"""Tests for TBNN registries, dataset loaders, decomposition, and end-to-end training CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import run as unified_runner
from src.core.registry import METHOD_REGISTRY, MODEL_REGISTRY
from src.data.turbulence_dataset import generate_synthetic_square_duct_case, load_npz_case
from src.models.turbulence import LingTBNN, ResidualTBNN
from src.physics.turbulence.kinematics import (
    decompose_velocity_gradient,
    nondimensionalize_strain_rotation,
)
from src.physics.turbulence.pope_basis import (
    compute_pope_invariants,
    compute_pope_tensor_basis,
)
from src.pipelines.tbnn_config import tbnn_config_from_dict
from src.pipelines.tbnn_runner import train_tbnn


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
    assert (run_dir / "hardware_telemetry.json").exists()
    assert (run_dir / "feature_stats.json").exists()
    tel = json.loads((run_dir / "hardware_telemetry.json").read_text(encoding="utf-8"))
    for key in (
        "device",
        "dtype",
        "wall_time_s",
        "ms_per_epoch",
        "peak_vram_mb",
        "reserved_vram_mb",
        "peak_cpu_alloc_mb",
        "cpu_rss_delta_mb",
    ):
        assert key in tel
    assert tel["wall_time_s"] >= 0.0
    assert tel["ms_per_epoch"] > 0.0
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "predictions.npz").exists()
    assert (run_dir / "checkpoints" / "best.pt").exists()
    assert (run_dir / "figures" / "barycentric_map.png").exists()
    assert (run_dir / "figures" / "anisotropy_parity.png").exists()
    assert (run_dir / "figures" / "training_history.png").exists()

    # Re-evaluate standalone via unified run.py --method tbnn --checkpoint CLI
    eval_dir = tmp_path / f"{model_name}_eval"
    unified_runner.main(
        [
            "--method",
            "tbnn",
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for VRAM budget test")
def test_tbnn_cuda_vram_budget(tmp_path: Path, cuda_vram_guard) -> None:
    """Block CUDA VRAM regressions and cross-run memory leaks across sequential train_tbnn runs."""
    cfg = tbnn_config_from_dict(
        {
            "experiment_name": "cuda_vram_budget_duct",
            "seed": 42,
            "dataset": {
                "source": "synthetic_duct",
                "train_reynolds": [1800.0, 2600.0, 3500.0],
                "val_reynolds": [2200.0],
                "test_reynolds": [2000.0],
                "synthetic_grid_size": 48,
            },
            "features": {"scaling": "wu2018", "invariant_set": "wu47", "invariant_norm": "rational"},
            "model": {
                "name": "ensemble_tbnn",
                "hidden_dim": 64,
                "num_blocks": 3,
                "activation": "silu",
                "ensemble_size": 5,
            },
            "training": {
                "epochs": 6,
                "batch_size": 512,
                "lr": 1e-3,
                "lambda_realizability": 0.5,
                "log_every": 6,
                "preload_to_device": True,
                "run_aposteriori_solver": False,
            },
        }
    )

    cuda_vram_guard.reset_peak()
    run_1_dir, _ = train_tbnn(cfg, device_str="cuda", run_dir=tmp_path / "run_1", skip_eval=False)
    r1 = cuda_vram_guard.snapshot("round_1")
    meta_1 = json.loads((run_1_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta_1["cuda_graph"] is True

    cuda_vram_guard.reset_peak()
    run_2_dir, _ = train_tbnn(cfg, device_str="cuda", run_dir=tmp_path / "run_2", skip_eval=False)
    r2 = cuda_vram_guard.snapshot("round_2")
    meta_2 = json.loads((run_2_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta_2["cuda_graph"] is True

    print("\n" + cuda_vram_guard.format_summary("test_tbnn_cuda_vram_budget"))

    # (a) Safe VRAM budget ceiling (<= 512 MiB allocated for 48x48 duct TBNN ensemble; catches
    #     both tensor retention and CUDA cuSOLVER eigvalsh workspace regressions > 680 MiB)
    max_peak_alloc_mib = max(r1.peak_allocated_mib, r2.peak_allocated_mib)
    assert max_peak_alloc_mib <= 512.0, (
        f"Peak CUDA allocated VRAM exceeded 512 MiB budget: {max_peak_alloc_mib:.2f} MiB"
    )

    # (b) Zero leak between round 1 and round 2: allocated memory returns near 0 and does not grow
    assert r1.allocated_mib <= 16.0, f"Residual allocated VRAM after round 1: {r1.allocated_mib:.2f} MiB"
    assert r2.allocated_mib <= 16.0, f"Residual allocated VRAM after round 2: {r2.allocated_mib:.2f} MiB"
    assert (r2.allocated_mib - r1.allocated_mib) <= 1.0, (
        f"Cumulative VRAM leak detected across rounds: "
        f"r1={r1.allocated_mib:.2f} MiB -> r2={r2.allocated_mib:.2f} MiB"
    )
    assert (r2.peak_allocated_mib - r1.peak_allocated_mib) <= 32.0, (
        f"Peak allocated VRAM grew across sequential runs: "
        f"r1={r1.peak_allocated_mib:.2f} MiB -> r2={r2.peak_allocated_mib:.2f} MiB"
    )


def test_tbnn_cpu_memory_stability_multi_epoch(tmp_path: Path) -> None:
    """Verify multi-epoch CPU TBNN training shows no autograd retention or anomalous RAM growth."""
    cfg = tbnn_config_from_dict(
        {
            "experiment_name": "cpu_mem_stability_duct",
            "seed": 11,
            "dataset": {
                "source": "synthetic_duct",
                "train_reynolds": [1800.0, 2600.0],
                "val_reynolds": [2200.0],
                "test_reynolds": [2000.0],
                "synthetic_grid_size": 20,
            },
            "features": {"scaling": "wu2018", "invariant_set": "pope5", "invariant_norm": "rational"},
            "model": {
                "name": "residual_tbnn",
                "hidden_dim": 32,
                "num_blocks": 2,
                "activation": "silu",
            },
            "training": {
                "epochs": 12,
                "batch_size": 128,
                "lr": 1e-3,
                "lambda_realizability": 0.25,
                "log_every": 12,
                "run_aposteriori_solver": False,
            },
        }
    )

    run_dir = tmp_path / "cpu_stability"
    train_tbnn(cfg, device_str="cpu", run_dir=run_dir, skip_eval=True)
    tel_path = run_dir / "hardware_telemetry.json"
    assert tel_path.exists()
    tel = json.loads(tel_path.read_text(encoding="utf-8"))

    assert tel["device"] == "cpu"
    assert tel["epochs_recorded"] == 12
    assert tel["ms_per_epoch"] is not None and tel["ms_per_epoch"] > 0.0
    assert tel["peak_vram_mb"] == 0.0
    assert tel["peak_cpu_alloc_mb"] < 128.0
    assert tel["cpu_rss_monotonic_growth"] is False

    # Check Python traced allocation stays bounded between early and late epochs (no graph leak)
    samples = tel["epoch_samples"]
    assert len(samples) == 12
    allocs = [float(s["cpu_alloc_mb"]) for s in samples if s.get("cpu_alloc_mb") is not None]
    if len(allocs) >= 6:
        early_max = max(allocs[:4])
        late_max = max(allocs[-4:])
        assert (late_max - early_max) < 16.0, (
            f"Unexpected Python memory growth across epochs: early={early_max:.2f} MiB, "
            f"late={late_max:.2f} MiB"
        )
    if tel["rss_slope_mb_per_epoch"] is not None:
        assert tel["rss_slope_mb_per_epoch"] < 2.0, (
            f"Anomalous CPU RSS slope: {tel['rss_slope_mb_per_epoch']:.3f} MiB/epoch"
        )


def test_tbnn_split_cache_reuses_features_with_exact_parity(tmp_path: Path) -> None:
    """Verify split_cache reuses prepared features across runs with bit-identical results."""
    cfg = tbnn_config_from_dict(
        {
            "experiment_name": "split_cache_parity",
            "seed": 17,
            "deterministic": True,
            "dataset": {
                "source": "synthetic_duct",
                "train_reynolds": [1800.0, 2600.0],
                "val_reynolds": [2200.0],
                "test_reynolds": [2000.0],
                "synthetic_grid_size": 16,
            },
            "features": {
                "scaling": "wu2018",
                "invariant_set": "pope5",
                "invariant_norm": "rational",
            },
            "model": {
                "name": "ling_tbnn",
                "hidden_dim": 16,
                "num_layers": 2,
            },
            "training": {
                "epochs": 4,
                "batch_size": 128,
                "lr": 1e-3,
                "log_every": 4,
                "run_aposteriori_solver": False,
            },
        }
    )

    cache: dict[str, object] = {}
    _, m1 = train_tbnn(cfg, device_str="cpu", run_dir=tmp_path / "c1", split_cache=cache)
    assert "cases" in cache and "features" in cache
    cached_train_ds = cache["features"][0]  # type: ignore[index]

    _, m2 = train_tbnn(cfg, device_str="cpu", run_dir=tmp_path / "c2", split_cache=cache)
    assert cache["features"][0] is cached_train_ds  # type: ignore[index]
    assert m1 is not None and m2 is not None
    assert m1["overall_test"]["rmse_frobenius"] == pytest.approx(
        m2["overall_test"]["rmse_frobenius"], abs=1e-12
    )
