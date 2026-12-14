"""End-to-end smoke test covering training, checkpointing, evaluation CLI, and exports."""

from __future__ import annotations

import json
from pathlib import Path

import run as unified_runner
from src.pipelines.pinn_config import config_from_dict
from src.pipelines.pinn_runner import train_pinn as train


def test_end_to_end_train_and_eval_smoke(tmp_path: Path) -> None:
    cfg = config_from_dict(
        {
            "experiment_name": "smoke_cavity",
            "seed": 42,
            "physics": {"reynolds": 100.0, "formulation": "primitive"},
            "sampling": {
                "method": "sobol",
                "n_collocation": 64,
                "n_boundary_per_edge": 16,
            },
            "model": {
                "architecture": "modified_mlp",
                "hidden_dim": 16,
                "num_layers": 3,
                "activation": "tanh",
            },
            "training": {
                "log_every": 2,
                "adam": {"epochs": 4, "lr": 1e-3, "scheduler": "cosine"},
                "lbfgs": {"enabled": True, "max_iter": 3},
            },
            "evaluation": {
                "grid_size": 21,
                "export_vtk": True,
                "run_ghia_benchmark": True,
            },
        }
    )

    run_dir = tmp_path / "run"
    out_dir, metrics = train(cfg, device_str="cpu", run_dir=run_dir, skip_eval=False)

    assert out_dir == run_dir
    assert metrics is not None
    assert "ghia_1982" in metrics
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "metadata.json").exists()
    assert (run_dir / "history.json").exists()
    assert (run_dir / "history.csv").exists()
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "fields.npz").exists()
    assert (run_dir / "fields.vtk").exists()
    assert (run_dir / "checkpoints" / "best.pt").exists()
    assert (run_dir / "checkpoints" / "last.pt").exists()
    assert (run_dir / "figures" / "cfd_dashboard.png").exists()
    assert (run_dir / "figures" / "ghia_comparison.png").exists()
    assert (run_dir / "figures" / "training_history.png").exists()

    # Re-evaluate standalone via unified run.py --method pinn --checkpoint CLI into a separate folder
    eval_out = tmp_path / "eval_standalone"
    unified_runner.main(
        [
            "--method",
            "pinn",
            "--checkpoint",
            str(run_dir / "checkpoints" / "best.pt"),
            "--output-dir",
            str(eval_out),
            "--grid-size",
            "17",
            "--device",
            "cpu",
        ]
    )

    eval_metrics = json.loads((eval_out / "metrics.json").read_text(encoding="utf-8"))
    assert eval_metrics["grid_size"] == 17
    assert (eval_out / "figures" / "cfd_dashboard.png").exists()
