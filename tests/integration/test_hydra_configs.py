"""Tests for Hydra + OmegaConf config composition, CLI overrides, and multirun sweeps."""

from __future__ import annotations

from pathlib import Path

from src.pipelines.hydra_utils import compose_hydra_config, expand_multirun_overrides
from src.pipelines.pinn_config import load_config
from src.pipelines.tbnn_config import load_tbnn_config, tbnn_config_from_dict


def test_hydra_root_composition_and_cross_group_mixing() -> None:
    """Verify arbitrary Hydra combinations of dataset x features x model x training."""
    raw = compose_hydra_config(
        "config",
        overrides=[
            "dataset=mcconkey_duct",
            "features=wu2018_wu47",
            "model=residual_tbnn",
            "training=tbnn_mcconkey_dns",
            "training.epochs=50",
            "training.lr=5e-4",
            "seed=77",
        ],
    )
    cfg = tbnn_config_from_dict(raw)
    assert cfg.experiment_name == "tbnn_residual_tbnn_npz"
    assert cfg.dataset.source == "npz"
    assert len(cfg.dataset.train_files) == 5
    assert cfg.features.invariant_set == "wu47"
    assert cfg.model.name == "residual_tbnn"
    assert cfg.model.n_invariants == 47  # auto-inferred from features.invariant_set
    assert cfg.training.epochs == 50
    assert cfg.training.lr == 5e-4
    assert cfg.seed == 77


def test_hydra_generational_preset_and_dotlist_overrides() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_tbnn_config(
        repo_root / "configs/turbulence/gen2_wu2018_2019_uq/wu2018_47inv_ensemble_uq_mcconkey_duct.yaml",
        overrides=["training.lr=1e-3", "model.hidden_dim=128", "seed=99"],
    )
    assert cfg.dataset.source == "npz"
    assert cfg.features.invariant_set == "wu47"
    assert cfg.model.name == "ensemble_tbnn"
    assert cfg.model.hidden_dim == 128
    assert cfg.training.lr == 1e-3
    assert cfg.seed == 99


def test_hydra_pinn_config_composition_and_override() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_config(
        repo_root / "configs/pinn_config.yaml",
        overrides=["pinn=cavity_re100_streamfunction", "training.adam.epochs=250"],
    )
    assert cfg.physics.formulation == "streamfunction"
    assert cfg.training.adam.epochs == 250


def test_hydra_standalone_yaml_outside_configs_supports_overrides(tmp_path: Path) -> None:
    ext_cfg = tmp_path / "custom_tbnn.yaml"
    ext_cfg.write_text(
        "experiment_name: custom_test\n"
        "seed: 42\n"
        "dataset:\n"
        "  source: synthetic_duct\n"
        "  train_reynolds: [1800.0]\n"
        "  val_reynolds: [2200.0]\n"
        "  test_reynolds: [2000.0]\n"
        "  synthetic_grid_size: 12\n"
        "features:\n"
        "  scaling: ling2016\n"
        "  invariant_set: pope5\n"
        "model:\n"
        "  name: ling_tbnn\n"
        "  hidden_dim: 16\n"
        "training:\n"
        "  epochs: 5\n",
        encoding="utf-8",
    )
    cfg = load_tbnn_config(ext_cfg, overrides=["training.epochs=12", "model.hidden_dim=32"])
    assert cfg.training.epochs == 12
    assert cfg.model.hidden_dim == 32


def test_expand_multirun_overrides_cartesian_and_preserves_lists() -> None:
    expanded = expand_multirun_overrides(
        [
            "dataset.train_reynolds=[1800,2500]",
            "seed=42,123",
            "training.lr=1e-3,2e-3",
        ]
    )
    assert len(expanded) == 4
    assert expanded[0] == ["dataset.train_reynolds=[1800,2500]", "seed=42", "training.lr=1e-3"]
    assert expanded[-1] == ["dataset.train_reynolds=[1800,2500]", "seed=123", "training.lr=2e-3"]
