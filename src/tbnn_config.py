"""Typed configuration schema for TBNN turbulence closure experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

DatasetSource = Literal["synthetic_duct", "npz"]
ScalingMode = Literal["ling2016", "wu2018"]
InvariantNormMode = Literal["rational", "signed_log", "none"]
TBNNModelName = Literal["boussinesq", "ling_tbnn", "residual_tbnn"]


@dataclass
class TBNNDatasetConfig:
    """Dataset source and physical leave-Re-out split specification."""

    source: DatasetSource = "synthetic_duct"
    # Synthetic square duct settings (used when source == "synthetic_duct")
    train_reynolds: list[float] = field(default_factory=lambda: [1800.0, 2500.0, 3500.0])
    val_reynolds: list[float] = field(default_factory=lambda: [2900.0])
    test_reynolds: list[float] = field(default_factory=lambda: [2000.0])
    synthetic_grid_size: int = 48
    # Real preprocessed .npz paths (used when source == "npz", e.g., McConkey/Kaggle)
    train_files: list[str] = field(default_factory=list)
    val_files: list[str] = field(default_factory=list)
    test_files: list[str] = field(default_factory=list)
    openfoam_grad: bool = False

    def __post_init__(self) -> None:
        if self.source not in ("synthetic_duct", "npz"):
            raise ValueError(f"dataset.source must be 'synthetic_duct' or 'npz', got {self.source!r}")
        if self.source == "synthetic_duct":
            if not self.train_reynolds or not self.test_reynolds:
                raise ValueError("synthetic_duct requires non-empty train_reynolds and test_reynolds")
            if self.synthetic_grid_size < 12:
                raise ValueError("synthetic_grid_size must be >= 12")
        else:
            if not self.train_files or not self.test_files:
                raise ValueError("npz source requires non-empty train_files and test_files")


@dataclass
class TBNNFeatureConfig:
    """Kinematics scaling and Pope (1975) invariant preprocessing."""

    scaling: ScalingMode = "ling2016"
    invariant_norm: InvariantNormMode = "rational"
    max_norm: float | None = 10.0
    standardize: bool = True

    def __post_init__(self) -> None:
        if self.scaling not in ("ling2016", "wu2018"):
            raise ValueError(f"features.scaling must be 'ling2016' or 'wu2018', got {self.scaling!r}")
        if self.invariant_norm not in ("rational", "signed_log", "none"):
            raise ValueError(
                f"features.invariant_norm must be 'rational', 'signed_log', or 'none', "
                f"got {self.invariant_norm!r}"
            )


@dataclass
class TBNNModelConfig:
    """TBNN model family and architecture hyperparameters."""

    name: TBNNModelName = "ling_tbnn"
    n_invariants: int = 5
    n_basis: int = 10
    hidden_dim: int = 30
    num_layers: int = 8  # Used by ling_tbnn (Ling et al. 2016 used 8x30)
    num_blocks: int = 4  # Used by residual_tbnn
    activation: str = "tanh"
    dropout: float = 0.0
    c_mu: float = 0.09

    def __post_init__(self) -> None:
        if not (1 <= self.n_basis <= 10):
            raise ValueError(f"n_basis must be in [1, 10], got {self.n_basis}")
        if self.hidden_dim < 1:
            raise ValueError("hidden_dim must be >= 1")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")


@dataclass
class TBNNTrainingConfig:
    """Training hyperparameters and physics regularization weights."""

    dtype: Literal["float32", "float64"] = "float32"
    epochs: int = 150
    batch_size: int = 256
    lr: float = 1.0e-3
    min_lr: float = 1.0e-5
    weight_decay: float = 1.0e-5
    lambda_realizability: float = 0.0
    lambda_coeff_l2: float = 0.0
    grad_clip: float | None = 5.0
    enforce_realizability_eval: bool = True
    log_every: int = 15

    def __post_init__(self) -> None:
        if self.epochs < 0:
            raise ValueError("training.epochs must be >= 0")
        if self.batch_size < 1:
            raise ValueError("training.batch_size must be >= 1")
        if self.lr <= 0:
            raise ValueError("training.lr must be positive")
        if self.lambda_realizability < 0 or self.lambda_coeff_l2 < 0:
            raise ValueError("Regularization lambdas must be >= 0")


@dataclass
class TBNNExperimentConfig:
    """Top-level configuration for a TBNN turbulence closure experiment."""

    experiment_name: str = "tbnn_ling2016_duct"
    seed: int = 42
    deterministic: bool = False
    output_root: str = "outputs/runs"
    dataset: TBNNDatasetConfig = field(default_factory=TBNNDatasetConfig)
    features: TBNNFeatureConfig = field(default_factory=TBNNFeatureConfig)
    model: TBNNModelConfig = field(default_factory=TBNNModelConfig)
    training: TBNNTrainingConfig = field(default_factory=TBNNTrainingConfig)


def _merge(cls: type, data: dict[str, Any] | None) -> Any:
    if data is None:
        return cls()
    return cls(**data)


def tbnn_config_from_dict(raw: dict[str, Any]) -> TBNNExperimentConfig:
    data = dict(raw)
    dataset = _merge(TBNNDatasetConfig, data.pop("dataset", None))
    features = _merge(TBNNFeatureConfig, data.pop("features", None))
    model = _merge(TBNNModelConfig, data.pop("model", None))
    training = _merge(TBNNTrainingConfig, data.pop("training", None))
    return TBNNExperimentConfig(
        **data,
        dataset=dataset,
        features=features,
        model=model,
        training=training,
    )


def tbnn_config_to_dict(cfg: TBNNExperimentConfig) -> dict[str, Any]:
    return asdict(cfg)


def load_tbnn_config(path: str | Path) -> TBNNExperimentConfig:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"TBNN config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return tbnn_config_from_dict(raw)


def save_tbnn_config(cfg: TBNNExperimentConfig, path: str | Path) -> None:
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(tbnn_config_to_dict(cfg), fh, sort_keys=False)
