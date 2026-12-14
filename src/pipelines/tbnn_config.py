"""Typed configuration schema for TBNN turbulence closure experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from src.core.registry import MODEL_REGISTRY
from src.pipelines.hydra_utils import load_hydra_yaml

DatasetSource = Literal["synthetic_duct", "npz"]
SplitProtocol = Literal["leave_re_out", "leave_geometry_out"]
ScalingMode = Literal["ling2016", "wu2018"]
InvariantSet = Literal["pope5", "wu47"]
InvariantNormMode = Literal["rational", "signed_log", "none"]
TBNNModelName = Literal[
    "boussinesq",
    "ling_tbnn",
    "residual_tbnn",
    "wu2019_optimal_nut",
    "heteroscedastic_tbnn",
    "ensemble_tbnn",
    "implicit_rans_tbnn",
]
CouplingRegime = Literal["frozen-RANS", "semi-coupled", "full-coupled-RANS"]

VALID_TBNN_MODELS = (
    "boussinesq",
    "ling_tbnn",
    "residual_tbnn",
    "wu2019_optimal_nut",
    "heteroscedastic_tbnn",
    "ensemble_tbnn",
    "implicit_rans_tbnn",
)
VALID_COUPLING_REGIMES = ("frozen-RANS", "semi-coupled", "full-coupled-RANS")


@dataclass
class TBNNDatasetConfig:
    """Dataset source and physical leave-Re-out split specification."""

    source: DatasetSource = "synthetic_duct"
    train_reynolds: list[float] = field(default_factory=lambda: [1800.0, 2500.0, 3500.0])
    val_reynolds: list[float] = field(default_factory=lambda: [2900.0])
    test_reynolds: list[float] = field(default_factory=lambda: [2000.0])
    synthetic_grid_size: int = 48
    train_files: list[str] = field(default_factory=list)
    val_files: list[str] = field(default_factory=list)
    test_files: list[str] = field(default_factory=list)
    openfoam_grad: bool = False
    split_protocol: SplitProtocol = "leave_re_out"

    def __post_init__(self) -> None:
        if self.source not in ("synthetic_duct", "npz"):
            raise ValueError(f"dataset.source must be 'synthetic_duct' or 'npz', got {self.source!r}")
        if self.split_protocol not in ("leave_re_out", "leave_geometry_out"):
            raise ValueError(
                f"dataset.split_protocol must be 'leave_re_out' or 'leave_geometry_out', got {self.split_protocol!r}"
            )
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
    """Kinematics scaling and Pope (1975) / Wu (2018) invariant preprocessing."""

    scaling: ScalingMode = "ling2016"
    invariant_set: InvariantSet = "pope5"
    invariant_norm: InvariantNormMode = "rational"
    max_norm: float | None = 10.0
    standardize: bool = True

    def __post_init__(self) -> None:
        if self.scaling not in ("ling2016", "wu2018"):
            raise ValueError(f"features.scaling must be 'ling2016' or 'wu2018', got {self.scaling!r}")
        if self.invariant_set not in ("pope5", "wu47"):
            raise ValueError(
                f"features.invariant_set must be 'pope5' or 'wu47', got {self.invariant_set!r}"
            )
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
    num_blocks: int = 4  # Used by residual_tbnn / heteroscedastic_tbnn / ensemble_tbnn
    ensemble_size: int = 5  # Used by ensemble_tbnn
    activation: str = "tanh"
    dropout: float = 0.0
    c_mu: float = 0.09

    def __post_init__(self) -> None:
        if self.name not in VALID_TBNN_MODELS and self.name not in MODEL_REGISTRY:
            raise ValueError(
                f"model.name must be one of {VALID_TBNN_MODELS} or registered in MODEL_REGISTRY "
                f"({MODEL_REGISTRY.list()}), got {self.name!r}"
            )
        if not (1 <= self.n_basis <= 10):
            raise ValueError(f"n_basis must be in [1, 10], got {self.n_basis}")
        if self.hidden_dim < 1:
            raise ValueError("hidden_dim must be >= 1")
        if self.ensemble_size < 2:
            raise ValueError("ensemble_size must be >= 2")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")


@dataclass
class TBNNTrainingConfig:
    """Training hyperparameters, physics regularization, UQ loss, and a posteriori validation."""

    dtype: Literal["float32", "float64"] = "float32"
    epochs: int = 150
    batch_size: int = 256
    lr: float = 1.0e-3
    min_lr: float = 1.0e-5
    weight_decay: float = 1.0e-5
    beta_nll: float = 0.5
    lambda_realizability: float = 0.0
    lambda_coeff_l2: float = 0.0
    lambda_nut_star: float = 1.0  # Wu (2019) optimal-linear head loss weight
    lambda_b_perp: float = 1.0  # Wu (2019) orthogonal-anisotropy head loss weight
    balance_geometries: bool = False  # Inverse-geometry-frequency WeightedRandomSampler
    ensemble_bootstrap: bool = True  # Independent per-member bootstrap sampling for Deep Ensembles
    preload_to_device: bool | None = None  # None=auto VRAM-safe preload, True/False=explicit override
    grad_clip: float | None = 5.0
    enforce_realizability_eval: bool = True
    run_aposteriori_solver: bool = True
    aposteriori_max_iter: int = 8000
    coupling_regime: CouplingRegime = "frozen-RANS"
    solver_in_the_loop: bool = False
    lambda_velocity_aposteriori: float = 0.0
    implicit_solver_max_iter: int = 1500
    implicit_solver_tol: float = 1.0e-6
    implicit_adjoint_max_iter: int = 1500
    implicit_adjoint_tol: float = 1.0e-6
    implicit_adjoint_damping: float = 0.85
    log_every: int = 15

    def __post_init__(self) -> None:
        if self.epochs < 0:
            raise ValueError("training.epochs must be >= 0")
        if self.batch_size < 1:
            raise ValueError("training.batch_size must be >= 1")
        if self.lr <= 0:
            raise ValueError("training.lr must be positive")
        if not (0.0 <= self.beta_nll <= 1.0):
            raise ValueError("training.beta_nll must be in [0, 1]")
        if self.lambda_realizability < 0 or self.lambda_coeff_l2 < 0:
            raise ValueError("Regularization lambdas must be >= 0")
        if self.lambda_velocity_aposteriori < 0:
            raise ValueError("training.lambda_velocity_aposteriori must be >= 0")
        if self.coupling_regime not in VALID_COUPLING_REGIMES:
            raise ValueError(
                f"training.coupling_regime must be one of {VALID_COUPLING_REGIMES}, "
                f"got {self.coupling_regime!r}"
            )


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

    def __post_init__(self) -> None:
        expected_inv = 5 if self.features.invariant_set == "pope5" else 47
        if self.model.n_invariants != expected_inv:
            raise ValueError(
                f"model.n_invariants={self.model.n_invariants} does not match "
                f"features.invariant_set={self.features.invariant_set!r} (expected {expected_inv})."
            )


def _merge(cls: type, data: dict[str, Any] | None) -> Any:
    if data is None:
        return cls()
    return cls(**data)


def tbnn_config_from_dict(raw: dict[str, Any]) -> TBNNExperimentConfig:
    data = dict(raw)
    dataset = _merge(TBNNDatasetConfig, data.pop("dataset", None))
    features = _merge(TBNNFeatureConfig, data.pop("features", None))
    model_raw = dict(data.pop("model", {}) or {})
    if model_raw.get("n_invariants") is None:
        model_raw["n_invariants"] = 5 if features.invariant_set == "pope5" else 47
    model = _merge(TBNNModelConfig, model_raw)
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


def load_tbnn_config(
    path: str | Path,
    overrides: list[str] | None = None,
) -> TBNNExperimentConfig:
    """Load and validate a TBNNExperimentConfig via Hydra Compose / OmegaConf."""
    raw = load_hydra_yaml(path, overrides=overrides)
    return tbnn_config_from_dict(raw)


def save_tbnn_config(cfg: TBNNExperimentConfig, path: str | Path) -> None:
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(tbnn_config_to_dict(cfg), fh, sort_keys=False)
