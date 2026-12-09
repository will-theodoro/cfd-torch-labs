"""Typed experiment configuration schema and YAML serialization utilities."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

FormulationType = Literal["primitive", "streamfunction"]
SamplingMethod = Literal["sobol", "lhs", "uniform"]
ArchitectureType = Literal["mlp", "modified_mlp"]
ActivationType = Literal["tanh", "silu", "gelu"]
SchedulerType = Literal["cosine", "step", "none"]
PressureGaugeType = Literal["mean", "point"]
DTypeName = Literal["float32", "float64"]

VALID_FORMULATIONS = ("primitive", "streamfunction")
VALID_SAMPLING_METHODS = ("sobol", "lhs", "uniform")
VALID_ARCHITECTURES = ("mlp", "modified_mlp")
VALID_ACTIVATIONS = ("tanh", "silu", "gelu")
VALID_SCHEDULERS = ("cosine", "step", "none")
VALID_PRESSURE_GAUGES = ("mean", "point")
VALID_DTYPES = ("float32", "float64")


@dataclass
class PhysicsConfig:
    """Physical parameters for 2D steady incompressible Navier-Stokes."""

    reynolds: float = 100.0
    rho: float = 1.0
    u_lid: float = 1.0
    length: float = 1.0
    nu: float | None = None
    formulation: FormulationType = "primitive"

    def __post_init__(self) -> None:
        if self.reynolds <= 0:
            raise ValueError(f"reynolds must be positive, got {self.reynolds}")
        if self.rho <= 0:
            raise ValueError(f"rho must be positive, got {self.rho}")
        if self.u_lid <= 0:
            raise ValueError(f"u_lid must be positive, got {self.u_lid}")
        if self.length <= 0:
            raise ValueError(f"length must be positive, got {self.length}")
        if self.formulation not in VALID_FORMULATIONS:
            raise ValueError(
                f"formulation must be one of {VALID_FORMULATIONS}, got {self.formulation!r}"
            )

        expected_nu = (self.u_lid * self.length) / self.reynolds
        if self.nu is None:
            self.nu = expected_nu
        else:
            if self.nu <= 0:
                raise ValueError(f"nu must be positive, got {self.nu}")
            if not math.isclose(self.nu, expected_nu, rel_tol=1e-4):
                raise ValueError(
                    f"Inconsistent physical parameters: nu={self.nu} does not match "
                    f"(u_lid * length) / reynolds = {expected_nu:.6g}"
                )


@dataclass
class SamplingConfig:
    """Collocation and boundary point sampling configuration."""

    method: SamplingMethod = "sobol"
    n_collocation: int = 8192
    n_boundary_per_edge: int = 256
    corner_eps: float = 1.0e-3
    resample_every: int = 0

    def __post_init__(self) -> None:
        if self.method not in VALID_SAMPLING_METHODS:
            raise ValueError(
                f"sampling.method must be one of {VALID_SAMPLING_METHODS}, got {self.method!r}"
            )
        if self.n_collocation <= 0:
            raise ValueError("n_collocation must be positive")
        if self.n_boundary_per_edge <= 0:
            raise ValueError("n_boundary_per_edge must be positive")
        if not (0.0 <= self.corner_eps < 0.25):
            raise ValueError(f"corner_eps must be in [0, 0.25), got {self.corner_eps}")
        if self.resample_every < 0:
            raise ValueError("resample_every must be >= 0")


@dataclass
class ModelConfig:
    """PINN architecture hyperparameters."""

    architecture: ArchitectureType = "modified_mlp"
    in_dim: int = 2
    out_dim: int = 3
    hidden_dim: int = 64
    num_layers: int = 5
    activation: ActivationType = "tanh"
    normalize_inputs: bool = True
    fourier_features: int = 0
    fourier_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.architecture not in VALID_ARCHITECTURES:
            raise ValueError(
                f"architecture must be one of {VALID_ARCHITECTURES}, got {self.architecture!r}"
            )
        if self.activation not in VALID_ACTIVATIONS:
            raise ValueError(
                f"Smooth activation required for 2nd-order derivatives. "
                f"Choose from {VALID_ACTIVATIONS}, got {self.activation!r}"
            )
        if self.num_layers < 2:
            raise ValueError(f"num_layers must be >= 2, got {self.num_layers}")
        if self.hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {self.hidden_dim}")
        if self.fourier_features < 0:
            raise ValueError("fourier_features must be >= 0")
        if self.fourier_scale <= 0:
            raise ValueError("fourier_scale must be positive")


@dataclass
class AdamConfig:
    """First-stage Adam optimizer hyperparameters."""

    epochs: int = 4000
    lr: float = 1.0e-3
    scheduler: SchedulerType = "cosine"
    min_lr: float = 1.0e-5
    step_size: int = 1000
    gamma: float = 0.5
    grad_clip: float | None = None

    def __post_init__(self) -> None:
        if self.epochs < 0:
            raise ValueError("adam.epochs must be >= 0")
        if self.lr <= 0:
            raise ValueError("adam.lr must be positive")
        if self.scheduler not in VALID_SCHEDULERS:
            raise ValueError(
                f"adam.scheduler must be one of {VALID_SCHEDULERS}, got {self.scheduler!r}"
            )


@dataclass
class LBFGSConfig:
    """Second-stage L-BFGS quasi-Newton refinement hyperparameters."""

    enabled: bool = True
    max_iter: int = 1500
    lr: float = 1.0
    history_size: int = 50
    line_search_fn: str | None = "strong_wolfe"
    tolerance_grad: float = 1.0e-7
    tolerance_change: float = 1.0e-9

    def __post_init__(self) -> None:
        if self.max_iter < 0:
            raise ValueError("lbfgs.max_iter must be >= 0")
        if self.lr <= 0:
            raise ValueError("lbfgs.lr must be positive")
        if self.history_size <= 0:
            raise ValueError("lbfgs.history_size must be positive")


@dataclass
class LossWeightsConfig:
    """Relative weights for each physics and boundary loss component."""

    continuity: float = 1.0
    momentum: float = 1.0
    boundary: float = 10.0
    pressure: float = 1.0


@dataclass
class TrainingConfig:
    """Overall optimization and training loop settings."""

    dtype: DTypeName = "float32"
    pressure_gauge: PressureGaugeType = "mean"
    pressure_ref_point: list[float] = field(default_factory=lambda: [0.5, 0.0])
    log_every: int = 200
    adam: AdamConfig = field(default_factory=AdamConfig)
    lbfgs: LBFGSConfig = field(default_factory=LBFGSConfig)
    loss_weights: LossWeightsConfig = field(default_factory=LossWeightsConfig)

    def __post_init__(self) -> None:
        if self.dtype not in VALID_DTYPES:
            raise ValueError(f"dtype must be one of {VALID_DTYPES}, got {self.dtype!r}")
        if self.pressure_gauge not in VALID_PRESSURE_GAUGES:
            raise ValueError(
                f"pressure_gauge must be one of {VALID_PRESSURE_GAUGES}, "
                f"got {self.pressure_gauge!r}"
            )
        if len(self.pressure_ref_point) != 2:
            raise ValueError("pressure_ref_point must have length 2: [x, y]")
        if self.log_every <= 0:
            raise ValueError("log_every must be positive")


@dataclass
class EvaluationConfig:
    """Post-processing, visualization, and benchmark settings."""

    grid_size: int = 128
    export_vtk: bool = True
    run_ghia_benchmark: bool = True

    def __post_init__(self) -> None:
        if self.grid_size < 16:
            raise ValueError("evaluation.grid_size must be >= 16")


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    experiment_name: str = "cavity_flow_re100"
    seed: int = 42
    deterministic: bool = False
    output_root: str = "outputs/runs"
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def __post_init__(self) -> None:
        expected_out_dim = 3 if self.physics.formulation == "primitive" else 2
        if self.model.out_dim != expected_out_dim:
            raise ValueError(
                f"model.out_dim={self.model.out_dim} is incompatible with "
                f"physics.formulation={self.physics.formulation!r} "
                f"(expected out_dim={expected_out_dim})."
            )


def _merge_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping for {cls.__name__}, got {type(data).__name__}")
    return cls(**data)


def config_from_dict(raw: dict[str, Any]) -> ExperimentConfig:
    """Construct and validate an ExperimentConfig from a raw dictionary."""
    data = dict(raw)
    physics = _merge_dataclass(PhysicsConfig, data.pop("physics", None))
    sampling = _merge_dataclass(SamplingConfig, data.pop("sampling", None))
    model_raw = dict(data.pop("model", {}) or {})
    if "out_dim" not in model_raw:
        model_raw["out_dim"] = 3 if physics.formulation == "primitive" else 2
    model = _merge_dataclass(ModelConfig, model_raw)

    training_raw = dict(data.pop("training", {}) or {})
    adam = _merge_dataclass(AdamConfig, training_raw.pop("adam", None))
    lbfgs = _merge_dataclass(LBFGSConfig, training_raw.pop("lbfgs", None))
    loss_weights = _merge_dataclass(LossWeightsConfig, training_raw.pop("loss_weights", None))
    training = TrainingConfig(
        **training_raw,
        adam=adam,
        lbfgs=lbfgs,
        loss_weights=loss_weights,
    )

    evaluation = _merge_dataclass(EvaluationConfig, data.pop("evaluation", None))
    return ExperimentConfig(
        **data,
        physics=physics,
        sampling=sampling,
        model=model,
        training=training,
        evaluation=evaluation,
    )


def config_to_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    """Convert an ExperimentConfig into a plain serializable dictionary."""
    return asdict(cfg)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return config_from_dict(raw)


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    """Persist an ExperimentConfig as YAML."""
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config_to_dict(cfg), fh, sort_keys=False)
