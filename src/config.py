"""Compatibility re-export for ``src.pipelines.pinn_config`` (canonical location)."""

from src.pipelines.pinn_config import (
    AdamConfig,
    EvaluationConfig,
    ExperimentConfig,
    LBFGSConfig,
    LossWeightsConfig,
    ModelConfig,
    PhysicsConfig,
    SamplingConfig,
    TrainingConfig,
    config_from_dict,
    config_to_dict,
    load_config,
    save_config,
)

__all__ = [
    "AdamConfig",
    "EvaluationConfig",
    "ExperimentConfig",
    "LBFGSConfig",
    "LossWeightsConfig",
    "ModelConfig",
    "PhysicsConfig",
    "SamplingConfig",
    "TrainingConfig",
    "config_from_dict",
    "config_to_dict",
    "load_config",
    "save_config",
]
