"""Compatibility re-export for ``src.pipelines.tbnn_config`` (canonical location)."""

from src.pipelines.tbnn_config import (
    TBNNDatasetConfig,
    TBNNExperimentConfig,
    TBNNFeatureConfig,
    TBNNModelConfig,
    TBNNTrainingConfig,
    load_tbnn_config,
    save_tbnn_config,
    tbnn_config_from_dict,
    tbnn_config_to_dict,
)

__all__ = [
    "TBNNDatasetConfig",
    "TBNNExperimentConfig",
    "TBNNFeatureConfig",
    "TBNNModelConfig",
    "TBNNTrainingConfig",
    "load_tbnn_config",
    "save_tbnn_config",
    "tbnn_config_from_dict",
    "tbnn_config_to_dict",
]
