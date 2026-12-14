"""Experiment configs, training/evaluation runners, and cross-generation benchmark suites."""

from src.pipelines.benchmark_suite import (
    BenchmarkSuiteConfig,
    SuiteEntry,
    load_suite_config,
    run_benchmark_suite,
)
from src.pipelines.hydra_utils import (
    compose_hydra_config,
    expand_multirun_overrides,
    load_hydra_yaml,
)
from src.pipelines.pinn_config import ExperimentConfig, load_config, save_config
from src.pipelines.pinn_evaluation import evaluate_experiment, evaluate_pinn_checkpoint
from src.pipelines.pinn_runner import compute_total_loss, train_pinn
from src.pipelines.tbnn_config import (
    TBNNExperimentConfig,
    load_tbnn_config,
    save_tbnn_config,
)
from src.pipelines.tbnn_runner import (
    CoupledDuctClosureContext,
    build_tbnn_model,
    evaluate_tbnn_cases,
    evaluate_tbnn_checkpoint,
    train_tbnn,
)

__all__ = [
    "BenchmarkSuiteConfig",
    "CoupledDuctClosureContext",
    "ExperimentConfig",
    "SuiteEntry",
    "TBNNExperimentConfig",
    "build_tbnn_model",
    "compose_hydra_config",
    "compute_total_loss",
    "evaluate_experiment",
    "evaluate_pinn_checkpoint",
    "evaluate_tbnn_cases",
    "evaluate_tbnn_checkpoint",
    "expand_multirun_overrides",
    "load_config",
    "load_hydra_yaml",
    "load_suite_config",
    "load_tbnn_config",
    "run_benchmark_suite",
    "save_config",
    "save_tbnn_config",
    "train_pinn",
    "train_tbnn",
]
