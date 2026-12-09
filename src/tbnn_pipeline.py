"""Compatibility re-export for ``src.pipelines.tbnn_runner`` (canonical location)."""

from src.pipelines.tbnn_runner import (
    CoupledDuctClosureContext,
    _load_split_cases,
    _make_coupled_duct_closure,
    build_tbnn_model,
    evaluate_tbnn_cases,
    evaluate_tbnn_checkpoint,
    train_tbnn,
)

__all__ = [
    "CoupledDuctClosureContext",
    "_load_split_cases",
    "_make_coupled_duct_closure",
    "build_tbnn_model",
    "evaluate_tbnn_cases",
    "evaluate_tbnn_checkpoint",
    "train_tbnn",
]
