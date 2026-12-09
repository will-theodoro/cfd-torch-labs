"""Compatibility re-export for ``src.models.turbulence.uq_ensemble`` (canonical location)."""

from src.models.turbulence.uq_ensemble import (
    DeepEnsembleTBNN,
    HeteroscedasticTBNN,
    TBNNUncertaintyPrediction,
)

__all__ = [
    "DeepEnsembleTBNN",
    "HeteroscedasticTBNN",
    "TBNNUncertaintyPrediction",
]
