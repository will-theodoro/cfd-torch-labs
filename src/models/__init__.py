"""Neural network models for CFD: PINNs and TBNN turbulence closures."""

from src.models.pinn import CFDNet, FourierFeatureEmbedding, build_model
from src.models.tbnn import BaseTBNN, BoussinesqBaseline, LingTBNN, ResidualTBNN
from src.models.tbnn_uq import (
    DeepEnsembleTBNN,
    HeteroscedasticTBNN,
    TBNNUncertaintyPrediction,
)

__all__ = [
    "BaseTBNN",
    "BoussinesqBaseline",
    "CFDNet",
    "DeepEnsembleTBNN",
    "FourierFeatureEmbedding",
    "HeteroscedasticTBNN",
    "LingTBNN",
    "ResidualTBNN",
    "TBNNUncertaintyPrediction",
    "build_model",
]
