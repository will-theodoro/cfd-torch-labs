"""Physics-Informed Neural Network (PINN) architectures for 2D CFD."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from src.pipelines.pinn_config import ExperimentConfig

SMOOTH_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "gelu": nn.GELU,
}


def get_smooth_activation(name: str) -> nn.Module:
    """Instantiate a C-infinity smooth activation safe for 2nd/3rd-order autograd."""
    key = name.lower()
    if key not in SMOOTH_ACTIVATIONS:
        raise ValueError(
            f"Activation {name!r} is not supported for PINNs requiring higher-order derivatives. "
            f"Choose a smooth activation from {tuple(SMOOTH_ACTIVATIONS)}."
        )
    return SMOOTH_ACTIVATIONS[key]()


class FourierFeatureEmbedding(nn.Module):
    """Random Fourier feature mapping gamma(x) = [sin(2*pi*B*x), cos(2*pi*B*x)]."""

    def __init__(self, in_dim: int, num_features: int, scale: float = 1.0) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_features = num_features
        self.scale = scale
        b_matrix = torch.randn(in_dim, num_features) * scale
        self.register_buffer("b_matrix", b_matrix)

    @property
    def out_dim(self) -> int:
        return 2 * self.num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * math.pi * (x @ self.b_matrix)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class CFDNet(nn.Module):
    """Configurable PINN supporting standard MLP and Wang et al. (2021) Modified MLP.

    Features:
      - Optional input normalization from [0, L]^2 to [-1, 1]^2 (preserves physical autograd).
      - Optional Gaussian Fourier feature embeddings.
      - Smooth activations only (Tanh, SiLU, GELU) for safe higher-order derivatives.
      - Xavier/Glorot weight initialization tailored for smooth activations.
    """

    def __init__(
        self,
        in_dim: int = 2,
        out_dim: int = 3,
        hidden_dim: int = 64,
        num_layers: int = 5,
        activation: str = "tanh",
        architecture: str = "mlp",
        normalize_inputs: bool = True,
        domain_min: tuple[float, ...] = (0.0, 0.0),
        domain_max: tuple[float, ...] = (1.0, 1.0),
        fourier_features: int = 0,
        fourier_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if num_layers < 2:
            raise ValueError(f"num_layers must be >= 2, got {num_layers}")
        if architecture not in ("mlp", "modified_mlp"):
            raise ValueError(
                f"Unknown architecture {architecture!r}. Choose 'mlp' or 'modified_mlp'."
            )

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.architecture = architecture
        self.normalize_inputs = normalize_inputs
        self.activation_name = activation.lower()
        self.act = get_smooth_activation(self.activation_name)

        self.register_buffer("domain_min", torch.tensor(domain_min, dtype=torch.float32))
        self.register_buffer("domain_max", torch.tensor(domain_max, dtype=torch.float32))

        self.fourier: FourierFeatureEmbedding | None = None
        encoded_dim = in_dim
        if fourier_features > 0:
            self.fourier = FourierFeatureEmbedding(in_dim, fourier_features, scale=fourier_scale)
            encoded_dim = self.fourier.out_dim

        self.input_layer = nn.Linear(encoded_dim, hidden_dim)
        self.hidden_layers = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers - 2)]
        )
        self.output_layer = nn.Linear(hidden_dim, out_dim)

        if architecture == "modified_mlp":
            self.encoder_u = nn.Linear(encoded_dim, hidden_dim)
            self.encoder_v = nn.Linear(encoded_dim, hidden_dim)
        else:
            self.encoder_u = None
            self.encoder_v = None

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def _encode_inputs(self, x: torch.Tensor) -> torch.Tensor:
        if self.normalize_inputs:
            x = 2.0 * (x - self.domain_min) / (self.domain_max - self.domain_min) - 1.0
        if self.fourier is not None:
            x = self.fourier(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self._encode_inputs(x)
        if self.architecture == "mlp":
            h = self.act(self.input_layer(z))
            for layer in self.hidden_layers:
                h = self.act(layer(h))
            return self.output_layer(h)

        # Modified MLP (Wang, Teng & Perdikaris, 2021)
        assert self.encoder_u is not None and self.encoder_v is not None
        u_enc = self.act(self.encoder_u(z))
        v_enc = self.act(self.encoder_v(z))
        h = self.act(self.input_layer(z))
        for layer in self.hidden_layers:
            gate = self.act(layer(h))
            h = (1.0 - gate) * u_enc + gate * v_enc
        return self.output_layer(h)


def build_model(cfg: ExperimentConfig) -> CFDNet:
    """Construct a CFDNet instance from a validated ExperimentConfig."""
    length = cfg.physics.length
    return CFDNet(
        in_dim=cfg.model.in_dim,
        out_dim=cfg.model.out_dim,
        hidden_dim=cfg.model.hidden_dim,
        num_layers=cfg.model.num_layers,
        activation=cfg.model.activation,
        architecture=cfg.model.architecture,
        normalize_inputs=cfg.model.normalize_inputs,
        domain_min=(0.0, 0.0),
        domain_max=(length, length),
        fourier_features=cfg.model.fourier_features,
        fourier_scale=cfg.model.fourier_scale,
    )
