"""Tests for PINN model architectures and higher-order autograd safety."""

from __future__ import annotations

import pytest
import torch

from src.models.pinn import CFDNet
from src.physics.navier_stokes import navier_stokes_2d_residual


@pytest.mark.parametrize("architecture", ["mlp", "modified_mlp"])
@pytest.mark.parametrize("activation", ["tanh", "silu", "gelu"])
@pytest.mark.parametrize("fourier_features", [0, 8])
def test_cfdnet_higher_order_autograd_backward(
    architecture: str,
    activation: str,
    fourier_features: int,
) -> None:
    torch.manual_seed(7)
    model = CFDNet(
        in_dim=2,
        out_dim=3,
        hidden_dim=16,
        num_layers=4,
        activation=activation,
        architecture=architecture,
        fourier_features=fourier_features,
    )
    xy = torch.rand((32, 2))
    r_cont, r_mom_x, r_mom_y = navier_stokes_2d_residual(model, xy, nu=0.01)
    loss = (r_cont**2).mean() + (r_mom_x**2).mean() + (r_mom_y**2).mean()
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"


def test_streamfunction_pinn_is_exactly_divergence_free() -> None:
    torch.manual_seed(11)
    model = CFDNet(
        in_dim=2,
        out_dim=2,
        hidden_dim=16,
        num_layers=4,
        activation="tanh",
        architecture="modified_mlp",
    ).double()
    xy = torch.rand((64, 2), dtype=torch.float64)

    r_cont, r_mom_x, r_mom_y = navier_stokes_2d_residual(
        model, xy, nu=0.01, formulation="streamfunction"
    )
    assert r_cont.abs().max().item() < 1e-12
    assert torch.isfinite(r_mom_x).all()
    assert torch.isfinite(r_mom_y).all()


def test_rejects_nonsmooth_activation() -> None:
    with pytest.raises(ValueError, match="smooth activation"):
        CFDNet(activation="relu")
