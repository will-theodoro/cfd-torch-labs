"""Physics verification tests using exact analytical Navier-Stokes solutions (Kovasznay 1948)."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from src.physics.navier_stokes import (
    compute_navier_stokes_2d,
    kovasznay_exact,
    navier_stokes_2d_residual,
)


class _ExactKovasznayPrimitive(nn.Module):
    def __init__(self, nu: float, rho: float = 1.0) -> None:
        super().__init__()
        self.nu = nu
        self.rho = rho

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        u, v, p = kovasznay_exact(xy, nu=self.nu, rho=self.rho)
        return torch.cat([u, v, p], dim=1)


class _ExactKovasznayStreamfunction(nn.Module):
    def __init__(self, nu: float, rho: float = 1.0) -> None:
        super().__init__()
        self.nu = nu
        self.rho = rho

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        re = 1.0 / self.nu
        lam = 0.5 * re - math.sqrt(0.25 * re * re + 4.0 * math.pi * math.pi)
        x = xy[:, 0:1]
        y = xy[:, 1:2]
        psi = y - (1.0 / (2.0 * math.pi)) * torch.exp(lam * x) * torch.sin(2.0 * math.pi * y)
        p = 0.5 * self.rho * (1.0 - torch.exp(2.0 * lam * x))
        return torch.cat([psi, p], dim=1)


class _SolidBodyRotation(nn.Module):
    """u = -y, v = x, p = 0.5 * (x^2 + y^2) => vorticity = 2, div = 0."""

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        x = xy[:, 0:1]
        y = xy[:, 1:2]
        u = -y
        v = x
        p = 0.5 * (x**2 + y**2)
        return torch.cat([u, v, p], dim=1)


@pytest.mark.parametrize("nu,rho", [(0.025, 1.0), (0.05, 2.5)])
def test_kovasznay_primitive_exact_residual(nu: float, rho: float) -> None:
    torch.manual_seed(0)
    xy = torch.rand((256, 2), dtype=torch.float64)
    model = _ExactKovasznayPrimitive(nu=nu, rho=rho)

    r_cont, r_mom_x, r_mom_y = navier_stokes_2d_residual(
        model, xy, nu=nu, rho=rho, formulation="primitive"
    )

    assert r_cont.abs().max().item() < 1e-11
    assert r_mom_x.abs().max().item() < 1e-11
    assert r_mom_y.abs().max().item() < 1e-11


def test_kovasznay_streamfunction_exact_residual() -> None:
    torch.manual_seed(1)
    nu, rho = 0.025, 1.5
    xy = torch.rand((128, 2), dtype=torch.float64)
    model = _ExactKovasznayStreamfunction(nu=nu, rho=rho)

    r_cont, r_mom_x, r_mom_y = navier_stokes_2d_residual(
        model, xy, nu=nu, rho=rho, formulation="streamfunction"
    )

    assert r_cont.abs().max().item() < 1e-12
    assert r_mom_x.abs().max().item() < 1e-11
    assert r_mom_y.abs().max().item() < 1e-11


def test_does_not_mutate_input_requires_grad() -> None:
    xy = torch.rand((32, 2), dtype=torch.float64)
    assert xy.requires_grad is False

    model = _ExactKovasznayPrimitive(nu=0.05)
    _ = compute_navier_stokes_2d(model, xy, nu=0.05)

    assert xy.requires_grad is False


def test_solid_body_rotation_vorticity_and_residuals() -> None:
    xy = torch.rand((64, 2), dtype=torch.float64)
    model = _SolidBodyRotation()
    state = compute_navier_stokes_2d(model, xy, nu=0.01, rho=1.0)

    assert torch.allclose(state.vorticity, torch.full_like(state.vorticity, 2.0), atol=1e-12)
    assert state.r_cont.abs().max().item() < 1e-12
    assert state.r_mom_x.abs().max().item() < 1e-12
    assert state.r_mom_y.abs().max().item() < 1e-12
