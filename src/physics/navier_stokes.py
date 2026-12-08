"""2D steady incompressible Navier-Stokes physics residuals and analytical solutions."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn


class NavierStokesState(NamedTuple):
    """Flow fields and PDE residuals evaluated at spatial coordinates."""

    u: torch.Tensor
    v: torch.Tensor
    p: torch.Tensor
    r_cont: torch.Tensor
    r_mom_x: torch.Tensor
    r_mom_y: torch.Tensor
    vorticity: torch.Tensor


def grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Compute scalar-field spatial gradient via higher-order-safe autograd."""
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
    )[0]


def predict_velocity_pressure(
    model: nn.Module,
    xy: torch.Tensor,
    formulation: str = "primitive",
    create_graph: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate velocity (u, v) and pressure (p) for primitive or streamfunction PINNs.

    Never mutates ``xy`` in-place.
    """
    if formulation == "primitive":
        if create_graph:
            pred = model(xy)
        else:
            with torch.no_grad():
                pred = model(xy)
        return pred[:, 0:1], pred[:, 1:2], pred[:, 2:3]

    if formulation == "streamfunction":
        xy_leaf = xy.detach().requires_grad_(True)
        pred = model(xy_leaf)
        psi, p = pred[:, 0:1], pred[:, 1:2]
        psi_grad = torch.autograd.grad(
            psi,
            xy_leaf,
            grad_outputs=torch.ones_like(psi),
            create_graph=create_graph,
            retain_graph=create_graph,
        )[0]
        u = psi_grad[:, 1:2]
        v = -psi_grad[:, 0:1]
        return u, v, p

    raise ValueError(
        f"Unknown formulation {formulation!r}. Expected 'primitive' or 'streamfunction'."
    )


def compute_navier_stokes_2d(
    model: nn.Module,
    xy: torch.Tensor,
    nu: float,
    rho: float = 1.0,
    formulation: str = "primitive",
) -> NavierStokesState:
    """Compute fields, vorticity, and 2D steady incompressible Navier-Stokes residuals.

    Governing equations:
        Continuity: du/dx + dv/dy = 0
        x-Momentum: u * du/dx + v * du/dy + (1/rho) * dp/dx - nu * (d2u/dx2 + d2u/dy2) = 0
        y-Momentum: u * dv/dx + v * dv/dy + (1/rho) * dp/dy - nu * (d2v/dx2 + d2v/dy2) = 0

    Does not mutate ``xy`` in-place.
    """
    xy_in = xy.detach().requires_grad_(True)
    pred = model(xy_in)

    if formulation == "primitive":
        u, v, p = pred[:, 0:1], pred[:, 1:2], pred[:, 2:3]
    elif formulation == "streamfunction":
        psi, p = pred[:, 0:1], pred[:, 1:2]
        psi_grad = grad(psi, xy_in)
        u = psi_grad[:, 1:2]
        v = -psi_grad[:, 0:1]
    else:
        raise ValueError(
            f"Unknown formulation {formulation!r}. Expected 'primitive' or 'streamfunction'."
        )

    u_grad = grad(u, xy_in)
    v_grad = grad(v, xy_in)
    p_grad = grad(p, xy_in)

    u_x, u_y = u_grad[:, 0:1], u_grad[:, 1:2]
    v_x, v_y = v_grad[:, 0:1], v_grad[:, 1:2]
    p_x, p_y = p_grad[:, 0:1], p_grad[:, 1:2]

    u_xx = grad(u_x, xy_in)[:, 0:1]
    u_yy = grad(u_y, xy_in)[:, 1:2]
    v_xx = grad(v_x, xy_in)[:, 0:1]
    v_yy = grad(v_y, xy_in)[:, 1:2]

    inv_rho = 1.0 / rho
    r_cont = u_x + v_y
    r_mom_x = (u * u_x + v * u_y) + inv_rho * p_x - nu * (u_xx + u_yy)
    r_mom_y = (u * v_x + v * v_y) + inv_rho * p_y - nu * (v_xx + v_yy)
    vorticity = v_x - u_y

    return NavierStokesState(
        u=u,
        v=v,
        p=p,
        r_cont=r_cont,
        r_mom_x=r_mom_x,
        r_mom_y=r_mom_y,
        vorticity=vorticity,
    )


def navier_stokes_2d_residual(
    model: nn.Module,
    xy: torch.Tensor,
    nu: float,
    rho: float = 1.0,
    formulation: str = "primitive",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return continuity and momentum residuals (r_cont, r_mom_x, r_mom_y)."""
    state = compute_navier_stokes_2d(model, xy, nu=nu, rho=rho, formulation=formulation)
    return state.r_cont, state.r_mom_x, state.r_mom_y


def kovasznay_exact(
    xy: torch.Tensor,
    nu: float,
    rho: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact analytical 2D steady incompressible Kovasznay (1948) flow solution.

    Used for rigorous code verification of the Navier-Stokes PDE residual operator.
    """
    re = 1.0 / nu
    lam = 0.5 * re - math.sqrt(0.25 * re * re + 4.0 * math.pi * math.pi)

    x = xy[:, 0:1]
    y = xy[:, 1:2]

    exp_lx = torch.exp(lam * x)
    u = 1.0 - exp_lx * torch.cos(2.0 * math.pi * y)
    v = (lam / (2.0 * math.pi)) * exp_lx * torch.sin(2.0 * math.pi * y)
    p = 0.5 * rho * (1.0 - torch.exp(2.0 * lam * x))
    return u, v, p
