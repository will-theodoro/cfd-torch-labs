"""Turbulence RANS/DNS dataset loaders, synthetic square-duct generator, and feature builders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import TensorDataset

from src.physics.turbulence.kinematics import (
    decompose_velocity_gradient,
    from_openfoam_grad,
    nondimensionalize_strain_rotation,
)
from src.physics.turbulence.pope_basis import (
    compute_pope_invariants,
    compute_pope_tensor_basis,
    normalize_invariants,
)
from src.physics.turbulence.realizability import project_realizable


@dataclass
class TurbulenceCase:
    """Single RANS-to-DNS turbulence closure flow case (e.g., square duct at fixed Re)."""

    name: str
    reynolds: float
    grad_u: np.ndarray  # (N, 3, 3) in Pope/Ling convention dU_i / dx_j
    k: np.ndarray  # (N,)
    epsilon: np.ndarray  # (N,)
    b_ref: np.ndarray  # (N, 3, 3) DNS/LES Reynolds stress anisotropy tensor
    coords: np.ndarray | None = None  # optional (N, 2) or (N, 3) spatial coordinates
    grid_shape: tuple[int, int] | None = None  # optional (ny, nz) for 2D duct cross-sections

    @property
    def n_points(self) -> int:
        return int(self.grad_u.shape[0])


def load_npz_case(
    path: str | Path,
    reynolds: float | None = None,
    openfoam_grad: bool = False,
) -> TurbulenceCase:
    """Load a preprocessed RANS/DNS case from an ``.npz`` archive.

    Expected keys: ``grad_u`` (N, 3, 3), ``k`` (N,), ``epsilon`` (N,), ``b_ref`` (N, 3, 3).
    Optional keys: ``coords``, ``reynolds``, ``grid_shape``, ``name``.
    """
    npz_path = Path(path)
    if not npz_path.exists():
        raise FileNotFoundError(f"Turbulence dataset file not found: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as data:
        required = ("grad_u", "k", "epsilon", "b_ref")
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"Missing required keys {missing} in {npz_path}")

        grad_u = np.asarray(data["grad_u"], dtype=np.float64)
        if openfoam_grad:
            grad_u = np.swapaxes(grad_u, -1, -2)

        k = np.asarray(data["k"], dtype=np.float64).ravel()
        epsilon = np.asarray(data["epsilon"], dtype=np.float64).ravel()
        b_ref = np.asarray(data["b_ref"], dtype=np.float64)

        coords = np.asarray(data["coords"], dtype=np.float64) if "coords" in data else None
        grid_shape = (
            tuple(int(v) for v in data["grid_shape"]) if "grid_shape" in data else None
        )
        re_val = (
            float(reynolds)
            if reynolds is not None
            else float(data["reynolds"].item())
            if "reynolds" in data
            else 0.0
        )
        name = str(data["name"].item()) if "name" in data else npz_path.stem

    return TurbulenceCase(
        name=name,
        reynolds=re_val,
        grad_u=grad_u,
        k=k,
        epsilon=epsilon,
        b_ref=b_ref,
        coords=coords,
        grid_shape=grid_shape,
    )


def generate_synthetic_square_duct_case(
    reynolds: float,
    grid_size: int = 48,
    seed: int = 0,
) -> TurbulenceCase:
    """Generate a physically structured 3D fully-developed square-duct RANS/DNS benchmark case.

    Constructs an 8-fold symmetric duct cross-section (y, z) in [-1, 1]^2 with:
      - Re-dependent turbulent axial velocity U_x(y, z) and 8-vortex secondary motion (V, W),
      - Wall-peaked turbulent kinetic energy k(y, z) and dissipation epsilon(y, z),
      - Strictly realizable nonlinear ground-truth anisotropy b_ref derived from an
        anisotropic Pope (1975) constitutive law exhibiting normal-stress differences
        (b_22 - b_33 != 0) that Boussinesq cannot reproduce.
    """
    rng = np.random.default_rng(seed + int(round(reynolds)))
    # Avoid exact wall singularity where k = eps = 0 by placing cell centers inside (-1, 1)
    margin = 1.0 / (grid_size + 1)
    axis = np.linspace(-1.0 + margin, 1.0 - margin, grid_size, dtype=np.float64)
    yy, zz = np.meshgrid(axis, axis, indexing="ij")
    dy = float(axis[1] - axis[0])
    dz = dy

    # Wall distance proxy for square duct [-1, 1]^2
    wy = np.maximum(1.0 - yy**2, 1e-4)
    wz = np.maximum(1.0 - zz**2, 1e-4)
    wall_factor = wy * wz

    # Higher Re produces a fuller turbulent axial velocity profile
    power = 0.24 - 0.03 * np.log10(max(reynolds, 500.0) / 1000.0)
    u_x = (wall_factor**power) * (1.0 + 0.08 * np.cos(0.5 * np.pi * yy) * np.cos(0.5 * np.pi * zz))
    u_x = u_x / np.mean(u_x)

    # Weak 8-vortex Prandtl secondary flow (~1.5% of bulk velocity) from streamfunction psi_sec
    sec_amp = 0.015 * (1.0 + 0.1 * np.log10(max(reynolds, 500.0) / 2000.0))
    psi_sec = sec_amp * (wy**2) * (wz**2) * (yy**2 - zz**2) * yy * zz
    # V = d(psi_sec)/dz, W = -d(psi_sec)/dy -> divergence-free in (y, z)
    u_y = np.gradient(psi_sec, dz, axis=1)
    u_z = -np.gradient(psi_sec, dy, axis=0)

    # 3D velocity gradient grad_u[..., i, j] = dU_i / dx_j with fully-developed d/dx = 0
    n_pts = grid_size * grid_size
    grad_u = np.zeros((grid_size, grid_size, 3, 3), dtype=np.float64)
    grad_u[:, :, 0, 1] = np.gradient(u_x, dy, axis=0)
    grad_u[:, :, 0, 2] = np.gradient(u_x, dz, axis=1)
    grad_u[:, :, 1, 1] = np.gradient(u_y, dy, axis=0)
    grad_u[:, :, 1, 2] = np.gradient(u_y, dz, axis=1)
    grad_u[:, :, 2, 1] = np.gradient(u_z, dy, axis=0)
    grad_u[:, :, 2, 2] = np.gradient(u_z, dz, axis=1)

    # Physically plausible wall-peaked k and epsilon fields
    shear_mag = np.sqrt(grad_u[:, :, 0, 1] ** 2 + grad_u[:, :, 0, 2] ** 2)
    dist_wall = np.minimum(1.0 - np.abs(yy), 1.0 - np.abs(zz))
    k_field = 0.012 * (0.25 + 1.8 * np.exp(-5.0 * dist_wall)) * (0.4 + wall_factor**0.4)
    eps_field = (0.09 * (k_field**1.5) / np.maximum(0.18 * dist_wall, 0.025)) * (
        0.7 + 0.15 * np.tanh(shear_mag)
    )

    grad_t = torch.tensor(grad_u.reshape(n_pts, 3, 3), dtype=torch.float64)
    k_t = torch.tensor(k_field.ravel(), dtype=torch.float64)
    eps_t = torch.tensor(eps_field.ravel(), dtype=torch.float64)

    s_t, r_t = decompose_velocity_gradient(grad_t, enforce_traceless_s=True)
    s_hat, r_hat = nondimensionalize_strain_rotation(
        s_t, r_t, k_t, eps_t, scaling="ling2016", max_norm=6.0
    )
    inv = compute_pope_invariants(s_hat, r_hat)
    basis = compute_pope_tensor_basis(s_hat, r_hat)

    # Known nonlinear anisotropic constitutive law (Pope 1975 / Shih-like quadratic terms):
    # Creates strong normal-stress anisotropy b_22 - b_33 via T^(2), T^(3), T^(4).
    lam1 = inv[:, 0]
    lam2 = inv[:, 1]
    denom = 1.0 + 0.35 * lam1 - 0.25 * lam2
    re_mod = 1.0 + 0.05 * np.log(max(reynolds, 500.0) / 2000.0)

    g = torch.zeros((n_pts, 10), dtype=torch.float64)
    g[:, 0] = (-0.095 * re_mod) / denom
    g[:, 1] = 0.065 / (denom**1.2)
    g[:, 2] = 0.045 / (denom**1.3)
    g[:, 3] = -0.055 / (denom**1.2)
    g[:, 5] = 0.010 / (denom**1.5)

    b_raw = torch.einsum("ni,nijm->njm", g, basis)
    # Add tiny realistic DNS sampling noise (symmetric, trace-free)
    noise = torch.tensor(rng.normal(0.0, 1.5e-3, size=(n_pts, 3, 3)), dtype=torch.float64)
    noise = 0.5 * (noise + noise.transpose(-1, -2))
    eye = torch.eye(3, dtype=torch.float64)
    tr_n = torch.diagonal(noise, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    noise = noise - (tr_n / 3.0) * eye
    b_ref = project_realizable(b_raw + noise)

    coords = np.stack([yy.ravel(), zz.ravel()], axis=1)
    return TurbulenceCase(
        name=f"synthetic_duct_Re{int(round(reynolds))}",
        reynolds=float(reynolds),
        grad_u=grad_u.reshape(n_pts, 3, 3),
        k=k_field.ravel(),
        epsilon=eps_field.ravel(),
        b_ref=b_ref.numpy(),
        coords=coords,
        grid_shape=(grid_size, grid_size),
    )


def prepare_tbnn_features(
    cases: list[TurbulenceCase],
    scaling: str = "ling2016",
    invariant_norm: str = "rational",
    max_norm: float | None = 10.0,
    openfoam_grad: bool = False,
    standardize: bool = True,
    standardize_stats: dict[str, list[float]] | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[TensorDataset, dict[str, Any]]:
    """Convert TurbulenceCase list into normalized Pope invariants, tensor basis, and targets.

    Returns:
        (TensorDataset(invariants, tensor_basis, b_ref, k), feature_stats)
    """
    if not cases:
        raise ValueError("Expected at least one TurbulenceCase.")

    grad_u = torch.tensor(
        np.concatenate([c.grad_u for c in cases], axis=0), dtype=torch.float64
    )
    if openfoam_grad:
        grad_u = from_openfoam_grad(grad_u)
    k = torch.tensor(np.concatenate([c.k for c in cases], axis=0), dtype=torch.float64)
    eps = torch.tensor(np.concatenate([c.epsilon for c in cases], axis=0), dtype=torch.float64)
    b_ref = torch.tensor(np.concatenate([c.b_ref for c in cases], axis=0), dtype=torch.float64)

    s_t, r_t = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
    s_hat, r_hat = nondimensionalize_strain_rotation(
        s_t, r_t, k, eps, scaling=scaling, max_norm=max_norm
    )

    raw_inv = compute_pope_invariants(s_hat, r_hat)
    inv_scaled = normalize_invariants(raw_inv, mode=invariant_norm)
    basis = compute_pope_tensor_basis(s_hat, r_hat)

    if standardize:
        if standardize_stats is None:
            mean = inv_scaled.mean(dim=0)
            std = inv_scaled.std(dim=0).clamp_min(1e-6)
            stats: dict[str, Any] = {
                "mean": [float(v) for v in mean.tolist()],
                "std": [float(v) for v in std.tolist()],
            }
        else:
            mean = torch.tensor(standardize_stats["mean"], dtype=torch.float64)
            std = torch.tensor(standardize_stats["std"], dtype=torch.float64).clamp_min(1e-6)
            stats = dict(standardize_stats)
        inv_final = (inv_scaled - mean) / std
    else:
        inv_final = inv_scaled
        stats = {"mean": [0.0] * 5, "std": [1.0] * 5}

    dataset = TensorDataset(
        inv_final.to(dtype=dtype),
        basis.to(dtype=dtype),
        b_ref.to(dtype=dtype),
        k.to(dtype=dtype),
    )
    return dataset, stats
