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
from src.physics.turbulence.wu2018_invariants import (
    compute_wu2018_invariants,
    nondimensionalize_pressure_tke_gradients,
)

_DEGENERATE_STD_TOL: float = 1e-6


def sanitize_standardize_std(
    std: torch.Tensor,
    tol: float = _DEGENERATE_STD_TOL,
) -> torch.Tensor:
    """Replace degenerate/near-zero std (<= tol) with 1.0 to avoid 1e6 noise amplification."""
    return torch.where(std <= tol, torch.ones_like(std), std)


@dataclass
class TurbulenceCase:
    """Single RANS-to-DNS turbulence closure flow case (e.g., square duct at fixed Re)."""

    name: str
    reynolds: float
    grad_u: np.ndarray  # (N, 3, 3) in Pope/Ling convention dU_i / dx_j
    k: np.ndarray  # (N,)
    epsilon: np.ndarray  # (N,)
    b_ref: np.ndarray  # (N, 3, 3) DNS/LES Reynolds stress anisotropy tensor
    grad_p: np.ndarray | None = None  # (N, 3) mean pressure gradient (required for Wu 2018)
    grad_k: np.ndarray | None = None  # (N, 3) TKE gradient (required for Wu 2018)
    u_mean: np.ndarray | None = None  # (N, 3) mean velocity field
    nu: float | None = None  # kinematic viscosity (used by a posteriori solver)
    coords: np.ndarray | None = None  # optional (N, 2) or (N, 3) spatial coordinates
    grid_shape: tuple[int, int] | None = None  # optional (ny, nz) for 2D duct cross-sections
    geometry: str = "unknown"  # physical flow family (e.g., square_duct, periodic_hills, ...)
    wall_dist: np.ndarray | None = None  # optional (N,) wall distance d_w
    nut_rans: np.ndarray | None = None  # optional (N,) baseline RANS eddy viscosity (e.g. SST)
    k_ref: np.ndarray | None = None  # optional (N,) DNS/LES turbulent kinetic energy
    u_ref: np.ndarray | None = None  # optional (N, 3) DNS/LES mean velocity (U, V, W)

    @property
    def n_points(self) -> int:
        return int(self.grad_u.shape[0])


def validate_physical_split(
    train_cases: list[TurbulenceCase],
    val_cases: list[TurbulenceCase],
    test_cases: list[TurbulenceCase],
    protocol: str = "leave_re_out",
) -> None:
    """Validate strictly physical dataset splits without leakage across train/val/test.

    Args:
        protocol: ``"leave_re_out"`` forbids case-name overlap between splits;
            ``"leave_geometry_out"`` additionally forbids ANY test geometry family from
            appearing in ``train_cases`` or ``val_cases``.
    """
    if protocol not in ("leave_re_out", "leave_geometry_out"):
        raise ValueError(
            f"Unknown split_protocol {protocol!r}. Expected 'leave_re_out' or 'leave_geometry_out'."
        )
    train_names = {c.name for c in train_cases}
    val_names = {c.name for c in val_cases}
    test_names = {c.name for c in test_cases}

    if train_names & test_names:
        raise ValueError(f"Case leakage detected between train and test: {sorted(train_names & test_names)}")
    if val_names & test_names:
        raise ValueError(f"Case leakage detected between val and test: {sorted(val_names & test_names)}")
    if train_names & val_names:
        raise ValueError(f"Case leakage detected between train and val: {sorted(train_names & val_names)}")

    if protocol == "leave_geometry_out":
        train_geoms = {c.geometry for c in train_cases}
        val_geoms = {c.geometry for c in val_cases}
        test_geoms = {c.geometry for c in test_cases}
        if "unknown" in test_geoms:
            raise ValueError(
                "leave_geometry_out requires every test case to carry a valid geometry label."
            )
        overlap_train = train_geoms & test_geoms
        overlap_val = val_geoms & test_geoms
        if overlap_train or overlap_val:
            raise ValueError(
                "Leave-Geometry-Out violation: test geometries "
                f"{sorted(overlap_train | overlap_val)} also appear in train/val splits."
            )


def compute_geometry_sample_weights(cases: list[TurbulenceCase]) -> torch.Tensor:
    """Compute per-cell inverse-geometry-frequency weights so every geometry contributes equally."""
    counts_by_geom: dict[str, int] = {}
    for c in cases:
        counts_by_geom[c.geometry] = counts_by_geom.get(c.geometry, 0) + c.n_points
    weights_list: list[np.ndarray] = []
    for c in cases:
        w = 1.0 / max(counts_by_geom[c.geometry], 1)
        weights_list.append(np.full(c.n_points, w, dtype=np.float64))
    return torch.tensor(np.concatenate(weights_list, axis=0), dtype=torch.float64)


def load_npz_case(
    path: str | Path,
    reynolds: float | None = None,
    openfoam_grad: bool = False,
) -> TurbulenceCase:
    """Load a preprocessed RANS/DNS case from an ``.npz`` archive.

    Required keys: ``grad_u`` (N, 3, 3), ``k`` (N,), ``epsilon`` (N,), ``b_ref`` (N, 3, 3).
    Optional keys: ``grad_p`` (N, 3), ``grad_k`` (N, 3), ``u_mean`` (N, 3), ``nu``,
    ``coords``, ``reynolds``, ``grid_shape``, ``name``.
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
        if grad_u.ndim == 2 and grad_u.shape[1] == 9:
            grad_u = grad_u.reshape(-1, 3, 3)
        if openfoam_grad:
            grad_u = np.swapaxes(grad_u, -1, -2)

        k = np.asarray(data["k"], dtype=np.float64).ravel()
        epsilon = np.asarray(data["epsilon"], dtype=np.float64).ravel()
        b_ref = np.asarray(data["b_ref"], dtype=np.float64)
        if b_ref.ndim == 2 and b_ref.shape[1] == 9:
            b_ref = b_ref.reshape(-1, 3, 3)

        grad_p = np.asarray(data["grad_p"], dtype=np.float64) if "grad_p" in data else None
        grad_k = np.asarray(data["grad_k"], dtype=np.float64) if "grad_k" in data else None
        u_mean = np.asarray(data["u_mean"], dtype=np.float64) if "u_mean" in data else None
        nu = float(data["nu"].item()) if "nu" in data else None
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
        geometry = (
            str(data["geometry"].item())
            if "geometry" in data
            else npz_path.parent.name or "unknown"
        )
        wall_dist = (
            np.asarray(data["wall_dist"], dtype=np.float64).ravel()
            if "wall_dist" in data
            else None
        )
        nut_rans = (
            np.asarray(data["nut_rans"], dtype=np.float64).ravel()
            if "nut_rans" in data
            else None
        )
        k_ref = (
            np.asarray(data["k_ref"], dtype=np.float64).ravel()
            if "k_ref" in data
            else None
        )
        u_ref = np.asarray(data["u_ref"], dtype=np.float64) if "u_ref" in data else None

    return TurbulenceCase(
        name=name,
        reynolds=re_val,
        grad_u=grad_u,
        k=k,
        epsilon=epsilon,
        b_ref=b_ref,
        grad_p=grad_p,
        grad_k=grad_k,
        u_mean=u_mean,
        nu=nu,
        coords=coords,
        grid_shape=grid_shape,
        geometry=geometry,
        wall_dist=wall_dist,
        nut_rans=nut_rans,
        k_ref=k_ref,
        u_ref=u_ref,
    )


def generate_synthetic_square_duct_case(
    reynolds: float,
    grid_size: int = 48,
    seed: int = 0,
) -> TurbulenceCase:
    """Generate a physically structured 3D fully-developed square-duct RANS/DNS benchmark case.

    Constructs an 8-fold symmetric duct cross-section (y, z) in [-1, 1]^2 with:
      - Re-dependent turbulent axial velocity U_x(y, z) and 8-vortex secondary motion (V, W),
      - Wall-peaked turbulent kinetic energy k(y, z), dissipation epsilon(y, z), grad_k, grad_p,
      - Strictly realizable nonlinear ground-truth anisotropy b_ref driven by both
        Pope (1975) strain/rotation invariants and Wu (2018) pressure/TKE gradient effects.
    """
    rng = np.random.default_rng(seed + int(round(reynolds)))
    # Wall-aligned grid [-1, 1]^2 so array boundary nodes coincide exactly with no-slip walls
    axis = np.linspace(-1.0, 1.0, grid_size, dtype=np.float64)
    yy, zz = np.meshgrid(axis, axis, indexing="ij")
    dy = float(axis[1] - axis[0])
    dz = dy

    wy = np.maximum(1.0 - yy**2, 1e-4)
    wz = np.maximum(1.0 - zz**2, 1e-4)
    wall_factor = wy * wz

    # Bulk velocity U_b = 1.0, half-width h = 1.0, hydraulic diameter D_h = 2h = 2.0
    nu = 2.0 / max(reynolds, 100.0)
    power = 0.24 - 0.03 * np.log10(max(reynolds, 500.0) / 1000.0)
    u_x = (wall_factor**power) * (1.0 + 0.08 * np.cos(0.5 * np.pi * yy) * np.cos(0.5 * np.pi * zz))
    u_x = u_x / np.mean(u_x)

    # Weak 8-vortex Prandtl secondary flow (~1.5% of bulk velocity)
    sec_amp = 0.015 * (1.0 + 0.1 * np.log10(max(reynolds, 500.0) / 2000.0))
    psi_sec = sec_amp * (wy**2) * (wz**2) * (yy**2 - zz**2) * yy * zz
    u_y = np.gradient(psi_sec, dz, axis=1)
    u_z = -np.gradient(psi_sec, dy, axis=0)

    n_pts = grid_size * grid_size
    grad_u = np.zeros((grid_size, grid_size, 3, 3), dtype=np.float64)
    grad_u[:, :, 0, 1] = np.gradient(u_x, dy, axis=0)
    grad_u[:, :, 0, 2] = np.gradient(u_x, dz, axis=1)
    grad_u[:, :, 1, 1] = np.gradient(u_y, dy, axis=0)
    grad_u[:, :, 1, 2] = np.gradient(u_y, dz, axis=1)
    grad_u[:, :, 2, 1] = np.gradient(u_z, dy, axis=0)
    grad_u[:, :, 2, 2] = np.gradient(u_z, dz, axis=1)

    shear_mag = np.sqrt(grad_u[:, :, 0, 1] ** 2 + grad_u[:, :, 0, 2] ** 2)
    dist_wall = np.minimum(1.0 - np.abs(yy), 1.0 - np.abs(zz))
    k_field = 0.012 * (0.25 + 1.8 * np.exp(-5.0 * dist_wall)) * (0.4 + wall_factor**0.4)
    eps_field = (0.09 * (k_field**1.5) / np.maximum(0.18 * dist_wall, 0.025)) * (
        0.7 + 0.15 * np.tanh(shear_mag)
    )

    # Mean pressure gradient: constant streamwise driving gradient dP/dx + cross-sectional variation
    dp_dx = -0.008 * (2000.0 / max(reynolds, 500.0)) ** 0.25
    p_cross = -0.25 * k_field + 0.002 * (yy**2 * zz**2)
    grad_p = np.zeros((grid_size, grid_size, 3), dtype=np.float64)
    grad_p[:, :, 0] = dp_dx
    grad_p[:, :, 1] = np.gradient(p_cross, dy, axis=0)
    grad_p[:, :, 2] = np.gradient(p_cross, dz, axis=1)

    # TKE gradient (d/dx = 0 in fully developed duct)
    grad_k = np.zeros((grid_size, grid_size, 3), dtype=np.float64)
    grad_k[:, :, 1] = np.gradient(k_field, dy, axis=0)
    grad_k[:, :, 2] = np.gradient(k_field, dz, axis=1)

    u_mean = np.stack([u_x, u_y, u_z], axis=-1)

    grad_t = torch.tensor(grad_u.reshape(n_pts, 3, 3), dtype=torch.float64)
    k_t = torch.tensor(k_field.ravel(), dtype=torch.float64)
    eps_t = torch.tensor(eps_field.ravel(), dtype=torch.float64)
    grad_p_t = torch.tensor(grad_p.reshape(n_pts, 3), dtype=torch.float64)
    grad_k_t = torch.tensor(grad_k.reshape(n_pts, 3), dtype=torch.float64)
    u_mean_t = torch.tensor(u_mean.reshape(n_pts, 3), dtype=torch.float64)

    s_t, r_t = decompose_velocity_gradient(grad_t, enforce_traceless_s=True)
    s_hat, r_hat = nondimensionalize_strain_rotation(
        s_t, r_t, k_t, eps_t, scaling="ling2016", max_norm=10.0
    )
    a_p, a_k = nondimensionalize_pressure_tke_gradients(
        grad_p_t, grad_k_t, k_t, eps_t, u_mean=u_mean_t, grad_u=grad_t
    )
    inv_pope = compute_pope_invariants(s_hat, r_hat)
    inv_wu = compute_wu2018_invariants(s_hat, r_hat, a_p, a_k)
    basis = compute_pope_tensor_basis(s_hat, r_hat)

    # Known nonlinear anisotropic constitutive law with subtle wall-gradient sensitivity (tr(A_k^2))
    lam1 = inv_pope[:, 0]
    lam2 = inv_pope[:, 1]
    ak_sq = -inv_wu[:, 4]  # -tr(A_k^2) = 2 ||grad_k_hat||^2 >= 0
    denom = 1.0 + 0.35 * lam1 - 0.25 * lam2
    re_mod = 1.0 + 0.05 * np.log(max(reynolds, 500.0) / 2000.0)

    g = torch.zeros((n_pts, 10), dtype=torch.float64)
    g[:, 0] = (-0.095 * re_mod) / denom
    g[:, 1] = (0.065 + 0.015 * ak_sq) / (denom**1.2)
    g[:, 2] = (0.045 + 0.010 * ak_sq) / (denom**1.3)
    g[:, 3] = (-0.055 - 0.010 * ak_sq) / (denom**1.2)
    g[:, 5] = 0.010 / (denom**1.5)

    b_raw = torch.einsum("ni,nijm->njm", g, basis)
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
        grad_p=grad_p.reshape(n_pts, 3),
        grad_k=grad_k.reshape(n_pts, 3),
        u_mean=u_mean.reshape(n_pts, 3),
        nu=nu,
        coords=coords,
        grid_shape=(grid_size, grid_size),
        geometry="square_duct",
    )


def prepare_tbnn_features(
    cases: list[TurbulenceCase],
    scaling: str = "ling2016",
    invariant_set: str = "pope5",
    invariant_norm: str = "rational",
    max_norm: float | None = 10.0,
    openfoam_grad: bool = False,
    standardize: bool = True,
    standardize_stats: dict[str, list[float]] | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[TensorDataset, dict[str, Any]]:
    """Convert TurbulenceCase list into normalized invariants (5 or 47), tensor basis, and targets.

    Args:
        invariant_set: ``"pope5"`` (Ling 2016: 5 invariants) or
            ``"wu47"`` (Wu, Xiao & Paterson 2018: 47 invariants using grad_p and grad_k).

    Returns:
        (TensorDataset(invariants, tensor_basis, b_ref, k), feature_stats)
    """
    if not cases:
        raise ValueError("Expected at least one TurbulenceCase.")
    if invariant_set not in ("pope5", "wu47"):
        raise ValueError(f"invariant_set must be 'pope5' or 'wu47', got {invariant_set!r}")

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

    if invariant_set == "pope5":
        raw_inv = compute_pope_invariants(s_hat, r_hat)
    else:
        if any(c.grad_p is None or c.grad_k is None for c in cases):
            raise ValueError(
                "invariant_set='wu47' requires grad_p and grad_k on every TurbulenceCase."
            )
        grad_p = torch.tensor(
            np.concatenate([c.grad_p for c in cases if c.grad_p is not None], axis=0),
            dtype=torch.float64,
        )
        grad_k = torch.tensor(
            np.concatenate([c.grad_k for c in cases if c.grad_k is not None], axis=0),
            dtype=torch.float64,
        )
        u_mean: torch.Tensor | None = None
        if all(c.u_mean is not None for c in cases):
            u_mean = torch.tensor(
                np.concatenate([c.u_mean for c in cases if c.u_mean is not None], axis=0),
                dtype=torch.float64,
            )
        a_p, a_k = nondimensionalize_pressure_tke_gradients(
            grad_p, grad_k, k, eps, u_mean=u_mean, grad_u=grad_u
        )
        raw_inv = compute_wu2018_invariants(s_hat, r_hat, a_p, a_k)

    inv_scaled = normalize_invariants(raw_inv, mode=invariant_norm)
    basis = compute_pope_tensor_basis(s_hat, r_hat)
    n_inv = int(inv_scaled.shape[-1])

    if standardize:
        if standardize_stats is None:
            mean = inv_scaled.mean(dim=0)
            raw_std = inv_scaled.std(dim=0)
            std = sanitize_standardize_std(raw_std)
            stats: dict[str, Any] = {
                "invariant_set": invariant_set,
                "mean": [float(v) for v in mean.tolist()],
                "std": [float(v) for v in std.tolist()],
            }
        else:
            mean = torch.tensor(standardize_stats["mean"], dtype=torch.float64)
            std = sanitize_standardize_std(
                torch.tensor(standardize_stats["std"], dtype=torch.float64)
            )
            stats = dict(standardize_stats)
            stats["std"] = [float(v) for v in std.tolist()]
        inv_final = (inv_scaled - mean) / std
    else:
        inv_final = inv_scaled
        stats = {"invariant_set": invariant_set, "mean": [0.0] * n_inv, "std": [1.0] * n_inv}

    dataset = TensorDataset(
        inv_final.to(dtype=dtype),
        basis.to(dtype=dtype),
        b_ref.to(dtype=dtype),
        k.to(dtype=dtype),
    )
    return dataset, stats
