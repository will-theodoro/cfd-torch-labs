"""Realizability constraints, Lumley/Banerjee barycentric map, and Reynolds stress conversions.

References:
    - J. L. Lumley, "Computational modeling of turbulent flows", Adv. Appl. Mech. 18, 1978.
    - S. Banerjee, R. Krahl, F. Durst, and C. Zenger, "Presentation of anisotropy properties
      of turbulence, invariants versus eigenvalue approaches", J. Turbulence 8, N32, 2007.
"""

from __future__ import annotations

import math

import torch

_SQRT3_OVER_2 = math.sqrt(3.0) / 2.0


class _SymEigvalsh3x3(torch.autograd.Function):
    """Exact closed-form 3x3 symmetric eigensolver (Smith 1961 / Kopp 2008) with spectral backward.

    Eliminates PyTorch CUDA cuSOLVER ``syevjBatched`` workspace blowup (~265 KiB per 3x3 matrix,
    which reaches >4 GiB for a single 16k-cell validation batch) while preserving exact descending
    eigenvalues and NaN-free Cayley-Hamilton spectral projector gradients across distinct,
    axisymmetric (1C/2C), and degenerate isotropic (3C) states.
    """

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, a: torch.Tensor) -> torch.Tensor:
        orig_dtype = a.dtype
        work_dtype = torch.float32 if a.device.type == "mps" else torch.float64
        x = 0.5 * (a + a.transpose(-1, -2)).to(work_dtype)

        a00, a01, a02 = x[..., 0, 0], x[..., 0, 1], x[..., 0, 2]
        a11, a12, a22 = x[..., 1, 1], x[..., 1, 2], x[..., 2, 2]

        q = (a00 + a11 + a22) / 3.0
        d00, d11, d22 = a00 - q, a11 - q, a22 - q
        p2 = (
            d00 * d00 + d11 * d11 + d22 * d22 + 2.0 * (a01 * a01 + a02 * a02 + a12 * a12)
        ) / 6.0
        p = torch.sqrt(p2.clamp_min(0.0))

        iso_tol = 1.0e-15 if work_dtype == torch.float64 else 1.0e-7
        iso = p <= iso_tol
        p_safe = torch.where(iso, torch.ones_like(p), p)
        inv_p = 1.0 / p_safe

        b00, b11, b22 = d00 * inv_p, d11 * inv_p, d22 * inv_p
        b01, b02, b12 = a01 * inv_p, a02 * inv_p, a12 * inv_p
        det_b = (
            b00 * (b11 * b22 - b12 * b12)
            - b01 * (b01 * b22 - b12 * b02)
            + b02 * (b01 * b12 - b11 * b02)
        )
        r = (0.5 * det_b).clamp(-1.0, 1.0)
        phi = torch.acos(r) / 3.0
        cos_phi = torch.cos(phi)
        sin_phi = torch.sin(phi)

        # cos(phi + 2*pi/3) = -0.5*cos(phi) - (sqrt(3)/2)*sin(phi) (exact at phi=0 and pi/3)
        l1 = q + 2.0 * p * cos_phi
        l3 = q + 2.0 * p * (-0.5 * cos_phi - _SQRT3_OVER_2 * sin_phi)
        l2 = 3.0 * q - l1 - l3

        l1 = torch.where(iso, q, l1)
        l2 = torch.where(iso, q, l2)
        l3 = torch.where(iso, q, l3)
        eigs = torch.stack([l1, l2, l3], dim=-1)

        ctx.save_for_backward(x, eigs)
        ctx.orig_dtype = orig_dtype  # type: ignore[attr-defined]
        return eigs.to(orig_dtype)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, grad_eigs: torch.Tensor
    ) -> torch.Tensor:
        x, eigs = ctx.saved_tensors  # type: ignore[attr-defined]
        work_dtype = x.dtype
        g = grad_eigs.to(work_dtype)
        l1, l2, l3 = eigs[..., 0], eigs[..., 1], eigs[..., 2]
        g1, g2, g3 = g[..., 0], g[..., 1], g[..., 2]

        eye = torch.eye(3, device=x.device, dtype=work_dtype).expand_as(x)
        scale = (l1 - l3).clamp_min(1.0)
        tol = (1.0e-9 if work_dtype == torch.float64 else 1.0e-5) * scale

        d12 = l1 - l2
        d23 = l2 - l3
        d13 = l1 - l3
        deg12 = d12 <= tol
        deg23 = d23 <= tol
        iso = deg12 & deg23
        axi12 = deg12 & (~deg23)
        axi23 = (~deg12) & deg23

        m1 = x - l1.unsqueeze(-1).unsqueeze(-1) * eye
        m2 = x - l2.unsqueeze(-1).unsqueeze(-1) * eye
        m3 = x - l3.unsqueeze(-1).unsqueeze(-1) * eye

        # Distinct eigenvalues: Cayley-Hamilton rank-1 spectral projectors P_alpha
        den1 = torch.where(deg12 | iso, torch.ones_like(d12), d12 * d13)
        den2 = torch.where(deg12 | deg23, torch.ones_like(d12), (-d12) * d23)
        den3 = torch.where(deg23 | iso, torch.ones_like(d23), (-d13) * (-d23))
        p1 = (m2 @ m3) / den1.unsqueeze(-1).unsqueeze(-1)
        p2 = (m1 @ m3) / den2.unsqueeze(-1).unsqueeze(-1)
        p3 = (m1 @ m2) / den3.unsqueeze(-1).unsqueeze(-1)
        grad_distinct = (
            g1.unsqueeze(-1).unsqueeze(-1) * p1
            + g2.unsqueeze(-1).unsqueeze(-1) * p2
            + g3.unsqueeze(-1).unsqueeze(-1) * p3
        )

        # Axisymmetric l1 == l2 > l3: P3 = (X - l1 I)/(l3 - l1), P12 = I - P3
        den_a12 = torch.where(axi12, l3 - l1, torch.ones_like(d13))
        p3_a12 = m1 / den_a12.unsqueeze(-1).unsqueeze(-1)
        g12_avg = 0.5 * (g1 + g2)
        grad_a12 = (
            g12_avg.unsqueeze(-1).unsqueeze(-1) * (eye - p3_a12)
            + g3.unsqueeze(-1).unsqueeze(-1) * p3_a12
        )

        # Axisymmetric l1 > l2 == l3: P1 = (X - l3 I)/(l1 - l3), P23 = I - P1
        den_a23 = torch.where(axi23, l1 - l3, torch.ones_like(d13))
        p1_a23 = m3 / den_a23.unsqueeze(-1).unsqueeze(-1)
        g23_avg = 0.5 * (g2 + g3)
        grad_a23 = (
            g1.unsqueeze(-1).unsqueeze(-1) * p1_a23
            + g23_avg.unsqueeze(-1).unsqueeze(-1) * (eye - p1_a23)
        )

        # Isotropic l1 == l2 == l3: smooth subgradient ((g1 + g2 + g3) / 3) * I
        g_iso = ((g1 + g2 + g3) / 3.0).unsqueeze(-1).unsqueeze(-1) * eye

        grad_x = torch.where(
            iso.unsqueeze(-1).unsqueeze(-1),
            g_iso,
            torch.where(
                axi12.unsqueeze(-1).unsqueeze(-1),
                grad_a12,
                torch.where(axi23.unsqueeze(-1).unsqueeze(-1), grad_a23, grad_distinct),
            ),
        )
        grad_x = 0.5 * (grad_x + grad_x.transpose(-1, -2))
        return grad_x.to(ctx.orig_dtype)  # type: ignore[attr-defined]


def anisotropy_eigenvalues_analytical(b_tensor: torch.Tensor) -> torch.Tensor:
    """Closed-form 3x3 symmetric eigenvalues (descending) without cuSOLVER workspace bloat."""
    out: torch.Tensor = _SymEigvalsh3x3.apply(b_tensor)
    return out


def anisotropy_from_reynolds_stress(
    reynolds_stress: torch.Tensor,
    k: torch.Tensor | None = None,
    eps_floor: float = 1.0e-12,
) -> torch.Tensor:
    """Convert Reynolds stress tensor R_ij = <u'_i u'_j> to anisotropy b_ij = R_ij/(2k) - delta_ij/3."""
    k_val = (
        0.5 * torch.diagonal(reynolds_stress, dim1=-2, dim2=-1).sum(dim=-1) if k is None else k
    )
    k_safe = k_val.reshape(reynolds_stress.shape[:-2] + (1, 1)).clamp_min(eps_floor)
    eye = torch.eye(3, device=reynolds_stress.device, dtype=reynolds_stress.dtype)
    return reynolds_stress / (2.0 * k_safe) - (1.0 / 3.0) * eye


def reynolds_stress_from_anisotropy(
    b_tensor: torch.Tensor,
    k: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct Reynolds stress tensor <u'_i u'_j> = 2k (b_ij + delta_ij / 3)."""
    k_val = k.reshape(b_tensor.shape[:-2] + (1, 1))
    eye = torch.eye(3, device=b_tensor.device, dtype=b_tensor.dtype)
    return 2.0 * k_val * (b_tensor + (1.0 / 3.0) * eye)


def anisotropy_eigenvalues(b_tensor: torch.Tensor) -> torch.Tensor:
    """Return sorted eigenvalues (lambda_1 >= lambda_2 >= lambda_3) of symmetric b_ij.

    Symmetrizes the input explicitly to guard against floating-point asymmetry. On CUDA,
    uses the closed-form 3x3 symmetric eigensolver (:func:`anisotropy_eigenvalues_analytical`)
    to avoid PyTorch/cuSOLVER ``syevjBatched`` workspace blowup (~265 KiB per 3x3 matrix).
    """
    if b_tensor.device.type == "cuda":
        return anisotropy_eigenvalues_analytical(b_tensor)
    b_sym = 0.5 * (b_tensor + b_tensor.transpose(-1, -2))
    eigs_asc = torch.linalg.eigvalsh(b_sym)
    return torch.flip(eigs_asc, dims=(-1,))


def is_realizable(b_tensor: torch.Tensor, tol: float = 1.0e-6) -> torch.Tensor:
    """Boolean mask checking physical realizability: -1/3 - tol <= lambda_alpha <= 2/3 + tol."""
    eigs = anisotropy_eigenvalues(b_tensor)
    low_ok = eigs[..., -1] >= (-1.0 / 3.0 - tol)
    high_ok = eigs[..., 0] <= (2.0 / 3.0 + tol)
    return low_ok & high_ok


def realizability_violation_rate(b_tensor: torch.Tensor, tol: float = 1.0e-6) -> float:
    """Fraction of samples violating Reynolds stress realizability in [0, 1]."""
    valid = is_realizable(b_tensor, tol=tol)
    return float(1.0 - valid.to(torch.float64).mean().item())


def realizability_penalty_loss(b_tensor: torch.Tensor) -> torch.Tensor:
    """Differentiable hinge-quadratic penalty enforcing -1/3 <= lambda_alpha(b) <= 2/3."""
    eigs = anisotropy_eigenvalues(b_tensor)
    low_viol = torch.relu((-1.0 / 3.0) - eigs)
    high_viol = torch.relu(eigs - (2.0 / 3.0))
    return torch.mean(low_viol**2 + high_viol**2)


def project_realizable(b_tensor: torch.Tensor, eps: float = 1.0e-9) -> torch.Tensor:
    """Isotropically contract unrealizable anisotropy tensors back into the Lumley triangle.

    Scales b -> alpha * b (preserving eigenvectors, symmetry, and zero trace) whenever
    lambda_min < -1/3 or lambda_max > 2/3.
    """
    b_sym = 0.5 * (b_tensor + b_tensor.transpose(-1, -2))
    # Remove any numerical trace drift
    eye = torch.eye(3, device=b_tensor.device, dtype=b_tensor.dtype)
    tr_b = torch.diagonal(b_sym, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    b_dev = b_sym - (tr_b / 3.0) * eye

    eigs = anisotropy_eigenvalues(b_dev)
    lam_max = eigs[..., 0]
    lam_min = eigs[..., -1]

    alpha_low = torch.where(
        lam_min < (-1.0 / 3.0),
        (1.0 / 3.0) / (-lam_min).clamp_min(eps),
        torch.ones_like(lam_min),
    )
    alpha_high = torch.where(
        lam_max > (2.0 / 3.0),
        (2.0 / 3.0) / lam_max.clamp_min(eps),
        torch.ones_like(lam_max),
    )
    alpha = torch.minimum(alpha_low, alpha_high).clamp(min=0.0, max=1.0)
    return b_dev * alpha.unsqueeze(-1).unsqueeze(-1)


def soft_lumley_realizable_map(
    b_tensor: torch.Tensor,
    mode: str = "tanh",
    eps: float = 1.0e-12,
    smooth_beta: float | None = 20.0,
) -> torch.Tensor:
    """Smooth O(3)-equivariant hard realizability map into the open Lumley triangle.

    Symmetrizes ``b_tensor``, removes residual trace, evaluates ordered eigenvalues
    ``lambda_1 >= lambda_2 >= lambda_3`` via :func:`anisotropy_eigenvalues_analytical`,
    computes the Lumley radial factor ``r >= max(3 * max(-lambda_3, 0), 1.5 * max(lambda_1, 0))``
    (optionally smoothed with a zero-anchored LogSumExp upper bound), and applies an isotropic
    contraction ``b_real = alpha(r) * b_dev`` with ``alpha(r) = phi(r) / r`` satisfying
    ``lim_{r -> 0} alpha(r) = 1`` and ``alpha'(0) = 0``.

    Args:
        b_tensor: Input anisotropy tensor of shape ``(..., 3, 3)``.
        mode: Radial squashing profile ``phi(r)``:
            - ``"tanh"``: ``phi(r) = tanh(r)``, ``alpha(r) = tanh(r) / r``.
            - ``"rational"``: ``phi(r) = r / sqrt(1 + r^2)``, ``alpha(r) = 1 / sqrt(1 + r^2)``.
        eps: Non-negative numerical safeguard floor (default ``1e-12``).
        smooth_beta: Positive sharpness parameter for the zero-anchored LogSumExp upper bound
            ``r = (1 / beta) * log(exp(beta * a) + exp(beta * c) - 1)`` over
            ``a = 3 * max(-lambda_3, 0)`` and ``c = 1.5 * max(lambda_1, 0)``. Preserves
            ``r >= max(a, c)`` everywhere and ``r(0) = 0`` while removing the non-smooth
            ``max(a, c)`` corner at the 1C/2C boundary. Set to ``None`` for exact ``max(a, c)``.

    Returns:
        Strictly Lumley-realizable symmetric traceless tensor of shape ``(..., 3, 3)`` with
        the same dtype and device as ``b_tensor``.
    """
    if mode not in ("tanh", "rational"):
        raise ValueError(f"Unsupported mode {mode!r}. Choose from ('tanh', 'rational').")
    if eps < 0.0:
        raise ValueError(f"eps must be >= 0, got {eps}")
    if smooth_beta is not None and smooth_beta <= 0.0:
        raise ValueError(f"smooth_beta must be > 0 or None, got {smooth_beta}")

    orig_dtype = b_tensor.dtype
    work_dtype = torch.float32 if b_tensor.device.type == "mps" else torch.float64
    b_work = b_tensor.to(work_dtype)

    # Symmetrize and remove residual trace in high precision to preserve O(3) equivariance
    b_sym = 0.5 * (b_work + b_work.transpose(-1, -2))
    eye = torch.eye(3, device=b_work.device, dtype=work_dtype)
    tr_b = torch.diagonal(b_sym, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    b_dev = b_sym - (tr_b / 3.0) * eye

    # Ordered eigenvalues lambda_1 >= lambda_2 >= lambda_3 (tr = 0 => lambda_1 >= 0 >= lambda_3)
    eigs = anisotropy_eigenvalues_analytical(b_dev)
    a = 3.0 * torch.relu(-eigs[..., 2])
    c = 1.5 * torch.relu(eigs[..., 0])

    if smooth_beta is not None:
        beta = float(smooth_beta)
        # Zero-anchored shift-stabilized LogSumExp: (1/beta) * log(exp(beta*a) + exp(beta*c) - 1)
        # Satisfies r(0, 0) = 0 and r(a, c) >= max(a, c) for all a, c >= 0 without overflow.
        m = torch.maximum(a, c).detach()
        u = torch.expm1(beta * (a - m)) + torch.expm1(beta * (c - m)) - torch.expm1(-beta * m)
        r = m + torch.log1p(u) / beta
    else:
        r = torch.maximum(a, c)

    if mode == "tanh":
        small_thresh = max(1.0e-3 if work_dtype == torch.float64 else 1.0e-2, float(eps))
        is_small = r < small_thresh
        r_safe = torch.where(is_small, torch.ones_like(r), r)
        r2 = r * r
        # 6th-order even Taylor expansion: matches tanh(r)/r and derivatives to < 1e-19 at 1e-3
        alpha_small = 1.0 - r2 / 3.0 + (2.0 / 15.0) * (r2 * r2)
        alpha_large = torch.tanh(r_safe) / r_safe
        alpha = torch.where(is_small, alpha_small, alpha_large)
    else:
        alpha = 1.0 / torch.hypot(torch.ones_like(r), r)

    b_real = b_dev * alpha.unsqueeze(-1).unsqueeze(-1)
    return b_real.to(orig_dtype)


def barycentric_coordinates(b_tensor: torch.Tensor) -> torch.Tensor:
    """Compute Banerjee et al. (2007) barycentric coordinates (C_1c, C_2c, C_3c).

    Vertices:
      - 1-component (1C): (1, 0, 0)  <->  lambda = (2/3, -1/3, -1/3)
      - 2-component (2C): (0, 1, 0)  <->  lambda = (1/6,  1/6, -1/3)
      - 3-component (3C): (0, 0, 1)  <->  lambda = (0, 0, 0) (isotropic)
    """
    eigs = anisotropy_eigenvalues(b_tensor)
    lam1, lam2, lam3 = eigs[..., 0], eigs[..., 1], eigs[..., 2]
    c1c = lam1 - lam2
    c2c = 2.0 * (lam2 - lam3)
    c3c = 3.0 * lam3 + 1.0
    return torch.stack([c1c, c2c, c3c], dim=-1)


def barycentric_triangle_xy(b_tensor: torch.Tensor) -> torch.Tensor:
    """Map anisotropy tensor b_ij to 2D equilateral barycentric triangle coordinates (x_B, y_B).

    Triangle vertices:
      - x_2c = (0.0, 0.0)
      - x_1c = (1.0, 0.0)
      - x_3c = (0.5, sqrt(3)/2)
    """
    coords = barycentric_coordinates(b_tensor)
    c1c, c3c = coords[..., 0], coords[..., 2]
    x_b = c1c + 0.5 * c3c
    y_b = _SQRT3_OVER_2 * c3c
    return torch.stack([x_b, y_b], dim=-1)
