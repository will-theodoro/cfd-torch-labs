"""Cross-platform OpenFOAM ASCII field reader/writer (volScalar/Vector/Tensor/SymmTensor).

Pure Python + NumPy implementation that runs identically on Windows (including WSL2 mounts),
Linux, and macOS without requiring an OpenFOAM installation on the training machine.

Conventions:
  - OpenFOAM ``volSymmTensorField`` stores 6 components per cell in order:
    ``(xx xy xz yy yz zz)``.
  - OpenFOAM ``fvc::grad(U)`` stores ``dU_j / dx_i`` (transposed relative to Pope/Ling
    ``dU_i / dx_j``). Pass ``transpose_tensor=True`` when reading ``gradU``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

try:
    import cfd_kernels_rs as _rust_kernels  # type: ignore[import-not-found]
except ImportError:
    _rust_kernels = None


def has_rust_kernels() -> bool:
    """Return True when the optional compiled `cfd_kernels_rs` Rust wheel is installed."""
    return _rust_kernels is not None

_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_NONUNIFORM_RE = re.compile(
    r"internalField\s+nonuniform\s+List<(?P<kind>scalar|vector|tensor|symmTensor)>\s*"
    r"(?P<count>\d+)\s*\((?P<body>.*)\)\s*;",
    re.DOTALL,
)
_UNIFORM_RE = re.compile(
    r"internalField\s+uniform\s+(?P<value>\([^)]+\)|[^\s;]+)\s*;",
    re.DOTALL,
)
_C_MU = 0.09


def _strip_comments(text: str) -> str:
    text = _BLOCK_COMMENT_RE.sub("", text)
    return _LINE_COMMENT_RE.sub("", text)


def _voigt6_to_symm3x3(arr: np.ndarray) -> np.ndarray:
    """Convert OpenFOAM symmTensor (N, 6) [xx, xy, xz, yy, yz, zz] to (N, 3, 3)."""
    n = arr.shape[0]
    mat = np.zeros((n, 3, 3), dtype=np.float64)
    mat[:, 0, 0] = arr[:, 0]
    mat[:, 0, 1] = mat[:, 1, 0] = arr[:, 1]
    mat[:, 0, 2] = mat[:, 2, 0] = arr[:, 2]
    mat[:, 1, 1] = arr[:, 3]
    mat[:, 1, 2] = mat[:, 2, 1] = arr[:, 4]
    mat[:, 2, 2] = arr[:, 5]
    return mat


def _symm3x3_to_voigt6(mat: np.ndarray) -> np.ndarray:
    """Convert symmetric (N, 3, 3) tensor to OpenFOAM symmTensor (N, 6) [xx, xy, xz, yy, yz, zz]."""
    sym = 0.5 * (mat + np.swapaxes(mat, -1, -2))
    return np.stack(
        [
            sym[:, 0, 0],
            sym[:, 0, 1],
            sym[:, 0, 2],
            sym[:, 1, 1],
            sym[:, 1, 2],
            sym[:, 2, 2],
        ],
        axis=-1,
    )


def read_openfoam_internal_field(
    path: str | Path,
    n_cells_if_uniform: int | None = None,
    transpose_tensor: bool = False,
    use_rust: bool = True,
) -> np.ndarray:
    """Read an OpenFOAM ASCII ``internalField`` into a float64 NumPy array.

    Automatically accelerates parsing with the compiled ``cfd_kernels_rs`` Rust wheel
    when installed (unless ``use_rust=False``), falling back transparently to pure Python.
    """
    field_path = Path(path)
    if not field_path.exists():
        raise FileNotFoundError(f"OpenFOAM field file not found: {field_path}")

    if use_rust and _rust_kernels is not None:
        return np.asarray(
            _rust_kernels.read_openfoam_field(
                str(field_path),
                n_cells_if_uniform=n_cells_if_uniform,
                transpose_tensor=transpose_tensor,
            ),
            dtype=np.float64,
        )

    raw_text = field_path.read_text(encoding="utf-8", errors="replace")
    clean = _strip_comments(raw_text)

    match_non = _NONUNIFORM_RE.search(clean)
    if match_non is not None:
        kind = match_non.group("kind")
        count = int(match_non.group("count"))
        body = match_non.group("body").replace("(", " ").replace(")", " ")
        nums = np.fromstring(body, sep=" ", dtype=np.float64)

        width = {"scalar": 1, "vector": 3, "symmTensor": 6, "tensor": 9}[kind]
        expected = count * width
        if nums.size != expected:
            raise ValueError(
                f"Malformed OpenFOAM {kind} field in {field_path}: "
                f"expected {expected} floats, parsed {nums.size}."
            )

        if kind == "scalar":
            return nums
        if kind == "vector":
            return nums.reshape(count, 3)
        if kind == "symmTensor":
            return _voigt6_to_symm3x3(nums.reshape(count, 6))
        tensor = nums.reshape(count, 3, 3)
        return np.swapaxes(tensor, -1, -2) if transpose_tensor else tensor

    match_uni = _UNIFORM_RE.search(clean)
    if match_uni is not None:
        if n_cells_if_uniform is None:
            raise ValueError(
                f"Uniform OpenFOAM field {field_path} requires n_cells_if_uniform to expand."
            )
        val_str = match_uni.group("value").strip().strip("()")
        vals = np.fromstring(val_str, sep=" ", dtype=np.float64)
        if vals.size == 1:
            return np.full((n_cells_if_uniform,), vals[0], dtype=np.float64)
        if vals.size == 3:
            return np.broadcast_to(vals, (n_cells_if_uniform, 3)).copy()
        if vals.size == 6:
            return _voigt6_to_symm3x3(np.broadcast_to(vals, (n_cells_if_uniform, 6)))
        if vals.size == 9:
            tensor = np.broadcast_to(vals.reshape(3, 3), (n_cells_if_uniform, 3, 3)).copy()
            return np.swapaxes(tensor, -1, -2) if transpose_tensor else tensor
        raise ValueError(f"Unsupported uniform value width {vals.size} in {field_path}")

    raise ValueError(f"Could not locate ASCII internalField block in {field_path}")


def _foam_header(foam_class: str, object_name: str, location: str) -> str:
    return (
        "/*--------------------------------*- C++ -*----------------------------------*\\\n"
        "| Generated by cfd-torch-labs (PyTorch -> OpenFOAM ASCII Field Bridge)        |\n"
        "\\*---------------------------------------------------------------------------*/\n"
        "FoamFile\n"
        "{\n"
        "    version     2.0;\n"
        "    format      ascii;\n"
        f"    class       {foam_class};\n"
        f'    location    "{location}";\n'
        f"    object      {object_name};\n"
        "}\n"
        "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n\n"
    )


def write_openfoam_symm_tensor_field(
    tensor_3x3: np.ndarray,
    path: str | Path,
    object_name: str = "b_tbnn",
    dimensions: str = "[0 0 0 0 0 0 0]",
    location: str = "0",
    use_rust: bool = True,
) -> Path:
    """Write a symmetric (N, 3, 3) tensor field as an OpenFOAM ASCII ``volSymmTensorField``."""
    arr = np.asarray(tensor_3x3, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (3, 3):
        raise ValueError(f"Expected shape (N, 3, 3), got {arr.shape}")

    out_path = Path(path)
    if use_rust and _rust_kernels is not None:
        _rust_kernels.write_openfoam_symm_tensor(
            str(out_path),
            np.ascontiguousarray(arr, dtype=np.float64),
            object_name=object_name,
            dimensions=dimensions,
            location=location,
        )
        return out_path

    voigt = _symm3x3_to_voigt6(arr)
    n = voigt.shape[0]
    lines = [
        _foam_header("volSymmTensorField", object_name=object_name, location=location),
        f"dimensions      {dimensions};\n\n",
        f"internalField   nonuniform List<symmTensor>\n{n}\n(\n",
    ]
    lines.extend(
        f"({r[0]:.8e} {r[1]:.8e} {r[2]:.8e} {r[3]:.8e} {r[4]:.8e} {r[5]:.8e})\n" for r in voigt
    )
    lines.append(")\n;\n\nboundaryField\n{\n    \".*\"\n    {\n        type            zeroGradient;\n    }\n}\n")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return out_path


def write_openfoam_scalar_field(
    values: np.ndarray,
    path: str | Path,
    object_name: str = "nut_tbnn",
    dimensions: str = "[0 2 -1 0 0 0 0]",
    location: str = "0",
) -> Path:
    """Write a 1D scalar field (N,) as an OpenFOAM ASCII ``volScalarField``."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = arr.shape[0]
    lines = [
        _foam_header("volScalarField", object_name=object_name, location=location),
        f"dimensions      {dimensions};\n\n",
        f"internalField   nonuniform List<scalar>\n{n}\n(\n",
    ]
    lines.extend(f"{v:.8e}\n" for v in arr)
    lines.append(")\n;\n\nboundaryField\n{\n    \".*\"\n    {\n        type            zeroGradient;\n    }\n}\n")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return out_path


def load_openfoam_time_directory(
    time_dir: str | Path,
    transpose_grad_u: bool = True,
) -> dict[str, Any]:
    """Load RANS fields from an OpenFOAM ASCII time folder into NumPy arrays.

    Expects ``gradU`` (or ``grad(U)``), ``k``, and either ``epsilon`` or ``omega``.
    Optionally loads ``gradp``, ``gradk``, ``U``, and cell centers ``C``.
    """
    tdir = Path(time_dir)
    if not tdir.is_dir():
        raise FileNotFoundError(f"OpenFOAM time directory not found: {tdir}")

    grad_u_file = tdir / "gradU" if (tdir / "gradU").exists() else tdir / "grad(U)"
    grad_u = read_openfoam_internal_field(grad_u_file, transpose_tensor=transpose_grad_u)
    n_cells = grad_u.shape[0]

    k = read_openfoam_internal_field(tdir / "k", n_cells_if_uniform=n_cells)
    if (tdir / "epsilon").exists():
        epsilon = read_openfoam_internal_field(tdir / "epsilon", n_cells_if_uniform=n_cells)
    elif (tdir / "omega").exists():
        omega = read_openfoam_internal_field(tdir / "omega", n_cells_if_uniform=n_cells)
        epsilon = _C_MU * np.maximum(k, 1e-12) * np.maximum(omega, 1e-12)
    else:
        raise FileNotFoundError(f"Neither 'epsilon' nor 'omega' found in {tdir}")

    fields: dict[str, Any] = {
        "grad_u": grad_u,
        "k": k,
        "epsilon": epsilon,
    }
    for key, candidates in (
        ("grad_p", ("gradp", "grad(p)")),
        ("grad_k", ("gradk", "grad(k)")),
        ("u_mean", ("U",)),
        ("coords", ("C",)),
    ):
        for name in candidates:
            cand = tdir / name
            if cand.exists():
                fields[key] = read_openfoam_internal_field(cand, n_cells_if_uniform=n_cells)
                break

    return fields
