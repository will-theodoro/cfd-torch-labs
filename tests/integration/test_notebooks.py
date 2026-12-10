"""Automated structure, hygiene, syntax, and execution tests for notebooks/*.ipynb."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"

EXPECTED_NOTEBOOKS = [
    "01_pinn_cavity_kovasznay_ghia1982.ipynb",
    "02_pope_basis_so3_and_lumley_realizability.ipynb",
    "03_ling2016_tbnn_classic_square_duct.ipynb",
    "04_square_duct_dns_aposteriori_and_uq.ipynb",
    "05_multigeometry_lgo_and_wu2019_optimal_nut.ipynb",
    "06_openfoam_and_rust_deployment_bridge.ipynb",
    "07_aposteriori_rans_solver_and_stability.ipynb",
    "08_custom_closure_and_hydra_benchmark_guide.ipynb",
    "09_pinn_streamfunction_and_cavity_re400.ipynb",
]


def _exec_notebook(nb_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Execute all code cells of a notebook in an isolated namespace with Agg backend."""
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    monkeypatch.chdir(REPO_ROOT)

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns: dict[str, object] = {"__name__": "__main__"}
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        # Skip Jupyter line magics if present
        clean_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith("%")]
        code_str = "\n".join(clean_lines)
        try:
            exec(compile(code_str, f"{nb_path.name}:cell[{idx}]", "exec"), ns)
        finally:
            plt.close("all")


def test_all_notebooks_valid_nbformat_clean_outputs_and_syntax() -> None:
    """Every notebook must be clean nbformat v4, syntactically valid, and free of OS paths."""
    for fname in EXPECTED_NOTEBOOKS:
        nb_path = NOTEBOOKS_DIR / fname
        assert nb_path.exists(), f"Missing expected notebook: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb.get("nbformat") == 4
        cells = nb.get("cells", [])
        assert len(cells) >= 4

        for idx, cell in enumerate(cells):
            src = "".join(cell.get("source", []))
            assert "C:\\" not in src and "c:\\" not in src, (
                f"Hardcoded Windows path found in {fname} cell {idx}"
            )
            if cell.get("cell_type") == "code":
                assert cell.get("outputs") == [], (
                    f"Notebook {fname} cell {idx} must have stripped outputs before commit."
                )
                clean_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith("%")]
                ast.parse("\n".join(clean_lines), filename=f"{fname}:cell[{idx}]")


@pytest.mark.parametrize(
    "nb_name",
    [
        "02_pope_basis_so3_and_lumley_realizability.ipynb",
        "06_openfoam_and_rust_deployment_bridge.ipynb",
        "07_aposteriori_rans_solver_and_stability.ipynb",
        "08_custom_closure_and_hydra_benchmark_guide.ipynb",
    ],
)
def test_zero_download_notebooks_execute_cleanly(
    nb_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Execute zero-download notebooks end-to-end in CI so they never silently bit-rot."""
    _exec_notebook(NOTEBOOKS_DIR / nb_name, monkeypatch)


def test_visualization_modules_preserve_jupyter_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Importing visualization helpers inside Jupyter/IPython must not force non-interactive Agg."""
    import importlib
    import sys
    import types

    import src.utils.tbnn_visualization as tbnn_vis
    import src.utils.visualization as vis

    calls: list[str] = []
    monkeypatch.setitem(sys.modules, "ipykernel", types.ModuleType("ipykernel"))
    monkeypatch.setattr(matplotlib, "use", lambda backend, *a, **kw: calls.append(str(backend)))

    importlib.reload(vis)
    importlib.reload(tbnn_vis)
    assert calls == [], f"Visualization modules overrode Jupyter backend via matplotlib.use({calls})"
