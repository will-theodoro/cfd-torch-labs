"""Reference CFD benchmarks for quantitative validation."""

from src.benchmarks.ghia1982 import (
    GHIA_REFERENCES,
    GhiaComparisonResult,
    GhiaReference,
    compute_streamfunction_on_grid,
    evaluate_against_ghia,
    get_ghia_reference,
    locate_primary_vortex,
)

__all__ = [
    "GHIA_REFERENCES",
    "GhiaComparisonResult",
    "GhiaReference",
    "compute_streamfunction_on_grid",
    "evaluate_against_ghia",
    "get_ghia_reference",
    "locate_primary_vortex",
]
