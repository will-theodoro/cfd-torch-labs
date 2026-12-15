"""Fast consistency checks for scientific documentation cards and model tables."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
README_PATH = REPO_ROOT / "README.md"
PROTOCOL_PATH = REPO_ROOT / "docs" / "PROTOCOL.md"
DATA_CARD_PATH = REPO_ROOT / "docs" / "DATA_CARD.md"
REPRODUCIBILITY_PATH = REPO_ROOT / "docs" / "REPRODUCIBILITY.md"

EXPLORATORY_SEEDS = {42, 123, 7, 2024, 99}

# Matches concrete repository paths like configs/.../foo.yaml, src/.../bar.py, scripts/.../baz.py
# while ignoring glob patterns (containing *) or placeholders (<...>).
_REPO_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])"
    r"((?:configs|src|scripts)/[A-Za-z0-9_./-]+\.(?:py|yaml|yml|md|json))"
)


def _extract_registered_models_table(reproducibility_text: str) -> str:
    """Return the Markdown text of the 'Registered Models Summary' section."""
    match = re.search(
        r"^##\s+Registered Models Summary\b(.*?)(?=^##\s+|\Z)",
        reproducibility_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert match is not None, (
        "docs/REPRODUCIBILITY.md is missing the '## Registered Models Summary' section."
    )
    return match.group(1)


def test_all_registered_models_documented_in_reproducibility() -> None:
    """Every non-test model in MODEL_REGISTRY must appear in docs/REPRODUCIBILITY.md."""
    import src.models.pinn  # noqa: F401
    import src.models.turbulence  # noqa: F401
    from src.core.registry import MODEL_REGISTRY

    repro_text = REPRODUCIBILITY_PATH.read_text(encoding="utf-8")
    table_section = _extract_registered_models_table(repro_text)

    # Extract backticked model names from the first column of Markdown table rows.
    documented_models = {
        m.group(1).strip()
        for m in re.finditer(r"^\|\s*`([^`]+)`\s*\|", table_section, flags=re.MULTILINE)
    }

    # Exclude any models dynamically registered by unit tests (e.g. test_* / dummy_*).
    production_models = [
        name
        for name in MODEL_REGISTRY.list()
        if not name.startswith(("test_", "_test_", "dummy_", "custom_test_"))
    ]
    assert production_models, "MODEL_REGISTRY returned no production models."

    missing = sorted(set(production_models) - documented_models)
    assert not missing, (
        f"Models in MODEL_REGISTRY missing from 'Registered Models Summary' table in "
        f"docs/REPRODUCIBILITY.md: {missing}"
    )


@pytest.mark.parametrize(
    "doc_path",
    [PROTOCOL_PATH, DATA_CARD_PATH],
    ids=["PROTOCOL.md", "DATA_CARD.md"],
)
def test_referenced_repo_paths_exist(doc_path: Path) -> None:
    """Every concrete configs/, src/, or scripts/ path cited in scientific cards must exist."""
    text = doc_path.read_text(encoding="utf-8")
    cited_paths = sorted(set(_REPO_PATH_RE.findall(text)))
    assert cited_paths, f"Expected concrete repository path citations in {doc_path.name}."

    missing = [rel for rel in cited_paths if not (REPO_ROOT / rel).exists()]
    assert not missing, f"{doc_path.name} references non-existent paths: {missing}"


def test_protocol_required_headers_and_status() -> None:
    """docs/PROTOCOL.md must declare status and all mandatory pre-registration headers."""
    text = PROTOCOL_PATH.read_text(encoding="utf-8")

    assert re.search(r"\bstatus:\s*(?:draft|frozen|amended)\b", text, flags=re.IGNORECASE), (
        "docs/PROTOCOL.md must contain a 'status:' field (e.g., 'status: draft')."
    )

    required_headers = [
        "Temporal Honesty",
        "Hypotheses",
        "Primary Metric",
        "Splits",
        "Statistics",
        "Exclusion",
        "Threats to Validity",
        "Deviations",
    ]
    headings = "\n".join(re.findall(r"^#{1,4}\s+.+$", text, flags=re.MULTILINE))
    missing_headers = [h for h in required_headers if h.lower() not in headings.lower()]
    assert not missing_headers, (
        f"docs/PROTOCOL.md is missing required section headers: {missing_headers}"
    )


def test_protocol_confirmatory_seeds_power_and_disjointness() -> None:
    """Confirmatory seeds in docs/PROTOCOL.md must have n >= 10 and zero exploratory overlap."""
    text = PROTOCOL_PATH.read_text(encoding="utf-8")
    match = re.search(r"confirmatory_seeds\s*=\s*(\[[0-9,\s]+\])", text)
    assert match is not None, (
        "docs/PROTOCOL.md must declare 'confirmatory_seeds = [...]' with integer seeds."
    )

    seeds = ast.literal_eval(match.group(1))
    assert isinstance(seeds, list) and all(isinstance(s, int) for s in seeds)
    assert len(seeds) == len(set(seeds)), f"Duplicate confirmatory seeds found: {seeds}"
    assert len(seeds) >= 10, (
        f"Confirmatory protocol requires >= 10 seeds for Holm-Bonferroni power, got {len(seeds)}."
    )

    overlap = sorted(EXPLORATORY_SEEDS.intersection(seeds))
    assert not overlap, (
        f"Confirmatory seeds must be strictly disjoint from exploratory seeds "
        f"{sorted(EXPLORATORY_SEEDS)}, found overlap: {overlap}"
    )


def test_readme_links_protocol_and_data_card() -> None:
    """README.md must link both docs/PROTOCOL.md and docs/DATA_CARD.md."""
    readme_text = README_PATH.read_text(encoding="utf-8")

    assert "docs/PROTOCOL.md" in readme_text, "README.md does not link docs/PROTOCOL.md."
    assert "docs/DATA_CARD.md" in readme_text, "README.md does not link docs/DATA_CARD.md."
