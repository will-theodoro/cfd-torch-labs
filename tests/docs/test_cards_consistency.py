"""Fast consistency checks for scientific documentation cards and model tables."""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
README_PATH = REPO_ROOT / "README.md"
PROTOCOL_PATH = REPO_ROOT / "docs" / "PROTOCOL.md"
DATA_CARD_PATH = REPO_ROOT / "docs" / "DATA_CARD.md"
MODEL_CARDS_PATH = REPO_ROOT / "docs" / "MODEL_CARDS.md"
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
    [PROTOCOL_PATH, DATA_CARD_PATH, MODEL_CARDS_PATH],
    ids=["PROTOCOL.md", "DATA_CARD.md", "MODEL_CARDS.md"],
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


def test_all_registered_models_have_complete_model_cards() -> None:
    """Every production model in MODEL_REGISTRY must have a complete card in docs/MODEL_CARDS.md."""
    import src.models.pinn  # noqa: F401
    import src.models.turbulence  # noqa: F401
    from src.core.registry import MODEL_REGISTRY

    text = MODEL_CARDS_PATH.read_text(encoding="utf-8")
    assert "Ethical" in text, "docs/MODEL_CARDS.md must include ethical/safety considerations."

    production_models = [
        name
        for name in MODEL_REGISTRY.list()
        if not name.startswith(("test_", "_test_", "dummy_", "custom_test_"))
    ]
    assert production_models, "MODEL_REGISTRY returned no production models."

    required_fields = (
        "Intended Use",
        "Out-of-Scope Uses",
        "Model-Specific Limitations",
        "Verification Gates",
        "Reproduction Command",
    )
    for model_name in production_models:
        pattern = rf"^##\s+Model Card:\s+`{re.escape(model_name)}`(.*?)(?=^##\s+|\Z)"
        match = re.search(pattern, text, flags=re.MULTILINE | re.DOTALL)
        assert match is not None, (
            f"Registered model '{model_name}' is missing a '## Model Card: `{model_name}`' "
            f"section in docs/MODEL_CARDS.md."
        )
        section = match.group(1)
        missing_fields = [f for f in required_fields if f not in section]
        assert not missing_fields, (
            f"Model card for '{model_name}' in docs/MODEL_CARDS.md is missing required "
            f"fields: {missing_fields}"
        )


def test_protocol_artifact_sha256_digests_match_disk() -> None:
    """Every frozen artifact SHA-256 listed in docs/PROTOCOL.md must match the current file."""
    text = PROTOCOL_PATH.read_text(encoding="utf-8")
    checksum_block = re.search(
        r"Frozen Artifact Checksums.*?\n((?:\s*-\s+`[^`]+`:\s+`[0-9a-f]{64}`.*\n)+)",
        text,
        flags=re.DOTALL,
    )
    assert checksum_block is not None, (
        "docs/PROTOCOL.md is missing the 'Frozen Artifact Checksums' list."
    )
    entries = re.findall(r"^\s*-\s+`([^`]+)`:\s+`([0-9a-f]{64})`", checksum_block.group(1), flags=re.MULTILINE)
    assert entries, "No SHA-256 entries parsed from docs/PROTOCOL.md."

    for rel_path, expected_sha in entries:
        target = REPO_ROOT / rel_path
        assert target.exists(), f"Frozen protocol artifact does not exist: {rel_path}"
        actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, (
            f"SHA-256 mismatch for frozen protocol artifact '{rel_path}': "
            f"docs/PROTOCOL.md records {expected_sha}, disk has {actual_sha}."
        )


def test_readme_links_protocol_and_data_card() -> None:
    """README.md must link docs/PROTOCOL.md, docs/DATA_CARD.md, and docs/MODEL_CARDS.md."""
    readme_text = README_PATH.read_text(encoding="utf-8")

    assert "docs/PROTOCOL.md" in readme_text, "README.md does not link docs/PROTOCOL.md."
    assert "docs/DATA_CARD.md" in readme_text, "README.md does not link docs/DATA_CARD.md."
    assert "docs/MODEL_CARDS.md" in readme_text, "README.md does not link docs/MODEL_CARDS.md."


@pytest.mark.parametrize(
    "doc_path",
    [README_PATH, REPRODUCIBILITY_PATH],
    ids=["README.md", "REPRODUCIBILITY.md"],
)
def test_no_hardcoded_total_test_counts_in_docs(doc_path: Path) -> None:
    """Avoid brittle hand-written total pytest counts in top-level documentation."""
    text = doc_path.read_text(encoding="utf-8")
    stale_matches = re.findall(
        r"\b\d+\s+(?:collected\s+tests|tests\s*\(\d+\s+CPU|CPU-compatible\s+tests|passed,\s+\d+\s+skipped)\b",
        text,
        flags=re.IGNORECASE,
    )
    assert not stale_matches, (
        f"{doc_path.name} contains hardcoded total test counts that drift as tests are added: "
        f"{stale_matches}"
    )
