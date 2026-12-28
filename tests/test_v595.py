"""v5.9.5 - coverage guidance and a configurable confidence."""

from __future__ import annotations

from pathlib import Path

import pytest
from apostate import __version__, bench


def _payload(median: float) -> dict[str, object]:
    return {
        "surface": "s",
        "dimension": 2,
        "budget": 4,
        "seeds": 2,
        "note": "",
        "proposers": {"tpe": {"median": median}},
    }


def _ledger(tmp_path: Path) -> Path:
    ledger = tmp_path / "l.jsonl"
    for value in (0.10, 0.18, 0.14):
        bench.append_runs(ledger, [_payload(value)])
    return ledger


def test_version_is_595() -> None:
    assert __version__ == "6.6.6"


def test_runs_for_coverage_inverts_the_bound() -> None:
    assert bench.runs_for_coverage(0.5) == 3
    assert bench.runs_for_coverage(0.9) == 19
    with pytest.raises(ValueError, match="target coverage"):
        bench.runs_for_coverage(1.0)


def test_summary_reports_the_runs_a_stronger_claim_needs(tmp_path: Path) -> None:
    summary = bench.summarise_ledger(_ledger(tmp_path))
    assert summary["runs_for_90"] == 19


def test_confidence_changes_the_interval_width(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    narrow = bench.summarise_ledger(ledger, confidence=0.5)["rows"][0]
    wide = bench.summarise_ledger(ledger, confidence=0.99)["rows"][0]
    assert (wide["ci_high"] - wide["ci_low"]) >= (narrow["ci_high"] - narrow["ci_low"])
