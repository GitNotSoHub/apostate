"""v5.9.1 - intervals for small-sample trends."""

from __future__ import annotations

import json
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


def test_version_is_591() -> None:
    assert __version__ == "6.6.6"


def test_bootstrap_is_deterministic_and_ordered() -> None:
    values = [0.1, 0.2, 0.15, 0.12]
    first = bench.bootstrap_interval(values)
    second = bench.bootstrap_interval(values)
    assert first == second
    assert first[0] <= first[1]
    assert min(values) <= first[0] and first[1] <= max(values)


def test_summary_reports_intervals(tmp_path: Path) -> None:
    ledger = tmp_path / "l.jsonl"
    bench.append_runs(ledger, [_payload(0.1)])
    bench.append_runs(ledger, [_payload(0.2)])
    row = bench.summarise_ledger(ledger)["rows"][0]
    assert row["ci_low"] <= row["ci_high"]
    assert isinstance(row["stable"], bool)


def test_a_single_run_has_a_point_interval(tmp_path: Path) -> None:
    path = tmp_path / "d.json"
    path.write_text(json.dumps({"payloads": [_payload(0.1)]}), encoding="utf-8")
    row = bench.summarise_ledger(path)["rows"][0]
    assert row["ci_low"] == pytest.approx(0.1)
    assert row["ci_high"] == pytest.approx(0.1)
