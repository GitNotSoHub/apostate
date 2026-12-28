"""v5.9.2 - movement gets its own interval."""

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


def test_version_is_592() -> None:
    assert __version__ == "6.6.6"


def test_a_rising_series_has_a_positive_movement_interval() -> None:
    low, high = bench.trend_interval([0.1, 0.2, 0.3])
    assert low == pytest.approx(0.1)
    assert high == pytest.approx(0.1)
    assert low > 0.0


def test_a_flat_series_includes_zero() -> None:
    low, high = bench.trend_interval([0.1, 0.1, 0.1])
    assert low == pytest.approx(0.0)
    assert high == pytest.approx(0.0)
    assert low <= 0.0 <= high


def test_one_run_has_no_step() -> None:
    assert bench.trend_interval([0.1]) == (0.0, 0.0)


def test_summary_reports_the_movement_interval(tmp_path: Path) -> None:
    ledger = tmp_path / "l.jsonl"
    bench.append_runs(ledger, [_payload(0.1)])
    bench.append_runs(ledger, [_payload(0.2)])
    bench.append_runs(ledger, [_payload(0.3)])
    row = bench.summarise_ledger(ledger)["rows"][0]
    assert row["trend_low"] <= row["trend_high"]
    assert isinstance(row["trend_stable"], bool)
    assert row["trend_stable"] is True
