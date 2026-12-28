"""v5.9.3 - where the next run lands."""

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


def test_version_is_593() -> None:
    assert __version__ == "6.6.6"


def test_prediction_interval_uses_the_full_range() -> None:
    low, high, coverage = bench.prediction_interval([0.1, 0.2, 0.3])
    assert (low, high) == pytest.approx((0.1, 0.3))
    assert coverage == pytest.approx(0.5)


def test_one_value_has_no_coverage() -> None:
    assert bench.prediction_interval([0.1]) == pytest.approx((0.1, 0.1, 0.0))


def test_empty_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one"):
        bench.prediction_interval([])


def test_summary_carries_the_prediction_bound(tmp_path: Path) -> None:
    ledger = tmp_path / "l.jsonl"
    bench.append_runs(ledger, [_payload(0.1)])
    bench.append_runs(ledger, [_payload(0.2)])
    row = bench.summarise_ledger(ledger)["rows"][0]
    assert row["next_low"] == pytest.approx(0.1)
    assert row["next_high"] == pytest.approx(0.2)
    assert row["coverage"] == pytest.approx(1.0 / 3.0)
