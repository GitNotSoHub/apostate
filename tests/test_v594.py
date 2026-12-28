"""v5.9.4 - series are grouped by environment."""

from __future__ import annotations

from pathlib import Path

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


def test_version_is_594() -> None:
    assert __version__ == "6.6.6"


def test_different_environments_are_separate_series(tmp_path: Path) -> None:
    ledger = tmp_path / "l.jsonl"
    bench.append_runs(
        ledger,
        [_payload(0.1)],
        environment={"system": "A", "machine": "m", "implementation": "cpython"},
    )
    bench.append_runs(
        ledger,
        [_payload(0.2)],
        environment={"system": "B", "machine": "m", "implementation": "cpython"},
    )
    rows = bench.summarise_ledger(ledger)["rows"]
    assert len(rows) == 2
    assert {row["environment"] for row in rows} == {"A/m/cpython", "B/m/cpython"}
    assert all(row["runs"] == 1 for row in rows)


def test_one_environment_stays_one_series(tmp_path: Path) -> None:
    ledger = tmp_path / "l.jsonl"
    env = {"system": "A", "machine": "m", "implementation": "cpython"}
    bench.append_runs(ledger, [_payload(0.1)], environment=env)
    bench.append_runs(ledger, [_payload(0.2)], environment=env)
    rows = bench.summarise_ledger(ledger)["rows"]
    assert len(rows) == 1
    assert rows[0]["environment"] == "A/m/cpython"
    assert rows[0]["runs"] == 2
