"""v5.9.0 - the ledger becomes an analysis surface."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__, bench


def _payload(median: float) -> dict[str, object]:
    return {
        "surface": "paraboloid",
        "dimension": 2,
        "budget": 4,
        "seeds": 2,
        "note": "fixture",
        "proposers": {"tpe": {"median": median}},
    }


def test_version_is_590() -> None:
    assert __version__ == "6.6.6"


def test_summary_reports_trend_across_runs(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    bench.append_runs(ledger, [_payload(0.10)])
    bench.append_runs(ledger, [_payload(0.20)])
    summary = bench.summarise_ledger(ledger)
    assert summary["runs"] == 2
    assert len(summary["environments"]) == 1
    row = summary["rows"][0]
    assert row["proposer"] == "tpe"
    assert row["runs"] == 2
    assert row["median"] == pytest.approx(0.15)
    assert row["best"] == pytest.approx(0.10)
    assert row["worst"] == pytest.approx(0.20)
    assert row["trend"] == pytest.approx(1.0)


def test_a_single_run_has_no_trend(tmp_path: Path) -> None:
    path = tmp_path / "doc.json"
    path.write_text(json.dumps({"payloads": [_payload(0.10)]}), encoding="utf-8")
    summary = bench.summarise_ledger(path)
    assert summary["runs"] == 1
    assert summary["rows"][0]["trend"] == 0.0


def test_the_cli_prints_the_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ledger = tmp_path / "ledger.jsonl"
    bench.append_runs(ledger, [_payload(0.10)])
    code = bench.main(["--ledger-summary", str(ledger), "--json"])
    assert code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["runs"] == 1
