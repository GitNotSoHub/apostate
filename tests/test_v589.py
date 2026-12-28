"""v5.8.9 - a benchmark ledger across invocations."""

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


def test_version_is_589() -> None:
    assert __version__ == "6.6.6"


def test_append_and_read_round_trip(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    bench.append_runs(
        ledger,
        [_payload(0.1)],
        environment={"system": "x", "machine": "y", "implementation": "z"},
    )
    bench.append_runs(ledger, [_payload(0.2)])
    documents = bench.read_bench_documents(ledger)
    assert len(documents) == 2
    assert documents[0]["environment"]["system"] == "x"
    assert documents[1]["payloads"][0]["proposers"]["tpe"]["median"] == 0.2


def test_a_document_reads_as_one_run(tmp_path: Path) -> None:
    path = tmp_path / "doc.json"
    path.write_text(json.dumps({"payloads": [_payload(0.1)]}), encoding="utf-8")
    assert len(bench.read_bench_documents(path)) == 1


def test_a_baseline_may_be_a_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = tmp_path / "ledger.jsonl"
    bench.append_runs(ledger, [_payload(0.10)])
    monkeypatch.setattr(bench, "run_benchmark", lambda *args, **kwargs: _payload(0.10))
    code = bench.main(
        [
            "--surface",
            "paraboloid",
            "--seeds",
            "2",
            "--json",
            "--baseline",
            str(ledger),
            "--require-stable",
        ]
    )
    assert code == 0
