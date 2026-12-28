"""v6.0.2 - drift is walked both ways, and concurrent appends stay whole."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from apostate import __version__, bench

_ENV = {"system": "A", "machine": "m", "implementation": "cpython"}


def _payload(
    tpe: float,
    surface: str = "paraboloid",
    proposers: dict[str, dict[str, object]] | None = None,
) -> dict[str, object]:
    measured = {"tpe": {"median": tpe}} if proposers is None else proposers
    return {
        "surface": surface,
        "dimension": 2,
        "budget": 4,
        "seeds": 2,
        "note": "fixture",
        "proposers": measured,
    }


def _document(
    payload: dict[str, object], created: str, schema: int | None = 2
) -> dict[str, object]:
    document: dict[str, object] = {
        "environment": dict(_ENV),
        "created_at": created,
        "payloads": [payload],
    }
    if schema is not None:
        document["schema"] = schema
    return document


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_version_is_602() -> None:
    assert __version__ == "6.6.6"


def test_a_payload_must_name_its_surface(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "bare.json",
        json.dumps({"schema": 2, "payloads": [{"proposers": {}}]}),
    )
    with pytest.raises(ValueError, match="must name a surface"):
        bench.read_bench_documents(path)


def test_a_surface_must_be_a_string(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "number.json",
        json.dumps({"schema": 2, "payloads": [{"surface": 5, "proposers": {}}]}),
    )
    with pytest.raises(ValueError, match="must name a surface"):
        bench.read_bench_documents(path)


def test_a_baseline_surface_missing_from_the_run_is_flagged() -> None:
    failures = bench.check_drift([_payload(0.10, "rugged")], [])
    assert failures
    assert "surface missing from this run" in failures[0]


def test_a_baseline_proposer_missing_from_the_run_is_flagged() -> None:
    stored = [_payload(0.10, "rugged", {"tpe": {"median": 0.10}, "random": {"median": 0.20}})]
    current = [_payload(0.10, "rugged", {"tpe": {"median": 0.10}})]
    failures = bench.check_drift(stored, current)
    assert any("proposer missing from this run" in line for line in failures)


def test_a_missing_median_is_not_invented_as_zero() -> None:
    stored = [_payload(0.0, "rugged", {"tpe": {}})]
    current = [_payload(0.10, "rugged")]
    row = bench.drift_rows(stored, current)[0]
    assert row["baseline"] is None
    assert row["current"] == 0.10
    assert row["drift"] is None
    assert row["reason"] == "no median recorded"


def test_a_duplicate_baseline_surface_is_flagged() -> None:
    stored = [_payload(0.10, "rugged"), _payload(0.20, "rugged")]
    row = bench.drift_rows(stored, [_payload(0.10, "rugged")])[0]
    assert row["reason"] == "baseline has more than one payload for this surface"
    assert bench.check_drift(stored, [_payload(0.10, "rugged")])


def test_the_spread_skips_rows_without_a_median() -> None:
    documents = [
        [{"surface": "paraboloid", "proposers": {"tpe": {}}}],
        [{"surface": "paraboloid", "proposers": {"tpe": {"median": 0.20}}}],
    ]
    assert "paraboloid/tpe" not in bench.drift_spread(documents)


def test_comparisons_name_the_schemas_they_used(tmp_path: Path) -> None:
    environment = dict(bench._environment())
    proposers = {"tpe": {"median": 0.10}, "random": {"median": 0.20}}
    ledger = tmp_path / "ledger.jsonl"
    bench.append_runs(ledger, [_payload(0.0, proposers=proposers)], environment=environment)
    legacy_document = _document(
        _payload(0.0, proposers=proposers),
        "2026-01-01T00:00:00Z",
        schema=None,
    )
    legacy_document["environment"] = dict(environment)
    legacy = _write(
        tmp_path / "legacy.jsonl",
        json.dumps(legacy_document) + "\n",
    )
    comparison = bench.summarise_ledger([ledger, legacy])["comparisons"][0]
    assert comparison["schemas"] == [1, 2]


def test_a_drift_report_requires_a_baseline() -> None:
    with pytest.raises(SystemExit) as raised:
        bench.main(["--surface", "paraboloid", "--drift-report", "report.json"])
    assert raised.value.code == 2


def test_a_drift_tolerance_requires_a_baseline() -> None:
    with pytest.raises(SystemExit) as raised:
        bench.main(["--surface", "paraboloid", "--max-drift", "0.3"])
    assert raised.value.code == 2


def test_a_stability_gate_requires_a_baseline() -> None:
    with pytest.raises(SystemExit) as raised:
        bench.main(["--surface", "paraboloid", "--require-stable"])
    assert raised.value.code == 2


def test_an_environment_gate_requires_a_baseline() -> None:
    with pytest.raises(SystemExit) as raised:
        bench.main(["--surface", "paraboloid", "--require-same-environment"])
    assert raised.value.code == 2


def test_the_summary_does_not_share_a_call_with_append(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    bench.append_runs(ledger, [_payload(0.10)])
    with pytest.raises(SystemExit) as raised:
        bench.main(["--ledger-summary", str(ledger), "--append", str(ledger)])
    assert raised.value.code == 2


def test_the_summary_does_not_share_a_call_with_output(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    bench.append_runs(ledger, [_payload(0.10)])
    with pytest.raises(SystemExit) as raised:
        bench.main(["--ledger-summary", str(ledger), "--output", str(tmp_path / "bench.json")])
    assert raised.value.code == 2


def test_a_baseline_without_payloads_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(bench, "run_benchmark", lambda *args, **kwargs: _payload(0.10))
    stored = _write(tmp_path / "stored.json", json.dumps({"schema": 2, "payloads": []}))
    with pytest.raises(SystemExit) as raised:
        bench.main(["--surface", "paraboloid", "--seeds", "2", "--json", "--baseline", str(stored)])
    assert raised.value.code == 2
    assert "holds no payloads" in capsys.readouterr().err


def test_the_atomic_writer_never_reuses_a_foreign_temporary(tmp_path: Path) -> None:
    destination = tmp_path / "report.json"
    sentinel = destination.with_suffix(".json.tmp")
    sentinel.write_text("sentinel", encoding="utf-8")
    bench._write_json_atomic(destination, {"ok": True})
    assert sentinel.read_text(encoding="utf-8") == "sentinel"
    assert json.loads(destination.read_text(encoding="utf-8")) == {"ok": True}


def test_the_atomic_writer_removes_its_temporary_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(fileno: int) -> None:
        raise OSError("sync failed")

    monkeypatch.setattr(bench.os, "fsync", broken)
    with pytest.raises(OSError):
        bench._write_json_atomic(tmp_path / "report.json", {"ok": True})
    assert list(tmp_path.glob("*.tmp")) == []


def test_concurrent_appends_keep_every_line_whole(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"

    def write(number: int) -> None:
        bench.append_runs(ledger, [_payload(number / 100.0)])

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(20)))

    lines = [line for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 20
    documents = [json.loads(line) for line in lines]
    assert all(document["schema"] == bench.BENCH_SCHEMA for document in documents)
    assert sorted(
        document["payloads"][0]["proposers"]["tpe"]["median"] for document in documents
    ) == [number / 100.0 for number in range(20)]


def test_the_directory_sync_is_a_no_op_on_windows(tmp_path: Path) -> None:
    assert bench._sync_directory(tmp_path) is None


def test_append_refuses_a_payload_without_a_surface(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    with pytest.raises(ValueError, match="must name a surface"):
        bench.append_runs(ledger, [{"proposers": {"tpe": {"median": 0.1}}}])
    assert not ledger.exists()
