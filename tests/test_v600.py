"""v6.0.0 - stored evidence names its schema, and the reader enforces it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__, bench

_ENV = {"system": "A", "machine": "m", "implementation": "cpython"}


def _payload(tpe: float, surface: str = "paraboloid") -> dict[str, object]:
    return {
        "surface": surface,
        "dimension": 2,
        "budget": 4,
        "seeds": 2,
        "note": "fixture",
        "proposers": {"tpe": {"median": tpe}},
    }


def _document(tpe: float, created: str, schema: int | None = None) -> dict[str, object]:
    document: dict[str, object] = {
        "environment": dict(_ENV),
        "created_at": created,
        "payloads": [_payload(tpe)],
    }
    if schema is not None:
        document["schema"] = schema
    return document


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_version_is_600() -> None:
    assert __version__ == "6.6.6"


def test_append_stamps_the_schema(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    bench.append_runs(ledger, [_payload(0.10)])
    document = bench.read_bench_documents(ledger)[0]
    assert document["schema"] == bench.BENCH_SCHEMA
    summary = bench.summarise_ledger(ledger)
    assert summary["document_schemas"] == {str(bench.BENCH_SCHEMA): 1}
    assert summary["legacy_documents"] == 0


def test_a_legacy_document_is_read_and_counted(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "legacy.json",
        json.dumps(_document(0.10, "2026-01-01T00:00:00Z")),
    )
    summary = bench.summarise_ledger(path)
    assert summary["runs"] == 1
    assert summary["document_schemas"] == {str(bench.LEGACY_BENCH_SCHEMA): 1}
    assert summary["legacy_documents"] == 1


def test_a_mixed_ledger_counts_both_schemas(tmp_path: Path) -> None:
    ledger = tmp_path / "mixed.jsonl"
    bench.append_runs(ledger, [_payload(0.20)])
    legacy = _write(
        tmp_path / "legacy.jsonl",
        json.dumps(_document(0.10, "2026-01-01T00:00:00Z")) + "\n",
    )
    summary = bench.summarise_ledger([ledger, legacy])
    assert summary["document_schemas"] == {"1": 1, "2": 1}
    assert summary["legacy_documents"] == 1


def test_a_newer_schema_is_refused(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "future.json",
        json.dumps(_document(0.10, "2026-01-01T00:00:00Z", schema=bench.BENCH_SCHEMA + 1)),
    )
    with pytest.raises(ValueError, match=r"future\.json.*newer than this reader"):
        bench.read_bench_documents(path)


def test_a_zero_schema_is_refused(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "zero.json",
        json.dumps(_document(0.10, "2026-01-01T00:00:00Z", schema=0)),
    )
    with pytest.raises(ValueError, match="not a known benchmark schema"):
        bench.read_bench_documents(path)


def test_a_non_integer_schema_is_refused(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "text.json",
        json.dumps({"schema": "2", "payloads": []}),
    )
    with pytest.raises(ValueError, match="schema must be an integer"):
        bench.read_bench_documents(path)


def test_nan_is_refused_in_a_document(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "nan.json",
        '{"schema": 2, "payloads": [{"proposers": {"tpe": {"median": NaN}}}]}',
    )
    with pytest.raises(ValueError, match=r"NaN is not a finite number"):
        bench.read_bench_documents(path)


def test_infinity_is_refused_with_the_line(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "inf.jsonl",
        json.dumps({"schema": 2, "payloads": [_payload(0.10)]})
        + "\n"
        + '{"schema": 2, "payloads": [{"proposers": {"tpe": {"median": Infinity}}}]}'
        + "\n",
    )
    with pytest.raises(ValueError, match=r"inf\.jsonl: line 2.*finite"):
        bench.read_bench_documents(path)


def test_a_non_finite_payload_is_not_written(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    with pytest.raises(ValueError):
        bench.append_runs(path, [_payload(float("nan"))])
    assert not path.exists()


def test_payloads_must_be_a_list(tmp_path: Path) -> None:
    path = _write(tmp_path / "shape.json", json.dumps({"schema": 2, "payloads": {}}))
    with pytest.raises(ValueError, match="'payloads' must be a list"):
        bench.read_bench_documents(path)


def test_payload_entries_must_be_objects(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "entry.json",
        json.dumps({"schema": 2, "payloads": ["paraboloid"]}),
    )
    with pytest.raises(ValueError, match="payload 0 is not an object"):
        bench.read_bench_documents(path)


def test_a_proposers_block_must_be_an_object(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "proposers.json",
        json.dumps({"schema": 2, "payloads": [{"surface": "paraboloid", "proposers": ["tpe"]}]}),
    )
    with pytest.raises(ValueError, match="'proposers' must be an object"):
        bench.read_bench_documents(path)


def test_a_environment_must_be_an_object(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "env.json",
        json.dumps({"schema": 2, "environment": "windows", "payloads": []}),
    )
    with pytest.raises(ValueError, match="'environment' must be an object"):
        bench.read_bench_documents(path)


def test_a_document_list_with_a_non_object_is_refused(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "list.json",
        json.dumps([{"schema": 2, "payloads": []}, 3]),
    )
    with pytest.raises(ValueError, match="document list must hold JSON objects"):
        bench.read_bench_documents(path)


def test_a_bare_payload_line_is_one_run(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "bare.jsonl",
        json.dumps(_payload(0.10)) + "\n" + json.dumps(_payload(0.20)) + "\n",
    )
    summary = bench.summarise_ledger(path)
    assert summary["documents"] == 2
    assert summary["runs"] == 2
    assert summary["rows"][0]["runs"] == 2


def test_the_output_document_names_its_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bench, "run_benchmark", lambda *args, **kwargs: _payload(0.10))
    destination = tmp_path / "bench.json"
    code = bench.main(
        ["--surface", "paraboloid", "--seeds", "2", "--json", "--output", str(destination)]
    )
    assert code == 0
    document = json.loads(destination.read_text(encoding="utf-8"))
    assert document["schema"] == bench.BENCH_SCHEMA
    assert document["apostate_version"] == __version__


def test_the_drift_report_names_its_schema_and_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = tmp_path / "ledger.jsonl"
    bench.append_runs(ledger, [_payload(0.10)])
    monkeypatch.setattr(bench, "run_benchmark", lambda *args, **kwargs: _payload(0.10))
    report = tmp_path / "drift.json"
    code = bench.main(
        [
            "--surface",
            "paraboloid",
            "--seeds",
            "2",
            "--json",
            "--baseline",
            str(ledger),
            "--drift-report",
            str(report),
        ]
    )
    assert code == 0
    stored = json.loads(report.read_text(encoding="utf-8"))
    assert stored["schema"] == bench.BENCH_SCHEMA
    assert stored["apostate_version"] == __version__
    assert stored["rows"]


def test_the_cli_names_legacy_rows(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(
        tmp_path / "legacy.json",
        json.dumps(_document(0.10, "2026-01-01T00:00:00Z")),
    )
    assert bench.main(["--ledger-summary", str(path), "--json"]) == 0
    captured = capsys.readouterr()
    assert "without a schema stamp" in captured.err
    summary = json.loads(captured.out)
    assert summary["legacy_documents"] == 1
    assert summary["schema"] == bench.BENCH_SCHEMA
