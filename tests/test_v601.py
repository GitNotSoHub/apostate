"""v6.0.1 - one validator, durable reports, and no metadata-only duplicates."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from apostate import __version__, bench

_ENV = {"system": "A", "machine": "m", "implementation": "cpython"}


def _payload(tpe: object, surface: str = "paraboloid") -> dict[str, object]:
    return {
        "surface": surface,
        "dimension": 2,
        "budget": 4,
        "seeds": 2,
        "note": "fixture",
        "proposers": {"tpe": {"median": tpe}},
    }


def _document(
    tpe: object,
    created: str,
    schema: int | None = None,
    environment: dict[str, str] | None = None,
) -> dict[str, object]:
    document: dict[str, object] = {
        "environment": dict(_ENV if environment is None else environment),
        "created_at": created,
        "payloads": [_payload(tpe)],
    }
    if schema is not None:
        document["schema"] = schema
    return document


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_version_is_601() -> None:
    assert __version__ == "6.6.6"


def test_a_string_spelled_nan_median_is_refused(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "nan.json",
        json.dumps(_document("nan", "2026-01-01T00:00:00Z", schema=2)),
    )
    with pytest.raises(ValueError, match="median is not finite"):
        bench.read_bench_documents(path)


def test_an_infinite_string_median_is_refused(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "inf.json",
        json.dumps(_document("inf", "2026-01-01T00:00:00Z", schema=2)),
    )
    with pytest.raises(ValueError, match="median is not finite"):
        bench.read_bench_documents(path)


def test_a_boolean_median_is_refused(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "bool.json",
        json.dumps(_document(True, "2026-01-01T00:00:00Z", schema=2)),
    )
    with pytest.raises(ValueError, match="boolean, not a number"):
        bench.read_bench_documents(path)


def test_a_proposer_row_must_be_an_object(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "row.json",
        json.dumps({"schema": 2, "payloads": [{"surface": "paraboloid", "proposers": {"tpe": 1}}]}),
    )
    with pytest.raises(ValueError, match="proposer 'tpe' is not an object"):
        bench.read_bench_documents(path)


def test_a_non_numeric_median_is_refused(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "text.json",
        json.dumps(_document("fast", "2026-01-01T00:00:00Z", schema=2)),
    )
    with pytest.raises(ValueError, match="median is not a number"):
        bench.read_bench_documents(path)


def test_the_schema_is_not_part_of_run_identity(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "stamped.jsonl",
        json.dumps(_document(0.10, "2026-01-01T00:00:00Z"))
        + "\n"
        + json.dumps(_document(0.10, "2026-01-01T00:00:00Z", schema=2))
        + "\n",
    )
    summary = bench.summarise_ledger(path)
    assert summary["duplicates"] == 1
    assert summary["runs"] == 1


def test_a_mixed_document_array_is_refused(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "mixed.json",
        json.dumps(
            [
                _document(0.10, "2026-01-01T00:00:00Z", schema=2),
                _payload(0.20),
            ]
        ),
    )
    with pytest.raises(ValueError, match="mixes run documents and bare payloads"):
        bench.read_bench_documents(path)


def test_an_empty_array_holds_no_runs(tmp_path: Path) -> None:
    path = _write(tmp_path / "empty.json", "[]")
    assert bench.read_bench_documents(path) == []
    assert bench.summarise_ledger(path)["runs"] == 0


def test_append_refuses_a_payload_it_cannot_read_back(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    with pytest.raises(ValueError, match="payload 0 is not an object"):
        bench.append_runs(path, ["paraboloid"])
    assert not path.exists()


def test_append_refuses_a_string_spelled_nan(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    with pytest.raises(ValueError, match="median is not finite"):
        bench.append_runs(path, [_payload("nan")])
    assert not path.exists()


def test_a_utf8_bom_is_tolerated(tmp_path: Path) -> None:
    path = tmp_path / "bom.json"
    path.write_text(
        "\ufeff" + json.dumps(_document(0.10, "2026-01-01T00:00:00Z", schema=2)),
        encoding="utf-8",
    )
    assert bench.summarise_ledger(path)["runs"] == 1


def test_the_atomic_writer_syncs_and_leaves_no_temporary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    real = os.fsync

    def spy(fileno: int) -> None:
        calls.append(fileno)
        real(fileno)

    monkeypatch.setattr(os, "fsync", spy)
    destination = tmp_path / "report.json"
    bench._write_json_atomic(destination, {"ok": True})
    assert calls
    assert json.loads(destination.read_text(encoding="utf-8")) == {"ok": True}
    assert not destination.with_suffix(".json.tmp").exists()


def test_the_output_document_is_written_atomically(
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
    assert not destination.with_suffix(".json.tmp").exists()


def test_rows_name_the_schemas_that_contributed(tmp_path: Path) -> None:
    environment = dict(bench._environment())
    ledger = tmp_path / "ledger.jsonl"
    bench.append_runs(ledger, [_payload(0.20)], environment=environment)
    legacy = _write(
        tmp_path / "legacy.jsonl",
        json.dumps(_document(0.10, "2026-01-01T00:00:00Z", environment=environment)) + "\n",
    )
    row = bench.summarise_ledger([ledger, legacy])["rows"][0]
    assert row["schemas"] == [1, 2]


def test_the_drift_report_names_its_baselines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = dict(bench._environment())
    ledger = tmp_path / "ledger.jsonl"
    bench.append_runs(ledger, [_payload(0.10)], environment=environment)
    legacy = _write(
        tmp_path / "legacy.jsonl",
        json.dumps(_document(0.10, "2026-01-01T00:00:00Z", environment=environment)) + "\n",
    )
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
            "--baseline",
            str(legacy),
            "--drift-report",
            str(report),
        ]
    )
    assert code == 0
    stored = json.loads(report.read_text(encoding="utf-8"))
    assert stored["baseline_documents"] == 2
    assert stored["baseline_schemas"] == ["1", "2"]
    assert stored["schema"] == bench.BENCH_SCHEMA


def test_a_negative_drift_tolerance_is_refused() -> None:
    with pytest.raises(SystemExit) as raised:
        bench.main(["--surface", "paraboloid", "--max-drift", "-1"])
    assert raised.value.code == 2


def test_a_non_finite_drift_tolerance_is_refused() -> None:
    with pytest.raises(SystemExit) as raised:
        bench.main(["--surface", "paraboloid", "--max-drift", "nan"])
    assert raised.value.code == 2
