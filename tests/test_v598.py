"""v5.9.8 - the ledger counts a document once and names the tool that wrote it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__, bench

_ENV = {"system": "A", "machine": "m", "implementation": "cpython"}


def _payload(tpe: float, multivariate: float | None = None) -> dict[str, object]:
    proposers: dict[str, dict[str, float]] = {"tpe": {"median": tpe}}
    if multivariate is not None:
        proposers["tpe-multivariate"] = {"median": multivariate}
    return {
        "surface": "paraboloid",
        "dimension": 2,
        "budget": 4,
        "seeds": 2,
        "note": "fixture",
        "proposers": proposers,
    }


def _document(
    payloads: list[dict[str, object]],
    created: str | None = None,
    environment: dict[str, str] | None = None,
) -> dict[str, object]:
    document: dict[str, object] = {
        "environment": dict(_ENV if environment is None else environment),
        "payloads": payloads,
    }
    if created is not None:
        document["created_at"] = created
    return document


def _write(path: Path, documents: list[dict[str, object]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(document) for document in documents) + "\n",
        encoding="utf-8",
    )
    return path


def test_version_is_598() -> None:
    assert __version__ == "6.6.6"


def test_the_same_ledger_read_twice_is_one_run(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "one.jsonl",
        [_document([_payload(0.10)], "2026-01-01T00:00:00Z")],
    )
    summary = bench.summarise_ledger([path, path])
    assert summary["documents"] == 2
    assert summary["duplicates"] == 1
    assert summary["runs"] == 1
    assert summary["rows"][0]["runs"] == 1


def test_a_duplicated_line_does_not_double_the_evidence(tmp_path: Path) -> None:
    documents = [
        _document([_payload(0.20, 0.10)], f"2026-01-0{day}T00:00:00Z") for day in range(1, 7)
    ]
    documents.append(documents[0])
    path = _write(tmp_path / "dup.jsonl", documents)
    comparison = bench.summarise_ledger(path)["comparisons"][0]
    assert comparison["pairs"] == 6
    assert comparison["unpaired"] == 0
    assert comparison["wins"] == 6


def test_unstamped_identical_documents_stay_separate_runs(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "plain.jsonl",
        [_document([_payload(0.10)]), _document([_payload(0.10)])],
    )
    summary = bench.summarise_ledger(path)
    assert summary["duplicates"] == 0
    assert summary["runs"] == 2


def test_the_same_stamp_with_different_numbers_is_not_a_duplicate(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "same-second.jsonl",
        [
            _document([_payload(0.10)], "2026-01-01T00:00:00Z"),
            _document([_payload(0.20)], "2026-01-01T00:00:00Z"),
        ],
    )
    summary = bench.summarise_ledger(path)
    assert summary["duplicates"] == 0
    assert summary["runs"] == 2


def test_appended_rows_name_the_tool_and_the_series_keeps_it(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    bench.append_runs(ledger, [_payload(0.10)])
    bench.append_runs(ledger, [_payload(0.20)])
    row = bench.summarise_ledger(ledger)["rows"][0]
    assert row["environment"].endswith(f"/apostate-{__version__}")


def test_an_environment_less_document_is_named_unknown(tmp_path: Path) -> None:
    path = tmp_path / "bare.json"
    path.write_text(json.dumps({"payloads": [_payload(0.10)]}), encoding="utf-8")
    summary = bench.summarise_ledger(path)
    assert summary["environments"] == ["unknown"]
    assert summary["rows"][0]["environment"] == "unknown"


def test_a_relative_trend_from_zero_is_not_a_number(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(
        tmp_path / "zero.jsonl",
        [
            _document([_payload(0.0)], "2026-01-01T00:00:00Z"),
            _document([_payload(0.5)], "2026-01-02T00:00:00Z"),
        ],
    )
    row = bench.summarise_ledger(path)["rows"][0]
    assert row["trend"] is None
    assert bench.main(["--ledger-summary", str(path)]) == 0
    assert "n/a" in capsys.readouterr().out


def test_the_stability_verdict_is_reproducible_from_the_row(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "wide.jsonl",
        [
            _document([_payload(value)], f"2026-01-0{index}T00:00:00Z")
            for index, value in enumerate([0.1, 0.5, 0.9], start=1)
        ],
    )
    row = bench.summarise_ledger(path)["rows"][0]
    expected = (row["ci_high"] - row["ci_low"]) / max(abs(row["median"]), 1e-9)
    assert row["relative_width"] == pytest.approx(expected)
    assert row["stable"] is (row["relative_width"] <= bench.STABILITY_BAND)


def test_the_coverage_target_is_reported_with_the_count(tmp_path: Path) -> None:
    path = _write(tmp_path / "one.jsonl", [_document([_payload(0.10)], "2026-01-01T00:00:00Z")])
    summary = bench.summarise_ledger(path, target_coverage=0.5)
    assert summary["coverage_target"] == 0.5
    assert summary["runs_for_target"] == 3
    assert summary["runs_for_90"] == 19


def test_a_comparison_reports_the_runs_it_could_not_pair(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "mixed.jsonl",
        [
            _document([_payload(0.20, 0.10)], "2026-01-01T00:00:00Z"),
            _document([_payload(0.20, 0.10)], "2026-01-02T00:00:00Z"),
            _document([_payload(0.20)], "2026-01-03T00:00:00Z"),
        ],
    )
    comparison = bench.summarise_ledger(path)["comparisons"][0]
    assert comparison["runs"] == 3
    assert comparison["pairs"] == 2
    assert comparison["unpaired"] == 1


def test_a_malformed_ledger_is_an_error_not_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    assert bench.main(["--ledger-summary", str(bad)]) == 2
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert "Traceback" not in captured.err


def test_a_confidence_outside_the_open_interval_is_refused_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path / "one.jsonl", [_document([_payload(0.10)], "2026-01-01T00:00:00Z")])
    assert bench.main(["--ledger-summary", str(path), "--ledger-confidence", "1.0"]) == 2
    assert "confidence" in capsys.readouterr().err


def test_the_cli_reports_dropped_duplicates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path / "one.jsonl", [_document([_payload(0.10)], "2026-01-01T00:00:00Z")])
    assert bench.main(["--ledger-summary", str(path), "--ledger-summary", str(path)]) == 0
    assert "duplicate document(s) dropped" in capsys.readouterr().out
