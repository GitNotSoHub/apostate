"""v5.9.9 - identity is the instant, and a claim needs repeated evidence."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from apostate import __version__, bench

_ENV = {"system": "A", "machine": "m", "implementation": "cpython"}


def _payload(tpe: float) -> dict[str, object]:
    return {
        "surface": "paraboloid",
        "dimension": 2,
        "budget": 4,
        "seeds": 2,
        "note": "fixture",
        "proposers": {"tpe": {"median": tpe}},
    }


def _document(
    tpe: float, created: str, environment: dict[str, str] | None = None
) -> dict[str, object]:
    return {
        "environment": dict(_ENV if environment is None else environment),
        "created_at": created,
        "payloads": [_payload(tpe)],
    }


def _write(path: Path, documents: list[dict[str, object]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(document) for document in documents) + "\n",
        encoding="utf-8",
    )
    return path


def test_version_is_599() -> None:
    assert __version__ == "6.6.6"


def test_the_same_instant_in_two_offsets_is_one_run(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "zones.jsonl",
        [
            _document(0.10, "2026-01-01T00:00:00Z"),
            _document(0.10, "2025-12-31T19:00:00-05:00"),
        ],
    )
    summary = bench.summarise_ledger(path)
    assert summary["duplicates"] == 1
    assert summary["runs"] == 1


def test_neighbouring_instants_stay_two_runs(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "two.jsonl",
        [
            _document(0.10, "2026-01-01T00:00:00Z"),
            _document(0.10, "2026-01-01T00:00:01Z"),
        ],
    )
    summary = bench.summarise_ledger(path)
    assert summary["duplicates"] == 0
    assert summary["runs"] == 2


def test_a_missing_ledger_is_an_error_not_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "gone.jsonl"
    assert bench.main(["--ledger-summary", str(missing)]) == 2
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert "Traceback" not in captured.err


def test_the_target_flag_reaches_the_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path / "one.jsonl", [_document(0.10, "2026-01-01T00:00:00Z")])
    assert bench.main(["--ledger-summary", str(path), "--ledger-target", "0.5", "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["coverage_target"] == 0.5
    assert summary["runs_for_target"] == 3


def test_a_bad_target_is_refused_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path / "one.jsonl", [_document(0.10, "2026-01-01T00:00:00Z")])
    assert bench.main(["--ledger-summary", str(path), "--ledger-target", "1.5"]) == 2
    assert "target" in capsys.readouterr().err


def test_a_single_run_is_not_called_stable(tmp_path: Path) -> None:
    path = _write(tmp_path / "one.jsonl", [_document(0.10, "2026-01-01T00:00:00Z")])
    row = bench.summarise_ledger(path)["rows"][0]
    assert row["relative_width"] == 0.0
    assert row["stable"] is False


def test_one_step_is_not_called_a_trend(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "two.jsonl",
        [_document(0.10, "2026-01-01T00:00:00Z"), _document(0.20, "2026-01-02T00:00:00Z")],
    )
    row = bench.summarise_ledger(path)["rows"][0]
    assert row["trend_stable"] is False


def test_two_steps_can_be_called_a_trend(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "three.jsonl",
        [
            _document(0.10, "2026-01-01T00:00:00Z"),
            _document(0.20, "2026-01-02T00:00:00Z"),
            _document(0.30, "2026-01-03T00:00:00Z"),
        ],
    )
    row = bench.summarise_ledger(path)["rows"][0]
    assert row["trend_stable"] is True


def test_a_single_run_is_marked_single(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path / "one.jsonl", [_document(0.10, "2026-01-01T00:00:00Z")])
    assert bench.main(["--ledger-summary", str(path)]) == 0
    assert "single" in capsys.readouterr().out


def test_append_syncs_the_line_before_returning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    real = os.fsync

    def spy(fileno: int) -> None:
        calls.append(fileno)
        real(fileno)

    monkeypatch.setattr(os, "fsync", spy)
    bench.append_runs(tmp_path / "ledger.jsonl", [_payload(0.10)])
    assert calls
