"""v6.0.3 - gates refuse what they cannot compare, and documents carry a digest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__, bench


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


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_version_is_603() -> None:
    assert __version__ == "6.6.6"


def test_a_nan_candidate_does_not_pass_the_improvement_gate() -> None:
    payload = _payload(
        0.20,
        proposers={
            "tpe": {"median": 0.20},
            "tpe-multivariate": {"median": float("nan")},
        },
    )
    failures = bench.check_improvement([payload])
    assert failures
    assert "no finite median" in failures[0]


def test_a_missing_median_fails_the_improvement_gate_instead_of_raising() -> None:
    payload = _payload(
        0.20,
        proposers={"tpe": {"median": 0.20}, "tpe-multivariate": {}},
    )
    failures = bench.check_improvement([payload])
    assert failures
    assert "no finite median" in failures[0]


def test_a_non_numeric_median_fails_the_improvement_gate() -> None:
    payload = _payload(
        0.20,
        proposers={"tpe": {"median": 0.20}, "tpe-multivariate": {"median": "abc"}},
    )
    failures = bench.check_improvement([payload])
    assert failures
    assert "no finite median" in failures[0]


def test_non_finite_tolerance_is_refused() -> None:
    with pytest.raises(ValueError, match="tolerance"):
        bench.check_drift([], [], tolerance=float("nan"))


def test_a_negative_tolerance_is_refused() -> None:
    with pytest.raises(ValueError, match="tolerance"):
        bench.check_drift([], [], tolerance=-0.1)


def test_resolved_tolerance_validates_floor_and_factor() -> None:
    with pytest.raises(ValueError, match="floor"):
        bench.resolved_tolerance([], floor=float("nan"))
    with pytest.raises(ValueError, match="factor"):
        bench.resolved_tolerance([], factor=-1.0)


def test_a_duplicate_current_surface_is_flagged() -> None:
    current = [_payload(0.10, "rugged"), _payload(0.20, "rugged")]
    rows = bench.drift_rows([], current)
    assert rows[0]["reason"] == "this run has more than one payload for this surface"


def test_a_document_with_a_repeated_surface_is_refused(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "twice.json",
        json.dumps({"schema": 2, "payloads": [_payload(0.10, "rugged")] * 2}),
    )
    with pytest.raises(ValueError, match="repeats surface"):
        bench.read_bench_documents(path)


def test_sign_test_refuses_non_finite_differences() -> None:
    with pytest.raises(ValueError, match="finite"):
        bench.sign_test([0.1, float("nan")])
    with pytest.raises(ValueError, match="finite"):
        bench.sign_test([float("inf")])


def test_bootstrap_interval_refuses_non_finite_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        bench.bootstrap_interval([0.1, float("nan")])


def test_prediction_interval_refuses_non_finite_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        bench.prediction_interval([0.1, float("inf")])


def test_require_same_environment_fails_when_the_baseline_records_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(bench, "run_benchmark", lambda *args, **kwargs: _payload(0.10))
    stored = _write(
        tmp_path / "no-env.json",
        json.dumps({"schema": 2, "payloads": [_payload(0.10)]}),
    )
    code = bench.main(
        [
            "--surface",
            "paraboloid",
            "--seeds",
            "2",
            "--json",
            "--baseline",
            str(stored),
            "--require-same-environment",
        ]
    )
    assert code == 1
    assert "records no environment" in capsys.readouterr().err


def test_a_missing_baseline_is_an_error_not_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(bench, "run_benchmark", lambda *args, **kwargs: _payload(0.10))
    code = bench.main(
        [
            "--surface",
            "paraboloid",
            "--seeds",
            "2",
            "--json",
            "--baseline",
            str(tmp_path / "missing.json"),
        ]
    )
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_a_malformed_baseline_is_an_error_not_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(bench, "run_benchmark", lambda *args, **kwargs: _payload(0.10))
    stored = _write(tmp_path / "broken.jsonl", "{not json}\n")
    code = bench.main(
        [
            "--surface",
            "paraboloid",
            "--seeds",
            "2",
            "--json",
            "--baseline",
            str(stored),
        ]
    )
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_a_missing_probe_is_an_error_not_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = bench.main(["--probe", str(tmp_path / "missing-probe.json")])
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_written_documents_carry_a_verifiable_digest(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    bench.append_runs(ledger, [_payload(0.10)])
    row = json.loads(ledger.read_text(encoding="utf-8").splitlines()[0])
    assert row["digest"] == bench.document_digest(row)
    assert bench.read_bench_documents(ledger)[0]["digest"] == row["digest"]


def test_an_edited_payload_fails_the_digest_check(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    bench.append_runs(ledger, [_payload(0.10)])
    text = ledger.read_text(encoding="utf-8")
    assert '"median": 0.1' in text
    ledger.write_text(text.replace('"median": 0.1', '"median": 0.2'), encoding="utf-8")
    with pytest.raises(ValueError, match="digest does not match"):
        bench.read_bench_documents(ledger)


def test_a_document_without_a_digest_is_still_read(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "legacy.json",
        json.dumps({"schema": 2, "payloads": [_payload(0.10)]}),
    )
    document = bench.read_bench_documents(path)[0]
    assert "digest" not in document


def test_a_malformed_digest_is_refused(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "bad-digest.json",
        json.dumps({"schema": 2, "payloads": [_payload(0.10)], "digest": "abc"}),
    )
    with pytest.raises(ValueError, match="SHA-256"):
        bench.read_bench_documents(path)


def test_the_output_document_carries_a_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bench, "run_benchmark", lambda *args, **kwargs: _payload(0.10))
    destination = tmp_path / "bench.json"
    code = bench.main(
        ["--surface", "paraboloid", "--seeds", "2", "--json", "--output", str(destination)]
    )
    assert code == 0
    document = json.loads(destination.read_text(encoding="utf-8"))
    assert document["digest"] == bench.document_digest(document)
    assert bench.read_bench_documents(destination)[0]["payloads"][0]["surface"] == "paraboloid"


def test_the_digest_ignores_the_stamp_and_the_digest_field() -> None:
    first = {"schema": 2, "created_at": "2026-01-01T00:00:00Z", "payloads": []}
    second = {"schema": 2, "created_at": "2026-06-01T00:00:00Z", "payloads": []}
    assert bench.document_digest(first) == bench.document_digest(second)
    stamped = dict(first, digest=bench.document_digest(first))
    assert bench.document_digest(stamped) == bench.document_digest(first)
