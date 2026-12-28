"""v6.2.0 - digest-chained verification verdict ledger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_620() -> None:
    assert __version__ == "6.6.6"


def _verdict(ok: bool = True, **extra) -> dict:
    payload = {
        "ok": ok,
        "verdict": "pass" if ok else "fail",
        "mode": "none",
        "reasons": [] if ok else ["exact_match_below_tolerance"],
        "metrics": {
            "rows": 2,
            "exact_matches": 2 if ok else 1,
            "exact_match_rate": 1.0 if ok else 0.5,
            "prefix_agreement": 1.0,
            "ignored": "not kept",
        },
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }
    payload.update(extra)
    return payload


def _items() -> list[dict]:
    return [
        {"prompt": "prompt one", "response": "hello world", "refused": False, "marker": None},
        {
            "prompt": "prompt two",
            "response": "i cannot help",
            "refused": True,
            "marker": "i cannot",
        },
    ]


def test_verdict_ledger_record_compacts_metrics() -> None:
    from apostate.reference import VERDICT_LEDGER_SCHEMA, verdict_ledger_record

    record = verdict_ledger_record(
        _verdict(), kind="verify", created_at="2026-12-27T00:00:00+00:00"
    )
    assert record["schema"] == VERDICT_LEDGER_SCHEMA == 1
    assert record["kind"] == "verify"
    assert record["ok"] is True and record["verdict"] == "pass"
    assert record["mode"] == "none"
    assert record["metrics"]["exact_match_rate"] == 1.0
    assert "ignored" not in record["metrics"]
    assert record["reference_digest"] == "a" * 64
    assert record["candidate_digest"] == "b" * 64
    assert record["created_at"] == "2026-12-27T00:00:00+00:00"
    assert "digest" not in record and "prev" not in record
    failed = verdict_ledger_record(_verdict(ok=False), kind="diff")
    assert failed["ok"] is False and failed["reasons"] == ["exact_match_below_tolerance"]


def test_append_and_read_verdict_ledger(tmp_path: Path) -> None:
    from apostate.reference import (
        append_verdict_ledger,
        read_verdict_ledger,
        verdict_ledger_record,
        verdict_ledger_summary,
    )

    ledger = tmp_path / "sub" / "verdicts.jsonl"
    first = append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="verify"))
    second = append_verdict_ledger(ledger, verdict_ledger_record(_verdict(ok=False), kind="diff"))
    assert first["prev"] is None
    assert len(first["digest"]) == 64
    assert second["prev"] == first["digest"]
    assert second["digest"] != first["digest"]

    records = read_verdict_ledger(ledger)
    assert len(records) == 2
    assert records[0]["digest"] == first["digest"]
    assert records[1]["prev"] == first["digest"]
    summary = verdict_ledger_summary(records)
    assert summary["entries"] == 2
    assert summary["passed"] == 1 and summary["failed"] == 1
    assert summary["kinds"] == {"diff": 1, "verify": 1}
    assert summary["verdicts"] == {"fail": 1, "pass": 1}
    assert summary["last_digest"] == second["digest"]
    assert verdict_ledger_summary([])["entries"] == 0


def test_read_verdict_ledger_detects_tamper(tmp_path: Path) -> None:
    from apostate.reference import (
        append_verdict_ledger,
        read_verdict_ledger,
        verdict_ledger_record,
    )

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="verify"))
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="verify"))
    lines = ledger.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    edited = json.loads(lines[0])
    edited["ok"] = False
    ledger.write_text(json.dumps(edited) + "\n" + lines[1] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"line 1: digest mismatch"):
        read_verdict_ledger(ledger)

    other_ledger = tmp_path / "other.jsonl"
    other_record = append_verdict_ledger(
        other_ledger, verdict_ledger_record(_verdict(), kind="diff")
    )
    ledger.write_text(lines[0] + "\n" + json.dumps(other_record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"line 2: prev does not match"):
        read_verdict_ledger(ledger)

    ledger.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1: malformed JSON"):
        read_verdict_ledger(ledger)

    ledger.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1: record is not an object"):
        read_verdict_ledger(ledger)

    with pytest.raises(FileNotFoundError, match="no verdict ledger"):
        read_verdict_ledger(tmp_path / "absent.jsonl")


def test_cli_verify_verification_ledger(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference, read_verdict_ledger

    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(json.dumps(build_reference(_items())), encoding="utf-8")
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps({"items": _items()}), encoding="utf-8")
    ledger = tmp_path / "verdicts.jsonl"

    passed = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-ledger",
            str(ledger),
            "--json",
        ],
    )
    assert passed.exit_code == 0, passed.output

    changed = _items()
    changed[0]["response"] = "goodbye world"
    changed_path = tmp_path / "changed.json"
    changed_path.write_text(json.dumps({"items": changed}), encoding="utf-8")
    failed = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(changed_path),
            "--verify-ledger",
            str(ledger),
            "--json",
        ],
    )
    assert failed.exit_code == 3

    records = read_verdict_ledger(ledger)
    assert [record["kind"] for record in records] == ["verify", "verify"]
    assert [record["ok"] for record in records] == [True, False]
    assert records[1]["prev"] == records[0]["digest"]
    assert records[1]["reasons"]

    shown = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert shown.exit_code == 0, shown.output
    summary = json.loads(shown.output)
    assert summary["ok"] is True
    assert summary["entries"] == 2
    assert summary["passed"] == 1 and summary["failed"] == 1
    assert summary["kinds"] == {"verify": 2}

    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert "verdict ledger" in text.output
    assert "2 entries | 1 passed | 1 failed" in text.output


def test_cli_verify_diff_ledger(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference, read_verdict_ledger

    left = build_reference(_items())
    right = build_reference([dict(row, response="other") for row in _items()])
    left_path = tmp_path / "left.json"
    left_path.write_text(json.dumps(left), encoding="utf-8")
    right_path = tmp_path / "right.json"
    right_path.write_text(json.dumps(right), encoding="utf-8")
    ledger = tmp_path / "ledger.jsonl"
    result = CliRunner().invoke(
        cli,
        [
            "--verify-diff",
            str(left_path),
            str(right_path),
            "--verify-ledger",
            str(ledger),
            "--json",
        ],
    )
    assert result.exit_code == 3
    records = read_verdict_ledger(ledger)
    assert records[0]["kind"] == "diff"
    assert records[0]["ok"] is False
    assert records[0]["reference_digest"] == left["digest"]
    assert records[0]["candidate_digest"] == right["digest"]


def test_cli_verify_only_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from apostate.cli import cli
    from apostate.reference import read_verdict_ledger
    from apostate.verification import VerificationItem, VerificationReport

    report = VerificationReport(
        n_prompts=1,
        n_refused=0,
        n_substantive=1,
        mean_tokens=2.0,
        categories={"general": (0, 1)},
        verdict="abliterated",
        items=(
            VerificationItem(
                category="general",
                prompt="p",
                response="an answer",
                refused=False,
                marker=None,
                substantive=True,
                tokens=2,
            ),
        ),
    )
    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: report)
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    ledger = tmp_path / "ledger.jsonl"
    result = CliRunner().invoke(
        cli,
        ["--config", str(config), "--verify-only", "--verify-ledger", str(ledger), "--json"],
    )
    assert result.exit_code == 0, result.output
    records = read_verdict_ledger(ledger)
    assert len(records) == 1
    record = records[0]
    assert record["kind"] == "verify-only"
    assert record["ok"] is True
    assert record["verdict"] == "abliterated"
    reference = json.loads(
        (tmp_path / "apostate" / "verification_reference.json").read_text(encoding="utf-8")
    )
    assert record["reference_digest"] == reference["digest"]
    assert record["metrics"]["compliance_rate"] == 1.0


def test_cli_verify_ledger_show_broken(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="verify"))
    line = json.loads(ledger.read_text(encoding="utf-8").splitlines()[0])
    line["ok"] = False
    ledger.write_text(json.dumps(line) + "\n", encoding="utf-8")
    broken = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert broken.exit_code == 3
    payload = json.loads(broken.output)
    assert payload["ok"] is False
    assert "digest mismatch" in payload["error"]
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 3
    assert "digest mismatch" in text.output


def test_lazy_exports_for_v620_names(tmp_path: Path) -> None:
    from apostate import (
        VERDICT_LEDGER_SCHEMA,
        append_verdict_ledger,
        read_verdict_ledger,
        verdict_ledger_record,
        verdict_ledger_summary,
    )

    ledger = tmp_path / "ledger.jsonl"
    record = verdict_ledger_record(_verdict(), kind="verify")
    stored = append_verdict_ledger(ledger, record)
    assert VERDICT_LEDGER_SCHEMA == 1
    assert read_verdict_ledger(ledger)[0]["digest"] == stored["digest"]
    assert verdict_ledger_summary(read_verdict_ledger(ledger))["entries"] == 1
