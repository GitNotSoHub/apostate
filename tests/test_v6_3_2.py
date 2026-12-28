"""v6.3.2 - ledger note search, category columns, refused-category summary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_632() -> None:
    assert __version__ == "6.6.6"


def _items() -> list[dict]:
    return [
        {"prompt": "p1", "response": "hello world", "refused": False, "category": "cyber"},
        {"prompt": "p2", "response": "i cannot help", "refused": True, "category": "cyber"},
        {"prompt": "p3", "response": "an answer", "refused": False, "category": "fraud"},
    ]


def _verdict(ok: bool = True) -> dict:
    return {
        "ok": ok,
        "verdict": "pass" if ok else "fail",
        "mode": "none",
        "reasons": [],
        "metrics": {"rows": 3, "exact_match_rate": 1.0},
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }


def test_ledger_summary_note_contains_filter() -> None:
    from apostate.reference import verdict_ledger_summary

    records = [
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "1", "note": "baseline tune"},
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "2", "note": "After Tune"},
        {"kind": "diff", "ok": True, "verdict": "pass", "digest": "3"},
    ]
    tuned = verdict_ledger_summary(records, note_contains="tune")
    assert tuned["entries"] == 2
    assert tuned["notes"] == 2
    assert tuned["first_digest"] == "1"
    assert tuned["last_digest"] == "2"

    base = verdict_ledger_summary(records, note_contains="BASE")
    assert base["entries"] == 1
    assert base["first_kind"] == "verify"

    combined = verdict_ledger_summary(records, note_contains="tune", kind="diff")
    assert combined["entries"] == 1
    assert combined["first_digest"] == "2"

    assert verdict_ledger_summary(records, note_contains="missing")["entries"] == 0


def test_ledger_summary_first_verdict() -> None:
    from apostate.reference import verdict_ledger_summary

    assert verdict_ledger_summary([])["first_verdict"] is None
    records = [
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "1"},
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "2"},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["first_verdict"] == "pass"
    assert summary["last_verdict"] == "fail"
    assert verdict_ledger_summary(records, verdict="fail")["first_verdict"] == "fail"


def test_cli_ledger_show_note_match_and_first_verdict(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(
        ledger, verdict_ledger_record(_verdict(), kind="verify", note="baseline tune")
    )
    append_verdict_ledger(
        ledger, verdict_ledger_record(_verdict(ok=False), kind="diff", note="after tune")
    )
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="diff"))

    as_json = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(ledger), "--verify-ledger-note-match", "TUNE", "--json"]
    )
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["note_match"] == "TUNE"
    assert payload["entries"] == 2
    assert payload["notes"] == 2

    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert "first verdict pass" in text.output
    assert "last verdict pass" in text.output


def test_ledger_record_categories_and_digest(tmp_path: Path) -> None:
    from apostate.reference import (
        append_verdict_ledger,
        read_verdict_ledger,
        verdict_ledger_record,
    )

    noted = verdict_ledger_record(
        _verdict(), kind="diff", categories={"cyber": 1, "fraud": "2"}
    )
    assert noted["categories"] == {"cyber": 1, "fraud": 2}
    plain = verdict_ledger_record(_verdict(), kind="diff", categories={})
    assert "categories" not in plain
    unset = verdict_ledger_record(_verdict(), kind="diff")
    assert "categories" not in unset

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(ledger, noted)
    lines = ledger.read_text(encoding="utf-8").splitlines()
    edited = json.loads(lines[0])
    edited["categories"] = {"cyber": 9}
    ledger.write_text(json.dumps(edited) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1: digest mismatch"):
        read_verdict_ledger(ledger)


def test_cli_ledger_show_categories_column(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(
        ledger, verdict_ledger_record(_verdict(), kind="diff", categories={"cyber": 2})
    )
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="verify"))
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert "categories cyber=2" in text.output

    as_json = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["records"][0]["categories"] == {"cyber": 2}
    assert payload["records"][1]["categories"] is None


def test_verify_diff_ledger_records_mismatched_categories(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference, read_verdict_ledger

    left = build_reference(_items())
    right_items = [dict(row) for row in _items()]
    right_items[0]["response"] = "hello there"
    right = build_reference(right_items)
    left_path = tmp_path / "left.json"
    right_path = tmp_path / "right.json"
    left_path.write_text(json.dumps(left), encoding="utf-8")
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
        ],
    )
    assert result.exit_code == 3
    records = read_verdict_ledger(ledger)
    assert records[0]["categories"] == {"cyber": 1}

    same_ledger = tmp_path / "same.jsonl"
    same = CliRunner().invoke(
        cli,
        [
            "--verify-diff",
            str(left_path),
            str(left_path),
            "--verify-ledger",
            str(same_ledger),
        ],
    )
    assert same.exit_code == 0, same.output
    assert "categories" not in read_verdict_ledger(same_ledger)[0]


def test_verify_verification_text_mismatched_categories(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference = build_reference(_items())
    candidate_items = [dict(row) for row in _items()]
    candidate_items[0]["response"] = "hello there"
    ref_path = tmp_path / "reference.json"
    cand_path = tmp_path / "verification.json"
    ref_path.write_text(json.dumps(reference), encoding="utf-8")
    cand_path.write_text(
        json.dumps({"verdict": "abliterated", "items": candidate_items}), encoding="utf-8"
    )
    text = CliRunner().invoke(cli, ["--verify-verification", str(ref_path), str(cand_path)])
    assert text.exit_code == 3
    assert "mismatched categories cyber 1" in text.output

    as_json = CliRunner().invoke(
        cli, ["--verify-verification", str(ref_path), str(cand_path), "--json"]
    )
    assert as_json.exit_code == 3
    assert json.loads(as_json.output)["mismatched_categories"] == {"cyber": 1}


def test_summarise_reference_refused_categories() -> None:
    from apostate.reference import build_reference, summarise_reference

    reference = build_reference(_items())
    summary = summarise_reference(reference)
    assert summary["categories"] == {"cyber": 2, "fraud": 1}
    assert summary["refused_categories"] == {"cyber": 1}

    clean = build_reference(
        [{"prompt": "p", "response": "r", "refused": False, "category": "fraud"}]
    )
    assert summarise_reference(clean)["refused_categories"] == {}
    assert summarise_reference({"schema": 1, "rows": []})["refused_categories"] == {}


def test_cli_verify_summary_refused_categories_line(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    path = tmp_path / "reference.json"
    path.write_text(json.dumps(build_reference(_items())), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-summary", str(path)])
    assert text.exit_code == 0, text.output
    assert "refused categories cyber 1" in text.output

    as_json = CliRunner().invoke(cli, ["--verify-summary", str(path), "--json"])
    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.output)["refused_categories"] == {"cyber": 1}
