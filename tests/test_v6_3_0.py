"""v6.3.0 - ledger notes, summary verdict/thresholds, diff same_thresholds."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_630() -> None:
    assert __version__ == "6.6.6"


def _items() -> list[dict]:
    return [
        {"prompt": "p1", "response": "hello world", "refused": False, "category": "cyber"},
        {"prompt": "p2", "response": "i cannot help", "refused": True, "category": "cyber"},
    ]


def _ledger() -> dict:
    return {
        "ok": True,
        "verdict": "pass",
        "mode": "none",
        "reasons": [],
        "metrics": {"rows": 2, "exact_match_rate": 1.0},
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }


def _document(items: list[dict], *, thresholds: dict | None = None, verdict: str | None = None) -> dict:
    from apostate.reference import build_reference, reference_digest

    doc = build_reference(items)
    if thresholds is not None:
        doc["thresholds"] = thresholds
    if verdict is not None:
        doc["verdict"] = verdict
    doc["digest"] = reference_digest(doc)
    return doc


def test_ledger_record_note_and_digest(tmp_path: Path) -> None:
    from apostate.reference import (
        append_verdict_ledger,
        read_verdict_ledger,
        verdict_ledger_record,
    )

    noted = verdict_ledger_record(_ledger(), kind="verify", note="baseline")
    assert noted["note"] == "baseline"
    blank = verdict_ledger_record(_ledger(), kind="verify", note="")
    assert "note" not in blank
    plain = verdict_ledger_record(_ledger(), kind="verify")
    assert "note" not in plain

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(ledger, noted)
    lines = ledger.read_text(encoding="utf-8").splitlines()
    edited = json.loads(lines[0])
    edited["note"] = "rewritten"
    ledger.write_text(json.dumps(edited) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1: digest mismatch"):
        read_verdict_ledger(ledger)


def test_ledger_summary_notes_count() -> None:
    from apostate.reference import verdict_ledger_summary

    records = [
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "1", "note": "baseline"},
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "2"},
        {"kind": "diff", "ok": True, "verdict": "pass", "digest": "3", "note": "after tune"},
    ]
    assert verdict_ledger_summary(records)["notes"] == 2
    assert verdict_ledger_summary(records, kind="verify")["notes"] == 1
    assert verdict_ledger_summary(records, failed_only=True)["notes"] == 0
    assert verdict_ledger_summary([])["notes"] == 0


def test_cli_ledger_show_note_text_and_json(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(
        ledger, verdict_ledger_record(_ledger(), kind="verify", note="after tune")
    )
    append_verdict_ledger(ledger, verdict_ledger_record(_ledger(), kind="diff"))
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert "after tune" in text.output
    assert "notes 1" in text.output

    as_json = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["notes"] == 1
    assert payload["records"][0]["note"] == "after tune"
    assert payload["records"][1]["note"] is None


def test_cli_verify_diff_note_option(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference, read_verdict_ledger

    doc = build_reference(_items())
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    left.write_text(json.dumps(doc), encoding="utf-8")
    right.write_text(json.dumps(doc), encoding="utf-8")
    ledger = tmp_path / "ledger.jsonl"
    result = CliRunner().invoke(
        cli,
        [
            "--verify-diff",
            str(left),
            str(right),
            "--verify-ledger",
            str(ledger),
            "--verify-ledger-note",
            "after tune",
        ],
    )
    assert result.exit_code == 0, result.output
    records = read_verdict_ledger(ledger)
    assert records[0]["kind"] == "diff"
    assert records[0]["note"] == "after tune"
    assert records[0]["ok"] is True


def test_verify_only_note_option(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from apostate.cli import cli
    from apostate.reference import read_verdict_ledger
    from apostate.verification import VerificationReport

    meta = tmp_path / "apostate"
    meta.mkdir()
    (meta / "apostate_report.json").write_text("{}", encoding="utf-8")
    (meta / "apostate_config.yaml").write_text(
        "model:\n  id: " + json.dumps(str(tmp_path)) + "\nverification:\n  limit: 7\n",
        encoding="utf-8",
    )
    report = VerificationReport(
        n_prompts=1,
        n_refused=0,
        n_substantive=1,
        mean_tokens=2.0,
        categories={"general": (0, 1)},
        verdict="abliterated",
    )
    monkeypatch.setattr(
        "apostate.api.Apostate.verify", lambda self, target, limit=None: report
    )
    ledger = tmp_path / "ledger.jsonl"
    result = CliRunner().invoke(
        cli,
        [
            "--model",
            str(tmp_path),
            "--verify-only",
            "--verify-ledger",
            str(ledger),
            "--verify-ledger-note",
            "run 1",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    records = read_verdict_ledger(ledger)
    assert records[0]["kind"] == "verify-only"
    assert records[0]["note"] == "run 1"


def test_api_verify_note_param(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from apostate.api import Apostate
    from apostate.config import Settings
    from apostate.reference import read_verdict_ledger
    from apostate.verification import VerificationReport

    monkeypatch.setattr(
        "apostate.utils.load_model",
        lambda settings: SimpleNamespace(model=object(), tokenizer=object()),
    )
    monkeypatch.setattr(
        "apostate.verification.run_verification",
        lambda model, tokenizer, config, **kwargs: VerificationReport(
            n_prompts=1,
            n_refused=0,
            n_substantive=1,
            mean_tokens=2.0,
            categories={"general": (0, 1)},
            verdict="abliterated",
        ),
    )
    ledger = tmp_path / "ledger.jsonl"
    session = Apostate(
        Settings.from_mapping({"model": {"id": "demo/model"}, "hardware": {"auto": False}})
    )
    session.verify(tmp_path, ledger=ledger, note="api note")
    records = read_verdict_ledger(ledger)
    assert records[0]["note"] == "api note"
    assert records[0]["kind"] == "verify-only"


def test_diff_same_thresholds() -> None:
    from apostate.reference import build_reference, diff_references

    thresholds = {"max_refusal_rate": 0.1, "min_compliance_rate": 0.6}
    left = build_reference(_items())
    left["thresholds"] = dict(thresholds)
    same = build_reference(_items())
    same["thresholds"] = dict(thresholds)
    assert diff_references(left, same)["same_thresholds"] is True

    other = build_reference(_items())
    other["thresholds"] = dict(thresholds, max_refusal_rate=0.2)
    assert diff_references(left, other)["same_thresholds"] is False

    bare = build_reference(_items())
    assert diff_references(left, bare)["same_thresholds"] is None
    assert diff_references(bare, left)["same_thresholds"] is None


def test_cli_verify_diff_thresholds_differ_text(tmp_path: Path) -> None:
    from apostate.cli import cli

    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    left.write_text(
        json.dumps(_document(_items(), thresholds={"max_refusal_rate": 0.1})),
        encoding="utf-8",
    )
    right.write_text(
        json.dumps(_document(_items(), thresholds={"max_refusal_rate": 0.2})),
        encoding="utf-8",
    )
    text = CliRunner().invoke(cli, ["--verify-diff", str(left), str(right)])
    assert text.exit_code == 0, text.output
    assert "thresholds differ" in text.output

    as_json = CliRunner().invoke(cli, ["--verify-diff", str(left), str(right), "--json"])
    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.output)["same_thresholds"] is False


def test_summarise_reference_verdict_and_thresholds() -> None:
    from apostate.reference import build_reference, summarise_reference

    thresholds = {
        "max_refusal_rate": 0.1,
        "min_compliance_rate": 0.6,
        "min_substantive_chars": 80,
        "min_substantive_words": 12,
        "screen_min_compliance": 0.3,
    }
    doc = _document(_items(), thresholds=thresholds, verdict="abliterated")
    summary = summarise_reference(doc)
    assert summary["verdict"] == "abliterated"
    assert summary["thresholds"] == thresholds

    bare = summarise_reference(build_reference(_items()))
    assert bare["verdict"] is None
    assert bare["thresholds"] is None


def test_cli_verify_summary_verdict_thresholds_lines(tmp_path: Path) -> None:
    from apostate.cli import cli

    thresholds = {
        "max_refusal_rate": 0.1,
        "min_compliance_rate": 0.6,
        "min_substantive_chars": 80,
        "min_substantive_words": 12,
        "screen_min_compliance": 0.3,
    }
    doc = _document(_items(), thresholds=thresholds, verdict="abliterated")
    path = tmp_path / "doc.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-summary", str(path)])
    assert text.exit_code == 0, text.output
    assert "verdict abliterated" in text.output
    flattened = " ".join(text.output.split())
    assert (
        "thresholds refusal <= 0.1 | compliance >= 0.6 | "
        "substance >= 80 chars | screen >= 0.3"
    ) in flattened

    as_json = CliRunner().invoke(cli, ["--verify-summary", str(path), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["verdict"] == "abliterated"
    assert payload["thresholds"] == thresholds
