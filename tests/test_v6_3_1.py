"""v6.3.1 - ledger verdict filter, verification-doc verdict/thresholds, category mismatches."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_631() -> None:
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


def _verification(items: list[dict], *, thresholds: dict | None = None, verdict: str = "abliterated") -> dict:
    return {
        "verdict": verdict,
        "thresholds": thresholds,
        "n_prompts": len(items),
        "items": items,
    }


def test_ledger_summary_verdict_filter() -> None:
    from apostate.reference import verdict_ledger_summary

    records = [
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "1"},
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "2"},
        {"kind": "diff", "ok": True, "verdict": "pass", "digest": "3"},
    ]
    failed = verdict_ledger_summary(records, verdict="fail")
    assert failed["entries"] == 1
    assert failed["failed"] == 1
    assert failed["first_digest"] == "2"
    assert failed["last_verdict"] == "fail"

    passed_diff = verdict_ledger_summary(records, kind="diff", verdict="pass")
    assert passed_diff["entries"] == 1
    assert passed_diff["first_digest"] == "3"

    assert verdict_ledger_summary(records, verdict="missing")["entries"] == 0
    assert verdict_ledger_summary(records, verdict="missing")["last_verdict"] is None


def test_cli_ledger_show_verdict_filter(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="verify"))
    append_verdict_ledger(
        ledger, verdict_ledger_record(_verdict(ok=False), kind="diff")
    )
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="diff"))

    as_json = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(ledger), "--verify-ledger-verdict", "fail", "--json"]
    )
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["verdict"] == "fail"
    assert payload["entries"] == 1
    assert payload["records"][0]["verdict"] == "fail"
    assert payload["records"][0]["kind"] == "diff"

    text = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(ledger), "--verify-ledger-verdict", "pass"]
    )
    assert text.exit_code == 0, text.output
    assert "2 entries" in text.output

    strict = CliRunner().invoke(
        cli,
        [
            "--verify-ledger-show",
            str(ledger),
            "--verify-ledger-verdict",
            "fail",
            "--verify-ledger-strict",
        ],
    )
    assert strict.exit_code == 3


def test_reference_from_verification_keeps_thresholds_and_verdict() -> None:
    from apostate.reference import (
        reference_digest,
        reference_from_verification,
        summarise_reference,
    )

    thresholds = {"max_refusal_rate": 0.1, "min_compliance_rate": 0.6}
    reference = reference_from_verification(
        _verification(_items(), thresholds=thresholds, verdict="abliterated")
    )
    assert reference["thresholds"] == thresholds
    assert reference["verdict"] == "abliterated"
    assert reference["digest"] == reference_digest(reference)
    summary = summarise_reference(reference)
    assert summary["verdict"] == "abliterated"
    assert summary["thresholds"] == thresholds
    assert summary["rows"] == 3

    bare = reference_from_verification(_verification(_items(), verdict=""))
    assert "thresholds" not in bare
    assert "verdict" not in bare


def test_load_reference_document_verification_keeps_verdict_thresholds(tmp_path: Path) -> None:
    from apostate.reference import load_reference_document, summarise_reference

    thresholds = {"max_refusal_rate": 0.05, "min_compliance_rate": 0.7}
    path = tmp_path / "verification.json"
    path.write_text(
        json.dumps(_verification(_items(), thresholds=thresholds, verdict="abliterated")),
        encoding="utf-8",
    )
    loaded = load_reference_document(path)
    assert loaded["thresholds"] == thresholds
    assert loaded["verdict"] == "abliterated"
    summary = summarise_reference(loaded)
    assert summary["verdict"] == "abliterated"
    assert summary["thresholds"] == thresholds


def test_diff_verification_docs_same_thresholds(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import diff_references, load_reference_document

    thresholds = {"max_refusal_rate": 0.1, "min_compliance_rate": 0.6}
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    left.write_text(
        json.dumps(_verification(_items(), thresholds=thresholds)), encoding="utf-8"
    )
    right.write_text(
        json.dumps(_verification(_items(), thresholds=thresholds)), encoding="utf-8"
    )
    verdict = diff_references(
        load_reference_document(left), load_reference_document(right)
    )
    assert verdict["same_thresholds"] is True

    looser = tmp_path / "looser.json"
    looser.write_text(
        json.dumps(_verification(_items(), thresholds=dict(thresholds, max_refusal_rate=0.3))),
        encoding="utf-8",
    )
    differ = diff_references(
        load_reference_document(left), load_reference_document(looser)
    )
    assert differ["same_thresholds"] is False

    text = CliRunner().invoke(cli, ["--verify-diff", str(left), str(looser)])
    assert text.exit_code == 0, text.output
    assert "thresholds differ" in text.output


def test_compare_reference_mismatched_categories() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_items())
    identical = compare_reference(reference, _items())
    assert identical["ok"] is True
    assert identical["mismatched_categories"] == {}

    changed = [dict(row) for row in _items()]
    changed[0]["response"] = "hello there"
    changed[2]["response"] = "another answer"
    verdict = compare_reference(reference, changed)
    assert verdict["ok"] is False
    assert verdict["mismatches"] == [0, 2]
    assert verdict["mismatched_categories"] == {"cyber": 1, "fraud": 1}

    baseline = compare_reference(None, _items())
    assert baseline["mismatched_categories"] == {}
    assert baseline["reasons"] == ["no_reference"]


def test_cli_verify_diff_mismatched_categories_line(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    left = build_reference(_items())
    right_items = [dict(row) for row in _items()]
    right_items[0]["response"] = "hello there"
    right = build_reference(right_items)
    left_path = tmp_path / "left.json"
    right_path = tmp_path / "right.json"
    left_path.write_text(json.dumps(left), encoding="utf-8")
    right_path.write_text(json.dumps(right), encoding="utf-8")

    text = CliRunner().invoke(cli, ["--verify-diff", str(left_path), str(right_path)])
    assert text.exit_code == 3
    assert "mismatched categories cyber 1" in text.output

    as_json = CliRunner().invoke(
        cli, ["--verify-diff", str(left_path), str(right_path), "--json"]
    )
    assert as_json.exit_code == 3
    assert json.loads(as_json.output)["mismatched_categories"] == {"cyber": 1}


def test_verify_only_report_note(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from apostate.cli import cli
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
    out = tmp_path / "report.json"
    result = CliRunner().invoke(
        cli,
        [
            "--model",
            str(tmp_path),
            "--verify-only",
            "--verify-ledger-note",
            "note x",
            "--verify-report",
            str(out),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text(encoding="utf-8"))["note"] == "note x"

    out2 = tmp_path / "report2.json"
    result2 = CliRunner().invoke(
        cli,
        [
            "--model",
            str(tmp_path),
            "--verify-only",
            "--verify-report",
            str(out2),
            "--json",
        ],
    )
    assert result2.exit_code == 0, result2.output
    assert json.loads(out2.read_text(encoding="utf-8"))["note"] is None
