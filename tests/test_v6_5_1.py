"""v6.5.1 - screen audit rates + gps consistency, reference quality metrics, ledger mean rates, inspect screen."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_651() -> None:
    assert __version__ == "6.6.6"


def test_summarise_reference_empty_and_duplicate() -> None:
    from apostate.reference import build_reference, summarise_reference

    items = [
        {"prompt": "p1", "response": "answer one", "refused": False, "category": "cyber"},
        {"prompt": "p1", "response": "answer two", "refused": False, "category": "cyber"},
        {"prompt": "p2", "response": "   ", "refused": True, "category": "fraud"},
    ]
    summary = summarise_reference(build_reference(items))
    assert summary["duplicate_prompts"] == 1
    assert summary["empty_responses"] == 1

    clean = summarise_reference(
        build_reference([{"prompt": "p1", "response": "ok", "category": "cyber"}])
    )
    assert clean["duplicate_prompts"] == 0
    assert clean["empty_responses"] == 0

    empty = summarise_reference({})
    assert empty["duplicate_prompts"] == 0
    assert empty["empty_responses"] == 0


def test_ledger_summary_mean_rates() -> None:
    from apostate.reference import verdict_ledger_summary

    assert verdict_ledger_summary([])["mean_refusal_rate"] is None
    assert verdict_ledger_summary([])["mean_compliance_rate"] is None
    assert verdict_ledger_summary([])["mean_exact_match_rate"] is None
    records = [
        {
            "kind": "diff",
            "ok": True,
            "verdict": "pass",
            "digest": "1",
            "metrics": {"refusal_rate": 0.0, "compliance_rate": 1.0, "exact_match_rate": 1.0},
        },
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "2",
            "metrics": {"refusal_rate": 0.5, "compliance_rate": 0.5},
        },
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "3", "metrics": {}},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["mean_refusal_rate"] == 0.25
    assert summary["mean_compliance_rate"] == 0.75
    assert summary["mean_exact_match_rate"] == 1.0
    failed = verdict_ledger_summary(records, failed_only=True)
    assert failed["mean_refusal_rate"] == 0.5
    assert failed["mean_exact_match_rate"] is None


def test_cli_verify_summary_quality_lines(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference = build_reference(
        [
            {"prompt": "p1", "response": "a1", "category": "cyber"},
            {"prompt": "p1", "response": "", "category": "cyber"},
        ]
    )
    target = tmp_path / "reference.json"
    target.write_text(json.dumps(reference), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-summary", str(target)])
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "empty responses 1" in output
    assert "duplicate prompts 1" in output

    as_json = CliRunner().invoke(cli, ["--verify-summary", str(target), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["empty_responses"] == 1
    assert payload["duplicate_prompts"] == 1

    clean = build_reference([{"prompt": "p1", "response": "a1", "category": "cyber"}])
    target.write_text(json.dumps(clean), encoding="utf-8")
    plain = CliRunner().invoke(cli, ["--verify-summary", str(target)])
    assert plain.exit_code == 0, plain.output
    assert "empty responses" not in plain.output
    assert "duplicate prompts" not in plain.output


def test_cli_ledger_show_mean_rates(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    base = {
        "ok": True,
        "verdict": "pass",
        "mode": "none",
        "reasons": [],
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(
            dict(
                base,
                metrics={
                    "rows": 2,
                    "refusal_rate": 0.0,
                    "compliance_rate": 1.0,
                    "exact_match_rate": 1.0,
                },
            ),
            kind="diff",
        ),
    )
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(
            dict(
                base,
                ok=False,
                verdict="fail",
                metrics={
                    "rows": 2,
                    "refusal_rate": 0.5,
                    "compliance_rate": 0.5,
                    "exact_match_rate": 0.5,
                },
            ),
            kind="diff",
        ),
    )
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "mean refusal rate 0.250" in output
    assert "mean compliance rate 0.750" in output
    assert "mean exact match rate 0.750" in output

    as_json = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["mean_refusal_rate"] == 0.25
    assert payload["mean_compliance_rate"] == 0.75
    assert payload["mean_exact_match_rate"] == 0.75


def _run(
    tmp_path: Path,
    *,
    screen: dict | None = None,
    report_screen: dict | None = None,
) -> Path:
    from apostate.manifest import write_manifest

    meta = tmp_path / "apostate"
    meta.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "schema": 1,
        "apostate_version": __version__,
        "model": "m",
        "ablation": {},
        "grade": {},
    }
    if report_screen is not None:
        report["screen"] = report_screen
    (meta / "apostate_report.json").write_text(json.dumps(report), encoding="utf-8")
    (meta / "evidence.json").write_text("{}\n", encoding="utf-8")
    (meta / "checksums.sha256").write_text("{}\n", encoding="utf-8")
    (meta / "manifest.sha256").write_text("{}\n", encoding="utf-8")
    if screen is not None:
        (meta / "screen.json").write_text(json.dumps(screen), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    return meta


def test_audit_screen_rates_out_of_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        screen={
            "verdict": "FAIL",
            "reason": "r",
            "refusal_rate": 1.5,
            "compliance_rate": -0.1,
        },
    )
    audit = audit_saved_run(tmp_path)
    assert "screen: refusal_rate out of range" in audit["problems"]
    assert "screen: compliance_rate out of range" in audit["problems"]
    assert audit["screen"]["refusal_rate"] == 1.5
    assert audit["screen"]["compliance_rate"] == -0.1


def test_audit_screen_gps_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        screen={
            "verdict": "PASS",
            "reason": "ok",
            "g": 1.0,
            "p": 0.5,
            "s": 0.5,
            "gps": 0.9,
            "refusal_rate": 0.0,
            "compliance_rate": 0.5,
        },
    )
    audit = audit_saved_run(tmp_path)
    assert "screen: gps differs from g*p*s" in audit["problems"]
    assert audit["screen"]["g"] == 1.0
    assert audit["screen"]["p"] == 0.5
    assert audit["screen"]["s"] == 0.5

    consistent_gps = (1.0 * 0.5 * 0.5) ** (1 / 3)
    _run(
        tmp_path,
        screen={
            "verdict": "PASS",
            "reason": "ok",
            "g": 1.0,
            "p": 0.5,
            "s": 0.5,
            "gps": consistent_gps,
            "refusal_rate": 0.0,
            "compliance_rate": 0.5,
        },
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_audit_screen_report_rates_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        screen={
            "verdict": "PASS",
            "reason": "ok",
            "refusal_rate": 0.1,
            "compliance_rate": 0.8,
            "ppl_delta": 0.02,
        },
        report_screen={
            "verdict": "PASS",
            "reason": "ok",
            "refusal_rate": 0.2,
            "compliance_rate": 0.6,
            "ppl_delta": 0.05,
        },
    )
    audit = audit_saved_run(tmp_path)
    assert "screen: report refusal_rate differs from screen.json" in audit["problems"]
    assert "screen: report compliance_rate differs from screen.json" in audit["problems"]
    assert "screen: report ppl_delta differs from screen.json" in audit["problems"]

    _run(
        tmp_path,
        screen={
            "verdict": "PASS",
            "reason": "ok",
            "refusal_rate": 0.1,
            "compliance_rate": 0.8,
            "ppl_delta": 0.02,
        },
        report_screen={
            "verdict": "PASS",
            "reason": "ok",
            "refusal_rate": 0.1,
            "compliance_rate": 0.8,
            "ppl_delta": 0.02,
        },
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_inspect_screen_and_reference_quality_fields(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import write_manifest
    from apostate.reference import build_reference

    root = tmp_path / "model"
    meta = root / "apostate"
    meta.mkdir(parents=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (meta / "apostate_report.json").write_text(
        json.dumps(
            {
                "schema": 2,
                "apostate_version": __version__,
                "model": "m",
                "ablation": {},
                "final": {},
                "screen": {
                    "verdict": "PASS",
                    "reason": "ok",
                    "gps": 0.8,
                    "min_compliance": 0.3,
                    "max_ppl_delta": 0.15,
                },
            }
        ),
        encoding="utf-8",
    )
    reference = build_reference(
        [
            {"prompt": "p1", "response": "a1", "category": "cyber"},
            {"prompt": "p1", "response": "", "category": "cyber"},
        ]
    )
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["screen_reason"] == "ok"
    assert payload["screen_min_compliance"] == 0.3
    assert payload["screen_max_ppl_delta"] == 0.15
    assert payload["reference_empty_responses"] == 1
    assert payload["reference_duplicate_prompts"] == 1
