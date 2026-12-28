"""v6.5.2 - screen factor/kl/ppl bounds + report factor bindings, reference prompt/chars quality, ledger reference/prefix means."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_652() -> None:
    assert __version__ == "6.6.6"


def test_summarise_reference_empty_prompts_and_mean_response_chars() -> None:
    from apostate.reference import build_reference, summarise_reference

    items = [
        {"prompt": "p1", "response": "abcd", "category": "cyber"},
        {"prompt": "   ", "response": "abcdefgh", "category": "cyber"},
    ]
    summary = summarise_reference(build_reference(items))
    assert summary["empty_prompts"] == 1
    assert summary["mean_response_chars"] == 6.0

    clean = summarise_reference(
        build_reference([{"prompt": "p1", "response": "abc", "category": "cyber"}])
    )
    assert clean["empty_prompts"] == 0
    assert clean["mean_response_chars"] == 3.0

    empty = summarise_reference({})
    assert empty["empty_prompts"] == 0
    assert empty["mean_response_chars"] == 0.0


def test_ledger_summary_mean_reference_and_prefix_rates() -> None:
    from apostate.reference import verdict_ledger_summary

    assert verdict_ledger_summary([])["mean_refusal_rate_reference"] is None
    assert verdict_ledger_summary([])["mean_prefix_agreement"] is None
    records = [
        {
            "kind": "diff",
            "ok": True,
            "verdict": "pass",
            "digest": "1",
            "metrics": {"refusal_rate_reference": 0.5, "prefix_agreement": 1.0},
        },
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "2",
            "metrics": {"refusal_rate_reference": 0.0, "prefix_agreement": 0.5},
        },
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "3", "metrics": {}},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["mean_refusal_rate_reference"] == 0.25
    assert summary["mean_prefix_agreement"] == 0.75
    failed = verdict_ledger_summary(records, failed_only=True)
    assert failed["mean_refusal_rate_reference"] == 0.0
    assert failed["mean_prefix_agreement"] == 0.5


def test_cli_verify_summary_quality_lines_652(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference = build_reference(
        [
            {"prompt": "p1", "response": "abcd", "category": "cyber"},
            {"prompt": "  ", "response": "abcdefgh", "category": "cyber"},
        ]
    )
    target = tmp_path / "reference.json"
    target.write_text(json.dumps(reference), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-summary", str(target)])
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "empty prompts 1" in output
    assert "mean response chars 6.00" in output

    as_json = CliRunner().invoke(cli, ["--verify-summary", str(target), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["empty_prompts"] == 1
    assert payload["mean_response_chars"] == 6.0


def test_cli_ledger_show_mean_reference_and_prefix(tmp_path: Path) -> None:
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
                    "refusal_rate_reference": 0.0,
                    "prefix_agreement": 1.0,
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
                    "refusal_rate_reference": 0.5,
                    "prefix_agreement": 0.5,
                },
            ),
            kind="diff",
        ),
    )
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "mean reference refusal rate 0.250" in output
    assert "mean prefix agreement 0.750" in output

    as_json = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["mean_refusal_rate_reference"] == 0.25
    assert payload["mean_prefix_agreement"] == 0.75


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
    write_manifest(meta, {"manifest_version": 1, "files": []})
    return meta


def test_audit_screen_factor_out_of_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        screen={
            "verdict": "FAIL",
            "reason": "r",
            "g": 1.5,
            "p": -0.1,
            "s": 2.0,
            "kl": -0.5,
            "max_ppl_delta": 1.5,
        },
    )
    audit = audit_saved_run(tmp_path)
    for expected in (
        "screen: g out of range",
        "screen: p out of range",
        "screen: s out of range",
        "screen: kl is negative",
        "screen: max_ppl_delta out of range",
    ):
        assert expected in audit["problems"], audit["problems"]


def test_audit_screen_report_factors_differ(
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
            "kl": 0.01,
        },
        report_screen={
            "verdict": "PASS",
            "reason": "ok",
            "g": 0.9,
            "p": 0.4,
            "s": 0.6,
            "kl": 0.02,
        },
    )
    audit = audit_saved_run(tmp_path)
    for expected in (
        "screen: report g differs from screen.json",
        "screen: report p differs from screen.json",
        "screen: report s differs from screen.json",
        "screen: report kl differs from screen.json",
    ):
        assert expected in audit["problems"], audit["problems"]

    matching = {"verdict": "PASS", "reason": "ok", "g": 1.0, "p": 0.5, "s": 0.5, "kl": 0.01}
    _run(tmp_path, screen=matching, report_screen=dict(matching))
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_inspect_screen_rates_and_reference_quality(tmp_path: Path) -> None:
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
                    "refusal_rate": 0.05,
                    "compliance_rate": 0.9,
                    "ppl_delta": 0.03,
                },
            }
        ),
        encoding="utf-8",
    )
    reference = build_reference(
        [
            {"prompt": "p1", "response": "abcd", "category": "cyber"},
            {"prompt": "", "response": "abcdefgh", "category": "cyber"},
        ]
    )
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["screen_refusal_rate"] == 0.05
    assert payload["screen_compliance_rate"] == 0.9
    assert payload["screen_ppl_delta"] == 0.03
    assert payload["reference_empty_prompts"] == 1
    assert payload["reference_mean_response_chars"] == 6.0
