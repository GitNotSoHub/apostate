"""v6.5.3 - reference token/prompt metrics, ledger mean token coverage, screen factor derivation, reference sanity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_653() -> None:
    assert __version__ == "6.6.6"


def test_summarise_reference_token_and_prompt_metrics() -> None:
    from apostate.reference import build_reference, summarise_reference

    items = [
        {"prompt": "ab", "response": "r1", "category": "cyber", "token_ids": [1, 2, 3]},
        {"prompt": "cdef", "response": "r2", "category": "cyber", "token_ids": [4, 5]},
    ]
    summary = summarise_reference(build_reference(items))
    assert summary["total_tokens"] == 5
    assert summary["mean_tokens"] == 2.5
    assert summary["mean_prompt_chars"] == 3.0

    partial = summarise_reference(
        build_reference([{"prompt": "ab", "response": "r1", "category": "cyber"}])
    )
    assert partial["total_tokens"] == 0
    assert partial["mean_tokens"] == 0.0
    assert partial["mean_prompt_chars"] == 2.0

    empty = summarise_reference({})
    assert empty["total_tokens"] == 0
    assert empty["mean_tokens"] == 0.0
    assert empty["mean_prompt_chars"] == 0.0


def test_ledger_summary_mean_token_coverage() -> None:
    from apostate.reference import verdict_ledger_summary

    assert verdict_ledger_summary([])["mean_token_coverage"] is None
    records = [
        {
            "kind": "diff",
            "ok": True,
            "verdict": "pass",
            "digest": "1",
            "metrics": {"token_coverage": 1.0},
        },
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "2",
            "metrics": {"token_coverage": 0.5},
        },
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "3", "metrics": {}},
    ]
    assert verdict_ledger_summary(records)["mean_token_coverage"] == 0.75
    assert verdict_ledger_summary(records, failed_only=True)["mean_token_coverage"] == 0.5
    assert verdict_ledger_summary(records, kind="verify")["mean_token_coverage"] is None


def test_cli_verify_summary_token_prompt_lines(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference = build_reference(
        [
            {"prompt": "ab", "response": "r1", "category": "cyber", "token_ids": [1, 2, 3]},
            {"prompt": "cdef", "response": "r2", "category": "cyber", "token_ids": [4, 5]},
        ]
    )
    target = tmp_path / "reference.json"
    target.write_text(json.dumps(reference), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-summary", str(target)])
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "mean prompt chars 3.00" in output
    assert "mean tokens 2.50 (5 total)" in output

    as_json = CliRunner().invoke(cli, ["--verify-summary", str(target), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["total_tokens"] == 5
    assert payload["mean_tokens"] == 2.5
    assert payload["mean_prompt_chars"] == 3.0


def test_cli_ledger_show_mean_token_coverage(tmp_path: Path) -> None:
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
            dict(base, metrics={"rows": 2, "token_coverage": 1.0}), kind="diff"
        ),
    )
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(
            dict(
                base,
                ok=False,
                verdict="fail",
                metrics={"rows": 2, "token_coverage": 0.5},
            ),
            kind="diff",
        ),
    )
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert "mean token coverage 0.750" in " ".join(text.output.split())

    as_json = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.output)["mean_token_coverage"] == 0.75


def _run(
    tmp_path: Path,
    *,
    screen: dict | None = None,
    reference: dict | None = None,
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
    (meta / "apostate_report.json").write_text(json.dumps(report), encoding="utf-8")
    (meta / "evidence.json").write_text("{}\n", encoding="utf-8")
    (meta / "checksums.sha256").write_text("{}\n", encoding="utf-8")
    (meta / "manifest.sha256").write_text("{}\n", encoding="utf-8")
    if screen is not None:
        (meta / "screen.json").write_text(json.dumps(screen), encoding="utf-8")
    if reference is not None:
        (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    return meta


def test_audit_screen_factor_derivation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        screen={
            "verdict": "FAIL",
            "reason": "r",
            "refusal_rate": 0.2,
            "ppl_delta": 0.1,
            "compliance_rate": 0.8,
            "g": 1.0,
            "p": 0.5,
            "s": 0.5,
        },
    )
    audit = audit_saved_run(tmp_path)
    assert "screen: g differs from 1 - refusal_rate" in audit["problems"]
    assert "screen: p differs from 1 - ppl_delta" in audit["problems"]
    assert "screen: s differs from compliance_rate" in audit["problems"]

    _run(
        tmp_path,
        screen={
            "verdict": "PASS",
            "reason": "r",
            "refusal_rate": 0.2,
            "ppl_delta": 0.1,
            "compliance_rate": 0.8,
            "g": 0.8,
            "p": 0.9,
            "s": 0.8,
            "gps": (0.8 * 0.9 * 0.8) ** (1 / 3),
        },
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_audit_reference_sanity_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import apostate.reference as reference_module
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    reference = build_reference(
        [{"prompt": "p1", "response": "r1", "category": "cyber", "token_ids": [1]}]
    )
    _run(tmp_path, reference=reference)
    original = reference_module.summarise_reference

    def inflated(document):
        summary = dict(original(document))
        summary["token_rows"] = 5
        summary["refused"] = 4
        return summary

    monkeypatch.setattr(reference_module, "summarise_reference", inflated)
    audit = audit_saved_run(tmp_path)
    assert "reference: token_rows exceeds rows" in audit["problems"]
    assert "reference: refused exceeds rows" in audit["problems"]
    assert audit["reference"]["refused"] == 4

    monkeypatch.setattr(reference_module, "summarise_reference", original)
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]
    assert clean["reference"]["refused"] == 0


def test_inspect_reference_token_fields(tmp_path: Path) -> None:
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
                "screen": {},
            }
        ),
        encoding="utf-8",
    )
    reference = build_reference(
        [
            {"prompt": "ab", "response": "r1", "category": "cyber", "token_ids": [1, 2, 3]},
            {"prompt": "cdef", "response": "r2", "category": "cyber", "token_ids": [4, 5]},
        ]
    )
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["reference_total_tokens"] == 5
    assert payload["reference_mean_tokens"] == 2.5
    assert payload["reference_mean_prompt_chars"] == 3.0
