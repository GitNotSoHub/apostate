"""v6.5.9 - max response chars, category token coverage, ledger mean rows, reference category sanity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_659() -> None:
    assert __version__ == "6.6.6"


def test_summarise_reference_max_response_and_category_token_coverage() -> None:
    from apostate.reference import build_reference, summarise_reference

    items = [
        {"prompt": "p1", "response": "abcd", "category": "cyber", "token_ids": [1, 2]},
        {"prompt": "p2", "response": "abcdefgh", "category": "cyber"},
        {"prompt": "p3", "response": "ab", "category": "fraud"},
    ]
    summary = summarise_reference(build_reference(items))
    assert summary["max_response_chars"] == 8
    assert summary["category_token_coverage"] == {"cyber": 0.5, "fraud": 0.0}

    empty = summarise_reference({})
    assert empty["max_response_chars"] == 0
    assert empty["category_token_coverage"] == {}


def test_ledger_summary_mean_rows_and_token_rows() -> None:
    from apostate.reference import verdict_ledger_summary

    assert verdict_ledger_summary([])["mean_rows"] is None
    assert verdict_ledger_summary([])["mean_token_rows"] is None
    records = [
        {
            "kind": "diff",
            "ok": True,
            "verdict": "pass",
            "digest": "1",
            "metrics": {"rows": 4, "token_rows": 2},
        },
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "2",
            "metrics": {"rows": 2, "token_rows": 1},
        },
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "3", "metrics": {}},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["mean_rows"] == 3.0
    assert summary["mean_token_rows"] == 1.5
    assert summary["total_rows"] == 6
    assert summary["total_token_rows"] == 3
    failed = verdict_ledger_summary(records, failed_only=True)
    assert failed["mean_rows"] == 2.0
    assert failed["mean_token_rows"] == 1.0
    assert verdict_ledger_summary(records, kind="verify")["mean_rows"] is None


def test_cli_verify_summary_lines_659(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference = build_reference(
        [
            {"prompt": "p1", "response": "abcd", "category": "cyber", "token_ids": [1, 2]},
            {"prompt": "p2", "response": "abcdefgh", "category": "cyber"},
            {"prompt": "p3", "response": "ab", "category": "fraud"},
        ]
    )
    target = tmp_path / "reference.json"
    target.write_text(json.dumps(reference), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-summary", str(target)])
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "max response chars 8" in output
    assert "category token coverage cyber 0.500, fraud 0.000" in output

    as_json = CliRunner().invoke(cli, ["--verify-summary", str(target), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["max_response_chars"] == 8
    assert payload["category_token_coverage"] == {"cyber": 0.5, "fraud": 0.0}


def test_cli_ledger_show_mean_rows_lines(tmp_path: Path) -> None:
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
            dict(base, metrics={"rows": 4, "token_rows": 2}), kind="diff"
        ),
    )
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(
            dict(base, ok=False, verdict="fail", metrics={"rows": 2, "token_rows": 1}),
            kind="diff",
        ),
    )
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "mean rows 3.00" in output
    assert "mean token rows 1.50" in output

    as_json = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["mean_rows"] == 3.0
    assert payload["mean_token_rows"] == 1.5


def _run(
    tmp_path: Path,
    *,
    reference: dict | None = None,
) -> Path:
    from apostate.manifest import write_manifest

    meta = tmp_path / "apostate"
    meta.mkdir(parents=True, exist_ok=True)
    report = {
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
    if reference is not None:
        (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    return meta


def test_audit_reference_category_sums_exceed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import apostate.reference as reference_module
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    reference = build_reference(
        [
            {"prompt": "p1", "response": "r1", "category": "cyber", "token_ids": [1]},
            {"prompt": "p2", "response": "r2", "category": "fraud", "refused": True},
        ]
    )
    _run(tmp_path, reference=reference)
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]

    original = reference_module.summarise_reference

    def inflated(document):
        summary = dict(original(document))
        summary["token_categories"] = {"cyber": 5}
        summary["refused_categories"] = {"cyber": 4}
        return summary

    monkeypatch.setattr(reference_module, "summarise_reference", inflated)
    audit = audit_saved_run(tmp_path)
    assert "reference: token_categories sum exceeds token_rows" in audit["problems"]
    assert "reference: refused_categories sum exceeds refused" in audit["problems"]


def test_inspect_reference_category_token_coverage_and_max_response(tmp_path: Path) -> None:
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
            {"prompt": "p1", "response": "abcd", "category": "cyber", "token_ids": [1, 2]},
            {"prompt": "p2", "response": "abcdefgh", "category": "cyber"},
        ]
    )
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["reference_category_token_coverage"] == {"cyber": 0.5}
    assert payload["reference_max_response_chars"] == 8
