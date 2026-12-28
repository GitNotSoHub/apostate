"""v6.5.4 - manifest reference row bindings, reference token categories, ledger token match means, inspect fields."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_654() -> None:
    assert __version__ == "6.6.6"


def _token_items() -> list[dict]:
    return [
        {
            "prompt": "p1",
            "response": "r1",
            "category": "cyber",
            "token_ids": [1, 2],
        },
        {"prompt": "p2", "response": "r2", "category": "fraud"},
    ]


def test_summarise_reference_token_categories() -> None:
    from apostate.reference import build_reference, summarise_reference

    summary = summarise_reference(build_reference(_token_items()))
    assert summary["token_categories"] == {"cyber": 1}
    assert summarise_reference({})["token_categories"] == {}


def test_ledger_summary_mean_token_match_rates() -> None:
    from apostate.reference import verdict_ledger_summary

    assert verdict_ledger_summary([])["mean_token_exact_match_rate"] is None
    assert verdict_ledger_summary([])["mean_token_prefix_agreement"] is None
    records = [
        {
            "kind": "diff",
            "ok": True,
            "verdict": "pass",
            "digest": "1",
            "metrics": {"token_exact_match_rate": 1.0, "token_prefix_agreement": 1.0},
        },
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "2",
            "metrics": {"token_exact_match_rate": 0.5, "token_prefix_agreement": 0.5},
        },
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "3", "metrics": {}},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["mean_token_exact_match_rate"] == 0.75
    assert summary["mean_token_prefix_agreement"] == 0.75
    failed = verdict_ledger_summary(records, failed_only=True)
    assert failed["mean_token_exact_match_rate"] == 0.5
    assert failed["mean_token_prefix_agreement"] == 0.5


def test_cli_verify_summary_token_categories_line(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    target = tmp_path / "reference.json"
    target.write_text(json.dumps(build_reference(_token_items())), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-summary", str(target)])
    assert text.exit_code == 0, text.output
    assert "token categories cyber 1" in " ".join(text.output.split())

    as_json = CliRunner().invoke(cli, ["--verify-summary", str(target), "--json"])
    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.output)["token_categories"] == {"cyber": 1}


def test_cli_ledger_show_mean_token_match_lines(tmp_path: Path) -> None:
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
                    "token_exact_match_rate": 1.0,
                    "token_prefix_agreement": 1.0,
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
                    "token_exact_match_rate": 0.5,
                    "token_prefix_agreement": 0.5,
                },
            ),
            kind="diff",
        ),
    )
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "mean token exact match rate 0.750" in output
    assert "mean token prefix agreement 0.750" in output

    as_json = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["mean_token_exact_match_rate"] == 0.75
    assert payload["mean_token_prefix_agreement"] == 0.75


def _run(
    tmp_path: Path,
    *,
    reference: dict | None = None,
    manifest_reference: dict | None = None,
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
    payload: dict = {"manifest_version": 1, "files": {}}
    if manifest_reference is not None:
        payload["verification_reference"] = manifest_reference
    write_manifest(meta, payload)
    return meta


def test_audit_manifest_reference_rows_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    reference = build_reference(_token_items())
    _run(
        tmp_path,
        reference=reference,
        manifest_reference={
            "digest": reference["digest"],
            "rows": 5,
            "token_rows": 4,
        },
    )
    audit = audit_saved_run(tmp_path)
    assert "manifest: verification_reference rows differs from the reference" in audit["problems"]
    assert (
        "manifest: verification_reference token_rows differs from the reference"
        in audit["problems"]
    )
    assert audit["manifest"]["reference_rows"] == 5
    assert audit["manifest"]["reference_token_rows"] == 4

    _run(
        tmp_path,
        reference=reference,
        manifest_reference={"digest": reference["digest"], "rows": 2, "token_rows": 1},
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_inspect_manifest_reference_and_token_categories(tmp_path: Path) -> None:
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
    reference = build_reference(_token_items())
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(
        meta,
        {
            "manifest_version": 1,
            "files": {},
            "verification_reference": {
                "digest": reference["digest"],
                "rows": 2,
                "token_rows": 1,
            },
        },
    )
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["reference_token_categories"] == {"cyber": 1}
    assert payload["manifest_reference_rows"] == 2
    assert payload["manifest_reference_token_rows"] == 1
