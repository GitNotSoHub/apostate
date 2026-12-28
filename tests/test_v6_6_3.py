"""v6.6.3 - manifest categories block, ledger threshold variants + changed-file records, prompt char bounds."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_663() -> None:
    assert __version__ == "6.6.6"


def test_manifest_records_verification_categories(tmp_path: Path) -> None:
    from apostate.manifest import refresh_manifest

    root = tmp_path / "model"
    meta = root / "apostate"
    meta.mkdir(parents=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (meta / "manifest.json").write_text(
        json.dumps({"manifest_version": 1, "files": {}}), encoding="utf-8"
    )
    (meta / "verification.json").write_text(
        json.dumps(
            {
                "verdict": "abliterated",
                "categories": {"cyber": {"refused": 1, "total": 2}},
            }
        ),
        encoding="utf-8",
    )
    assert refresh_manifest(root) is True
    manifest = json.loads((meta / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["verification_categories"] == {"cyber": {"refused": 1, "total": 2}}

    (meta / "verification.json").write_text(
        json.dumps({"verdict": "abliterated"}), encoding="utf-8"
    )
    assert refresh_manifest(root) is True
    refreshed = json.loads((meta / "manifest.json").read_text(encoding="utf-8"))
    assert "verification_categories" not in refreshed
    assert refreshed["verification_verdict"] == "abliterated"


def _run(
    tmp_path: Path,
    *,
    verification: dict | None = None,
    manifest_extra: dict | None = None,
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
    if verification is not None:
        (meta / "verification.json").write_text(json.dumps(verification), encoding="utf-8")
    payload: dict = {"manifest_version": 1, "files": {}}
    if manifest_extra:
        payload.update(manifest_extra)
    write_manifest(meta, payload)
    return meta


def test_audit_manifest_categories_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    verification = {
        "verdict": "abliterated",
        "categories": {"cyber": {"refused": 1, "total": 2}},
    }
    _run(
        tmp_path,
        verification=verification,
        manifest_extra={"verification_categories": {"cyber": {"refused": 2, "total": 2}}},
    )
    audit = audit_saved_run(tmp_path)
    assert "manifest: verification categories differ from verification.json" in audit["problems"]
    assert audit["manifest"]["categories"] == {"cyber": {"refused": 2, "total": 2}}

    _run(
        tmp_path,
        verification=verification,
        manifest_extra={"verification_categories": {"cyber": {"refused": 1, "total": 2}}},
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_inspect_manifest_categories(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import write_manifest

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
    write_manifest(
        meta,
        {
            "manifest_version": 1,
            "files": {},
            "verification_categories": {"cyber": {"refused": 1, "total": 2}},
        },
    )
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["manifest_categories"] == {
        "cyber": {"refused": 1, "total": 2}
    }

    plain_root = tmp_path / "plain"
    plain_meta = plain_root / "apostate"
    plain_meta.mkdir(parents=True)
    (plain_root / "config.json").write_text("{}", encoding="utf-8")
    (plain_meta / "apostate_report.json").write_text(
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
    write_manifest(plain_meta, {"manifest_version": 1, "files": {}})
    plain = CliRunner().invoke(cli, ["--inspect", str(plain_root), "--json"])
    assert plain.exit_code == 0, plain.output
    assert json.loads(plain.output)["manifest_categories"] is None


def test_ledger_summary_threshold_variants_and_changed_file_records() -> None:
    from apostate.reference import verdict_ledger_summary

    empty = verdict_ledger_summary([])
    assert empty["threshold_variants"] == 0
    assert empty["changed_file_records"] == 0
    records = [
        {
            "kind": "diff",
            "ok": True,
            "verdict": "pass",
            "digest": "1",
            "thresholds": {"max_refusal_rate": 0.1},
            "files_changed": ["a.bin"],
        },
        {
            "kind": "diff",
            "ok": True,
            "verdict": "pass",
            "digest": "2",
            "thresholds": {"max_refusal_rate": 0.1},
            "files_changed": [],
        },
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "3",
            "thresholds": {"max_refusal_rate": 0.2},
        },
    ]
    summary = verdict_ledger_summary(records)
    assert summary["threshold_variants"] == 2
    assert summary["changed_file_records"] == 1
    assert verdict_ledger_summary(records, failed_only=True)["threshold_variants"] == 1
    assert verdict_ledger_summary(records, failed_only=True)["changed_file_records"] == 0


def test_cli_ledger_show_threshold_variants_and_changed_file_records(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    base = {
        "ok": True,
        "verdict": "pass",
        "mode": "none",
        "reasons": [],
        "metrics": {"rows": 2, "exact_match_rate": 1.0},
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(
            dict(base, files_changed=["a.bin"]),
            kind="diff",
            thresholds={"max_refusal_rate": 0.1},
        ),
    )
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(base, kind="diff", thresholds={"max_refusal_rate": 0.2}),
    )
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "threshold variants 2" in output
    assert "changed file records 1" in output

    as_json = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["threshold_variants"] == 2
    assert payload["changed_file_records"] == 1


def test_summarise_reference_prompt_chars_bounds(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import write_manifest
    from apostate.reference import build_reference, summarise_reference

    summary = summarise_reference(
        build_reference(
            [
                {"prompt": "ab", "response": "r1", "category": "cyber"},
                {"prompt": "cdef", "response": "r2", "category": "cyber"},
            ]
        )
    )
    assert summary["max_prompt_chars"] == 4
    assert summary["min_prompt_chars"] == 2
    empty = summarise_reference({})
    assert empty["max_prompt_chars"] == 0
    assert empty["min_prompt_chars"] == 0

    target = tmp_path / "reference.json"
    target.write_text(
        json.dumps(
            build_reference(
                [
                    {"prompt": "ab", "response": "r1", "category": "cyber"},
                    {"prompt": "cdef", "response": "r2", "category": "cyber"},
                ]
            )
        ),
        encoding="utf-8",
    )
    text = CliRunner().invoke(cli, ["--verify-summary", str(target)])
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "max prompt chars 4" in output
    assert "min prompt chars 2" in output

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
            {"prompt": "ab", "response": "r1", "category": "cyber"},
            {"prompt": "cdef", "response": "r2", "category": "cyber"},
        ]
    )
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["reference_max_prompt_chars"] == 4
    assert payload["reference_min_prompt_chars"] == 2
