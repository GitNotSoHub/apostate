"""v6.5.0 - ledger file_changed filter + changed_files aggregate, refusal_rate binding, inspect rows."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_650() -> None:
    assert __version__ == "6.6.6"


def _items(refused_first: bool = False) -> list[dict]:
    return [
        {"prompt": "p1", "response": "hello world", "refused": refused_first, "category": "cyber"},
        {"prompt": "p2", "response": "an answer", "refused": False, "category": "fraud"},
    ]


def _verdict(ok: bool = True) -> dict:
    return {
        "ok": ok,
        "verdict": "pass" if ok else "fail",
        "mode": "none",
        "reasons": [],
        "metrics": {"rows": 2, "exact_match_rate": 1.0},
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }


def test_ledger_summary_file_changed_filter() -> None:
    from apostate.reference import verdict_ledger_summary

    records = [
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "1", "files_changed": ["a.bin"]},
        {
            "kind": "diff",
            "ok": True,
            "verdict": "pass",
            "digest": "2",
            "files_changed": ["a.bin", "b.bin"],
        },
        {"kind": "diff", "ok": True, "verdict": "pass", "digest": "3", "files_changed": ["c.bin"]},
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "4"},
    ]
    assert verdict_ledger_summary(records, file_changed="a.bin")["entries"] == 2
    assert verdict_ledger_summary(records, file_changed="a.bin")["failed"] == 1
    assert verdict_ledger_summary(records, file_changed="b.bin")["entries"] == 1
    assert verdict_ledger_summary(records, file_changed="z.bin")["entries"] == 0
    assert verdict_ledger_summary(records, file_changed="a.bin", passed_only=True)["entries"] == 1


def test_ledger_summary_changed_files_aggregate() -> None:
    from apostate.reference import verdict_ledger_summary

    assert verdict_ledger_summary([])["changed_files"] == {}
    records = [
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "1", "files_changed": ["a.bin"]},
        {
            "kind": "diff",
            "ok": True,
            "verdict": "pass",
            "digest": "2",
            "files_changed": ["b.bin", "a.bin"],
        },
    ]
    assert verdict_ledger_summary(records)["changed_files"] == {"a.bin": 2, "b.bin": 1}
    assert verdict_ledger_summary(records, kind="diff")["changed_files"] == {"a.bin": 2, "b.bin": 1}
    assert verdict_ledger_summary(records, kind="verify")["changed_files"] == {}


def test_ledger_summary_first_files_changed() -> None:
    from apostate.reference import verdict_ledger_summary

    assert verdict_ledger_summary([])["first_files_changed"] == []
    records = [
        {"kind": "diff", "ok": True, "verdict": "pass", "digest": "1", "files_changed": ["x.bin"]},
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "2",
            "files_changed": ["a.bin", "b.bin"],
        },
    ]
    assert verdict_ledger_summary(records)["first_files_changed"] == ["x.bin"]
    assert verdict_ledger_summary(records, kind="diff")["first_files_changed"] == ["x.bin"]
    plain = verdict_ledger_summary(
        [{"kind": "verify", "ok": True, "verdict": "pass", "digest": "3"}]
    )
    assert plain["first_files_changed"] == []


def test_ledger_record_keeps_refusal_rate_reference(tmp_path: Path) -> None:
    from apostate.reference import (
        append_verdict_ledger,
        read_verdict_ledger,
        verdict_ledger_record,
    )

    verdict = dict(
        _verdict(),
        metrics={
            "rows": 2,
            "exact_match_rate": 1.0,
            "refusal_rate_reference": 0.5,
            "refusal_rate": 0.25,
            "refusal_rate_increase": -0.25,
        },
    )
    record = verdict_ledger_record(verdict, kind="diff")
    assert record["metrics"]["refusal_rate_reference"] == 0.5
    assert record["metrics"]["refusal_rate_increase"] == -0.25
    assert "refusal_rate_reference" not in verdict_ledger_record(_verdict(), kind="diff")["metrics"]

    ledger = tmp_path / "ledger.jsonl"
    appended = append_verdict_ledger(ledger, record)
    lines = ledger.read_text(encoding="utf-8").splitlines()
    edited = json.loads(lines[0])
    edited["metrics"]["refusal_rate_reference"] = 0.9
    ledger.write_text(json.dumps(edited) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1: digest mismatch"):
        read_verdict_ledger(ledger)
    assert appended["metrics"]["refusal_rate_reference"] == 0.5


def test_cli_ledger_show_file_changed_filter(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(
            dict(_verdict(ok=False), files_changed=["a.bin", "b.bin"]), kind="diff"
        ),
    )
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(dict(_verdict(), files_changed=["c.bin"]), kind="diff"),
    )
    text = CliRunner().invoke(
        cli,
        ["--verify-ledger-show", str(ledger), "--verify-ledger-file-changed", "a.bin"],
    )
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "filter file a.bin" in output
    assert "changed files a.bin 1, b.bin 1" in output
    assert "first files changed a.bin, b.bin" in output
    assert "verdict ledger 1 entries" in output

    as_json = CliRunner().invoke(
        cli,
        [
            "--verify-ledger-show",
            str(ledger),
            "--verify-ledger-file-changed",
            "a.bin",
            "--json",
        ],
    )
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["file_changed"] == "a.bin"
    assert payload["entries"] == 1
    assert payload["changed_files"] == {"a.bin": 1, "b.bin": 1}
    assert payload["records"][0]["files_changed"] == ["a.bin", "b.bin"]


def _run(
    tmp_path: Path,
    verification: dict | None = None,
    reference: dict | None = None,
) -> Path:
    from apostate.manifest import write_manifest

    meta = tmp_path / "apostate"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "apostate_report.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "apostate_version": __version__,
                "model": "m",
                "ablation": {},
                "grade": {},
            }
        ),
        encoding="utf-8",
    )
    (meta / "evidence.json").write_text("{}\n", encoding="utf-8")
    (meta / "checksums.sha256").write_text("{}\n", encoding="utf-8")
    (meta / "manifest.sha256").write_text("{}\n", encoding="utf-8")
    if verification is not None:
        (meta / "verification.json").write_text(json.dumps(verification), encoding="utf-8")
    if reference is not None:
        (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    return meta


def test_audit_reference_refusal_rate_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    reference = build_reference(_items(refused_first=True))
    _run(
        tmp_path,
        verification={"verdict": "abliterated", "refusal_rate": 0.25},
        reference=reference,
    )
    audit = audit_saved_run(tmp_path)
    assert "reference: refusal_rate differs from verification.json" in audit["problems"]
    assert audit["reference"]["refusal_rate"] == 0.5

    _run(
        tmp_path,
        verification={"verdict": "abliterated", "refusal_rate": 0.5},
        reference=reference,
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_audit_reference_rows_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    reference = build_reference(_items())
    _run(
        tmp_path,
        verification={"verdict": "abliterated", "n_prompts": 3},
        reference=reference,
    )
    audit = audit_saved_run(tmp_path)
    assert "reference: rows differs from verification.json" in audit["problems"]

    _run(
        tmp_path,
        verification={"verdict": "abliterated", "n_prompts": 2},
        reference=reference,
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_inspect_reference_rows(tmp_path: Path) -> None:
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
    reference = build_reference(_items())
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["reference_rows"] == 2
    assert payload["reference_refusal_rate"] == 0.0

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
    assert json.loads(plain.output)["reference_rows"] is None
