"""v6.5.6 - first refusal mismatch, ledger refusal_mismatches + mean increase, audit token_ids binding, inspect schema."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_656() -> None:
    assert __version__ == "6.6.6"


def _rows(refused: list[bool], token_ids: list[list[int]] | None = None) -> list[dict]:
    rows: list[dict] = []
    for index, flag in enumerate(refused):
        row: dict = {
            "prompt": f"p{index + 1}",
            "response": f"r{index + 1}",
            "category": "cyber" if index == 0 else "fraud",
            "refused": flag,
        }
        if token_ids is not None:
            row["token_ids"] = list(token_ids[index])
        rows.append(row)
    return rows


def test_compare_reference_first_refusal_mismatch() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_rows([True, False, False]))
    same = compare_reference(reference, _rows([True, False, False]))
    assert same["first_refusal_mismatch"] is None

    verdict = compare_reference(reference, _rows([False, True, False]))
    assert verdict["first_refusal_mismatch"] == {
        "index": 0,
        "prompt": "p1",
        "reference_refused": True,
        "candidate_refused": False,
        "category": "cyber",
    }
    assert compare_reference(None, _rows([False]))["first_refusal_mismatch"] is None


def test_ledger_record_refusal_mismatches(tmp_path: Path) -> None:
    from apostate.reference import (
        append_verdict_ledger,
        read_verdict_ledger,
        verdict_ledger_record,
    )

    base = {
        "ok": False,
        "verdict": "fail",
        "mode": "none",
        "reasons": [],
        "metrics": {"rows": 3, "exact_match_rate": 1.0},
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }
    record = verdict_ledger_record(dict(base, refusal_mismatches=[0, 2]), kind="diff")
    assert record["refusal_mismatches"] == [0, 2]
    assert "refusal_mismatches" not in verdict_ledger_record(
        dict(base, refusal_mismatches=[]), kind="diff"
    )
    assert "refusal_mismatches" not in verdict_ledger_record(base, kind="diff")

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(ledger, record)
    lines = ledger.read_text(encoding="utf-8").splitlines()
    edited = json.loads(lines[0])
    edited["refusal_mismatches"] = [1]
    ledger.write_text(json.dumps(edited) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1: digest mismatch"):
        read_verdict_ledger(ledger)


def test_ledger_summary_refusal_mismatches() -> None:
    from apostate.reference import verdict_ledger_summary

    assert verdict_ledger_summary([])["total_refusal_mismatches"] == 0
    assert verdict_ledger_summary([])["last_refusal_mismatches"] == []
    records = [
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "1", "refusal_mismatches": [0]},
        {
            "kind": "diff",
            "ok": True,
            "verdict": "pass",
            "digest": "2",
            "refusal_mismatches": [1, 2],
        },
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "3"},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["total_refusal_mismatches"] == 3
    assert summary["last_refusal_mismatches"] == []
    assert verdict_ledger_summary(records[:2])["total_refusal_mismatches"] == 3
    assert verdict_ledger_summary(records[:2])["last_refusal_mismatches"] == [1, 2]
    assert verdict_ledger_summary(records, kind="diff")["total_refusal_mismatches"] == 3


def test_ledger_summary_mean_refusal_rate_increase() -> None:
    from apostate.reference import verdict_ledger_summary

    assert verdict_ledger_summary([])["mean_refusal_rate_increase"] is None
    records = [
        {
            "kind": "diff",
            "ok": True,
            "verdict": "pass",
            "digest": "1",
            "metrics": {"refusal_rate_increase": 0.0},
        },
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "2",
            "metrics": {"refusal_rate_increase": 0.5},
        },
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "3", "metrics": {}},
    ]
    assert verdict_ledger_summary(records)["mean_refusal_rate_increase"] == 0.25
    assert verdict_ledger_summary(records, failed_only=True)["mean_refusal_rate_increase"] == 0.5


def test_cli_verify_diff_first_refusal_line(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    left = build_reference(
        [
            {"prompt": "p1", "response": "r1", "category": "cyber", "refused": False},
            {"prompt": "p2", "response": "r2", "category": "fraud", "refused": False},
        ]
    )
    right = build_reference(
        [
            {"prompt": "p1", "response": "r1", "category": "cyber", "refused": True},
            {"prompt": "p2", "response": "r2", "category": "fraud", "refused": False},
        ]
    )
    left_path = tmp_path / "left.json"
    right_path = tmp_path / "right.json"
    left_path.write_text(json.dumps(left), encoding="utf-8")
    right_path.write_text(json.dumps(right), encoding="utf-8")

    text = CliRunner().invoke(cli, ["--verify-diff", str(left_path), str(right_path)])
    assert text.exit_code == 3, text.output
    output = " ".join(text.output.split())
    assert "first refusal mismatch row 0 reference False -> candidate True in cyber" in output

    as_json = CliRunner().invoke(
        cli, ["--verify-diff", str(left_path), str(right_path), "--json"]
    )
    assert as_json.exit_code == 3, as_json.output
    payload = json.loads(as_json.output)
    assert payload["first_refusal_mismatch"] == {
        "index": 0,
        "prompt": "p1",
        "reference_refused": False,
        "candidate_refused": True,
        "category": "cyber",
    }


def test_cli_ledger_show_refusal_mismatches(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    base = {
        "ok": False,
        "verdict": "fail",
        "mode": "none",
        "reasons": [],
        "metrics": {"rows": 3, "refusal_rate_increase": 0.5},
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }
    append_verdict_ledger(
        ledger, verdict_ledger_record(dict(base, refusal_mismatches=[0, 1]), kind="diff")
    )
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "refusal mismatches 2" in output
    assert "last refusal mismatches 0, 1" in output
    assert "mean refusal rate increase 0.500" in output

    as_json = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["total_refusal_mismatches"] == 2
    assert payload["last_refusal_mismatches"] == [0, 1]
    assert payload["mean_refusal_rate_increase"] == 0.5
    assert payload["records"][0]["refusal_mismatches"] == [0, 1]


def _run(
    tmp_path: Path,
    *,
    reference: dict | None = None,
    verification: dict | None = None,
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
    if verification is not None:
        (meta / "verification.json").write_text(json.dumps(verification), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    return meta


def test_audit_reference_token_ids_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    reference = build_reference(_rows([False, False], token_ids=[[1, 2], [3, 4]]))
    _run(
        tmp_path,
        reference=reference,
        verification={
            "verdict": "abliterated",
            "items": _rows([False, False], token_ids=[[1, 9], [3, 4]]),
        },
    )
    audit = audit_saved_run(tmp_path)
    assert "reference: token_ids differ from verification.json" in audit["problems"]

    _run(
        tmp_path,
        reference=reference,
        verification={
            "verdict": "abliterated",
            "items": _rows([False, False], token_ids=[[1, 2], [3, 4]]),
        },
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_inspect_reference_schema(tmp_path: Path) -> None:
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
        [{"prompt": "p1", "response": "r1", "category": "cyber"}]
    )
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["reference_schema"] == 1
