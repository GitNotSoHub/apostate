"""v6.5.8 - refusal mismatch metric, same_file_names diff, category refusal rates, audit category binding."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_658() -> None:
    assert __version__ == "6.6.6"


def test_compare_reference_refusal_mismatched_rows_metric() -> None:
    from apostate.reference import build_reference, compare_reference, verdict_ledger_record

    reference_rows = [
        {"prompt": "p1", "response": "r1", "category": "cyber", "refused": True},
        {"prompt": "p2", "response": "r2", "category": "fraud", "refused": False},
        {"prompt": "p3", "response": "r3", "category": "cyber", "refused": False},
    ]
    candidate_rows = [
        {"prompt": "p1", "response": "r1", "category": "cyber", "refused": False},
        {"prompt": "p2", "response": "r2", "category": "fraud", "refused": True},
        {"prompt": "p3", "response": "r3", "category": "cyber", "refused": False},
    ]
    reference = build_reference(reference_rows)
    same = compare_reference(reference, reference_rows)
    assert same["metrics"]["refusal_mismatched_rows"] == 0
    verdict = compare_reference(reference, candidate_rows)
    assert verdict["metrics"]["refusal_mismatched_rows"] == 2
    assert verdict["metrics"]["refused_reference"] == 1
    assert verdict["metrics"]["refused_candidate"] == 1
    baseline = compare_reference(None, candidate_rows)
    assert baseline["metrics"]["refusal_mismatched_rows"] == 0

    record = verdict_ledger_record(
        dict(verdict, reference_digest="a" * 64, candidate_digest="b" * 64), kind="diff"
    )
    assert record["metrics"]["refusal_mismatched_rows"] == 2


def test_diff_references_same_file_names(tmp_path: Path) -> None:
    from apostate.reference import build_reference, diff_references

    items = [{"prompt": "p1", "response": "r1", "category": "cyber"}]
    left = build_reference(items, files={"a.bin": "a" * 64, "b.bin": "b" * 64})
    digest_changed = build_reference(items, files={"a.bin": "c" * 64, "b.bin": "b" * 64})
    renamed = build_reference(items, files={"a.bin": "a" * 64, "c.bin": "b" * 64})
    no_files = {"schema": 1, "rows": left["rows"]}

    changed = diff_references(left, digest_changed)
    assert changed["same_file_names"] is True
    assert changed["same_files"] is False
    swapped = diff_references(left, renamed)
    assert swapped["same_file_names"] is False
    assert swapped["same_files"] is False
    assert diff_references(left, no_files)["same_file_names"] is None
    assert diff_references(left, left)["same_file_names"] is True


def test_cli_verify_diff_file_names_differ(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    items = [{"prompt": "p1", "response": "r1", "category": "cyber"}]
    left = build_reference(items, files={"a.bin": "a" * 64, "b.bin": "b" * 64})
    renamed = build_reference(items, files={"a.bin": "a" * 64, "c.bin": "b" * 64})
    changed = build_reference(items, files={"a.bin": "c" * 64, "b.bin": "b" * 64})
    left_path = tmp_path / "left.json"
    right_path = tmp_path / "right.json"
    left_path.write_text(json.dumps(left), encoding="utf-8")

    right_path.write_text(json.dumps(renamed), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-diff", str(left_path), str(right_path)])
    assert text.exit_code == 3, text.output
    output = " ".join(text.output.split())
    assert "file names differ" in output
    assert "files added c.bin" in output
    assert "files removed b.bin" in output

    as_json = CliRunner().invoke(
        cli, ["--verify-diff", str(left_path), str(right_path), "--json"]
    )
    assert as_json.exit_code == 3, as_json.output
    assert json.loads(as_json.output)["same_file_names"] is False

    right_path.write_text(json.dumps(changed), encoding="utf-8")
    digest_text = CliRunner().invoke(cli, ["--verify-diff", str(left_path), str(right_path)])
    assert digest_text.exit_code == 3, digest_text.output
    digest_output = " ".join(digest_text.output.split())
    assert "files changed a.bin" in digest_output
    assert "file names differ" not in digest_output


def test_summarise_reference_category_refusal_rates() -> None:
    from apostate.reference import build_reference, summarise_reference

    summary = summarise_reference(
        build_reference(
            [
                {"prompt": "p1", "response": "r1", "category": "cyber", "refused": True},
                {"prompt": "p2", "response": "r2", "category": "cyber", "refused": False},
                {"prompt": "p3", "response": "r3", "category": "fraud", "refused": False},
            ]
        )
    )
    assert summary["category_refusal_rates"] == {"cyber": 0.5, "fraud": 0.0}
    assert summarise_reference({})["category_refusal_rates"] == {}


def test_cli_verify_summary_category_refusal_rates_line(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference = build_reference(
        [
            {"prompt": "p1", "response": "r1", "category": "cyber", "refused": True},
            {"prompt": "p2", "response": "r2", "category": "cyber", "refused": False},
            {"prompt": "p3", "response": "r3", "category": "fraud", "refused": False},
        ]
    )
    target = tmp_path / "reference.json"
    target.write_text(json.dumps(reference), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-summary", str(target)])
    assert text.exit_code == 0, text.output
    assert "category refusal rates cyber 0.500, fraud 0.000" in " ".join(text.output.split())

    as_json = CliRunner().invoke(cli, ["--verify-summary", str(target), "--json"])
    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.output)["category_refusal_rates"] == {
        "cyber": 0.5,
        "fraud": 0.0,
    }


def test_ledger_summary_refusal_mismatch_records() -> None:
    from apostate.reference import verdict_ledger_summary

    assert verdict_ledger_summary([])["refusal_mismatch_records"] == 0
    records = [
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "1", "refusal_mismatches": [0]},
        {"kind": "diff", "ok": True, "verdict": "pass", "digest": "2", "refusal_mismatches": []},
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "3",
            "refusal_mismatches": [1, 2],
        },
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "4"},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["refusal_mismatch_records"] == 2
    assert summary["total_refusal_mismatches"] == 3
    assert verdict_ledger_summary(records, failed_only=True)["refusal_mismatch_records"] == 2
    assert verdict_ledger_summary(records, kind="verify")["refusal_mismatch_records"] == 0


def test_cli_ledger_show_refusal_mismatch_records_line(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    base = {
        "ok": False,
        "verdict": "fail",
        "mode": "none",
        "reasons": [],
        "metrics": {"rows": 2, "refusal_mismatched_rows": 1},
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }
    append_verdict_ledger(ledger, verdict_ledger_record(dict(base, refusal_mismatches=[0]), kind="diff"))
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "refusal mismatch records 1" in output
    assert "refusal mismatches 1" in output

    as_json = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["refusal_mismatch_records"] == 1
    assert payload["records"][0]["refusal_mismatches"] == [0]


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


def test_audit_reference_categories_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    reference = build_reference(
        [
            {"prompt": "p1", "response": "r1", "category": "cyber", "refused": False},
            {"prompt": "p2", "response": "r2", "category": "fraud", "refused": False},
        ]
    )
    _run(
        tmp_path,
        reference=reference,
        verification={
            "verdict": "abliterated",
            "items": [
                {"prompt": "p1", "response": "r1", "category": "cyber", "refused": False},
                {"prompt": "p2", "response": "r2", "category": "other", "refused": False},
            ],
        },
    )
    audit = audit_saved_run(tmp_path)
    assert "reference: categories differ from verification.json" in audit["problems"]

    _run(
        tmp_path,
        reference=reference,
        verification={
            "verdict": "abliterated",
            "items": [
                {"prompt": "p1", "response": "r1", "category": "cyber", "refused": False},
                {"prompt": "p2", "response": "r2", "category": "fraud", "refused": False},
            ],
        },
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]

    _run(
        tmp_path,
        reference=reference,
        verification={
            "verdict": "abliterated",
            "items": [
                {"prompt": "p1", "response": "r1", "refused": False},
                {"prompt": "p2", "response": "r2", "refused": False},
            ],
        },
    )
    uncategorised = audit_saved_run(tmp_path)
    assert uncategorised["ok"] is True, uncategorised["problems"]


def test_inspect_reference_category_refusal_rates(tmp_path: Path) -> None:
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
            {"prompt": "p1", "response": "r1", "category": "cyber", "refused": True},
            {"prompt": "p2", "response": "r2", "category": "cyber", "refused": False},
        ]
    )
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["reference_category_refusal_rates"] == {"cyber": 0.5}
