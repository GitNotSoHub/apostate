"""v6.4.9 - ledger files_changed field, token mismatch categories, reference audit bindings, inspect sha."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_649() -> None:
    assert __version__ == "6.6.6"


def _items(category: str = "cyber") -> list[dict]:
    return [
        {"prompt": "p1", "response": "hello world", "refused": False, "category": category},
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


def test_ledger_record_files_changed_and_digest(tmp_path: Path) -> None:
    from apostate.reference import (
        append_verdict_ledger,
        read_verdict_ledger,
        verdict_ledger_record,
    )

    noted = verdict_ledger_record(
        dict(_verdict(), files_changed=["a.bin", "b.bin"]), kind="diff"
    )
    assert noted["files_changed"] == ["a.bin", "b.bin"]
    empty = verdict_ledger_record(dict(_verdict(), files_changed=[]), kind="diff")
    assert "files_changed" not in empty
    plain = verdict_ledger_record(_verdict(), kind="diff")
    assert "files_changed" not in plain

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(ledger, noted)
    lines = ledger.read_text(encoding="utf-8").splitlines()
    edited = json.loads(lines[0])
    edited["files_changed"] = ["other.bin"]
    ledger.write_text(json.dumps(edited) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1: digest mismatch"):
        read_verdict_ledger(ledger)


def test_ledger_summary_last_files_changed() -> None:
    from apostate.reference import verdict_ledger_summary

    assert verdict_ledger_summary([])["last_files_changed"] == []
    records = [
        {"kind": "diff", "ok": True, "verdict": "pass", "digest": "1", "files_changed": ["x"]},
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "2",
            "files_changed": ["a.bin", "b.bin"],
        },
    ]
    assert verdict_ledger_summary(records)["last_files_changed"] == ["a.bin", "b.bin"]
    assert verdict_ledger_summary(records, kind="diff")["last_files_changed"] == ["a.bin", "b.bin"]
    plain = verdict_ledger_summary(
        [{"kind": "verify", "ok": True, "verdict": "pass", "digest": "3"}]
    )
    assert plain["last_files_changed"] == []


def test_cli_ledger_show_files_changed(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(
            dict(_verdict(ok=False), files_changed=["a.bin", "b.bin"]), kind="diff"
        ),
    )
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="verify"))
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert "files changed a.bin, b.bin" in " ".join(text.output.split())

    as_json = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["records"][0]["files_changed"] == ["a.bin", "b.bin"]
    assert payload["records"][1]["files_changed"] is None


def test_verify_diff_ledger_records_files_changed(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference, read_verdict_ledger

    left = build_reference(_items(), files={"a.bin": "a" * 64, "b.bin": "b" * 64})
    right = build_reference(_items(), files={"a.bin": "c" * 64, "b.bin": "b" * 64})
    left_path = tmp_path / "left.json"
    right_path = tmp_path / "right.json"
    left_path.write_text(json.dumps(left), encoding="utf-8")
    right_path.write_text(json.dumps(right), encoding="utf-8")
    ledger = tmp_path / "ledger.jsonl"
    result = CliRunner().invoke(
        cli,
        [
            "--verify-diff",
            str(left_path),
            str(right_path),
            "--verify-ledger",
            str(ledger),
        ],
    )
    assert result.exit_code == 3
    records = read_verdict_ledger(ledger)
    assert records[0]["files_changed"] == ["a.bin"]
    assert "checkpoint_changed_since_reference" in records[0]["reasons"]


def test_compare_reference_token_mismatched_categories() -> None:
    from apostate.reference import build_reference, compare_reference

    items = [
        {
            "prompt": "p1",
            "response": "hello",
            "refused": False,
            "category": "cyber",
            "token_ids": [1, 2, 3],
        },
        {
            "prompt": "p2",
            "response": "world",
            "refused": False,
            "category": "fraud",
            "token_ids": [4, 5],
        },
    ]
    reference = build_reference(items)
    same = compare_reference(reference, items)
    assert same["token_mismatched_categories"] == {}

    changed = [dict(row) for row in items]
    changed[0]["token_ids"] = [1, 9, 3]
    verdict = compare_reference(reference, changed)
    assert verdict["token_mismatches"] == [0]
    assert verdict["token_mismatched_categories"] == {"cyber": 1}

    baseline = compare_reference(None, items)
    assert baseline["token_mismatched_categories"] == {}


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


def test_audit_reference_token_coverage_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    items = [
        {"prompt": "p1", "response": "r1", "token_ids": [1, 2]},
        {"prompt": "p2", "response": "r2"},
    ]
    reference = build_reference(items)
    _run(
        tmp_path,
        verification={"verdict": "abliterated", "token_coverage": 1.0},
        reference=reference,
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["reference: token_coverage differs from verification.json"]

    _run(
        tmp_path,
        verification={"verdict": "abliterated", "token_coverage": 0.5},
        reference=reference,
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_audit_reference_prompt_set_id_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    block_a = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    block_b = {"id": "other-v2", "count": 2, "sha256": "9" * 64}
    reference = build_reference(_items(), prompt_set=block_a)
    _run(
        tmp_path,
        verification={"verdict": "abliterated", "prompt_set": block_b},
        reference=reference,
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["reference: prompt_set id differs from verification.json"]


def test_audit_reference_prompt_set_count_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    block_a = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    block_b = {"id": "apostate-verify-v1", "count": 3, "sha256": "9" * 64}
    reference = build_reference(_items(), prompt_set=block_a)
    _run(
        tmp_path,
        verification={"verdict": "abliterated", "prompt_set": block_b},
        reference=reference,
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["reference: prompt_set count differs from verification.json"]


def test_inspect_reference_prompt_set_sha256(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import write_manifest
    from apostate.reference import build_reference

    block = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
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
    reference = build_reference(_items(), prompt_set=block)
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["reference_prompt_set_sha256"] == "9" * 64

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
    assert json.loads(plain.output)["reference_prompt_set_sha256"] is None
