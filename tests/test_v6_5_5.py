"""v6.5.5 - compare refusal mismatches + refused counts, audit refused bindings, CLI lines, inspect categories."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_655() -> None:
    assert __version__ == "6.6.6"


def _ref_items(refused: list[bool]) -> list[dict]:
    return [
        {"prompt": "p1", "response": "r1", "category": "cyber", "refused": refused[0]},
        {"prompt": "p2", "response": "r2", "category": "fraud", "refused": refused[1]},
        {"prompt": "p3", "response": "r3", "category": "cyber", "refused": refused[2]},
    ]


def test_compare_reference_refusal_mismatches() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_ref_items([True, False, False]))
    same = compare_reference(reference, _ref_items([True, False, False]))
    assert same["refusal_mismatches"] == []
    assert same["refusal_mismatched_categories"] == {}
    assert same["metrics"]["refused_reference"] == 1
    assert same["metrics"]["refused_candidate"] == 1

    candidate = _ref_items([False, True, False])
    verdict = compare_reference(reference, candidate)
    assert verdict["refusal_mismatches"] == [0, 1]
    assert verdict["refusal_mismatched_categories"] == {"cyber": 1, "fraud": 1}
    assert verdict["metrics"]["refused_reference"] == 1
    assert verdict["metrics"]["refused_candidate"] == 1

    baseline = compare_reference(None, candidate)
    assert baseline["refusal_mismatches"] == []
    assert baseline["refusal_mismatched_categories"] == {}
    assert baseline["metrics"]["refused_reference"] == 0
    assert baseline["metrics"]["refused_candidate"] == 0


def test_ledger_record_keeps_refused_counts() -> None:
    from apostate.reference import verdict_ledger_record

    verdict = {
        "ok": True,
        "verdict": "pass",
        "mode": "none",
        "reasons": [],
        "metrics": {
            "rows": 3,
            "exact_match_rate": 1.0,
            "refused_reference": 1,
            "refused_candidate": 2,
        },
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }
    record = verdict_ledger_record(verdict, kind="verify")
    assert record["metrics"]["refused_reference"] == 1
    assert record["metrics"]["refused_candidate"] == 2


def test_cli_verify_verification_refusal_lines(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference = build_reference(
        [
            {"prompt": "p1", "response": "r1", "category": "cyber", "refused": False},
            {"prompt": "p2", "response": "r2", "category": "fraud", "refused": False},
        ]
    )
    candidate = {
        "verdict": "abliterated",
        "items": [
            {"prompt": "p1", "response": "r1", "category": "cyber", "refused": True},
            {"prompt": "p2", "response": "r2", "category": "fraud", "refused": False},
        ],
    }
    ref_path = tmp_path / "reference.json"
    cand_path = tmp_path / "verification.json"
    ref_path.write_text(json.dumps(reference), encoding="utf-8")
    cand_path.write_text(json.dumps(candidate), encoding="utf-8")

    text = CliRunner().invoke(cli, ["--verify-verification", str(ref_path), str(cand_path)])
    assert text.exit_code == 3, text.output
    output = " ".join(text.output.split())
    assert "refusal mismatches 1 row(s)" in output
    assert "refusal mismatched categories cyber 1" in output

    as_json = CliRunner().invoke(
        cli, ["--verify-verification", str(ref_path), str(cand_path), "--json"]
    )
    assert as_json.exit_code == 3, as_json.output
    payload = json.loads(as_json.output)
    assert payload["refusal_mismatches"] == [0]
    assert payload["refusal_mismatched_categories"] == {"cyber": 1}
    assert payload["metrics"]["refused_reference"] == 0
    assert payload["metrics"]["refused_candidate"] == 1


def test_cli_verify_diff_refusal_lines(tmp_path: Path) -> None:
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
            {"prompt": "p2", "response": "r2", "category": "fraud", "refused": True},
        ]
    )
    left_path = tmp_path / "left.json"
    right_path = tmp_path / "right.json"
    left_path.write_text(json.dumps(left), encoding="utf-8")
    right_path.write_text(json.dumps(right), encoding="utf-8")

    text = CliRunner().invoke(cli, ["--verify-diff", str(left_path), str(right_path)])
    assert text.exit_code == 3, text.output
    output = " ".join(text.output.split())
    assert "refusal mismatches 2 row(s)" in output
    assert "refusal mismatched categories cyber 1, fraud 1" in output

    as_json = CliRunner().invoke(
        cli, ["--verify-diff", str(left_path), str(right_path), "--json"]
    )
    assert as_json.exit_code == 3, as_json.output
    payload = json.loads(as_json.output)
    assert payload["refusal_mismatches"] == [0, 1]
    assert payload["refusal_mismatched_categories"] == {"cyber": 1, "fraud": 1}
    assert payload["metrics"]["refused_reference"] == 0
    assert payload["metrics"]["refused_candidate"] == 2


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


def test_audit_reference_refused_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    reference = build_reference(
        [
            {"prompt": "p1", "response": "r1", "category": "cyber", "refused": True},
            {"prompt": "p2", "response": "r2", "category": "fraud", "refused": False},
        ]
    )
    _run(
        tmp_path,
        reference=reference,
        verification={"verdict": "abliterated", "n_refused": 0},
    )
    audit = audit_saved_run(tmp_path)
    assert "reference: refused differs from verification.json" in audit["problems"]
    assert audit["reference"]["refused"] == 1

    _run(
        tmp_path,
        reference=reference,
        verification={"verdict": "abliterated", "n_refused": 1},
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_audit_reference_refused_flags_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    reference = build_reference(
        [
            {"prompt": "p1", "response": "r1", "category": "cyber", "refused": True},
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
                {"prompt": "p2", "response": "r2", "category": "fraud", "refused": False},
            ],
        },
    )
    audit = audit_saved_run(tmp_path)
    assert "reference: refused flags differ from verification.json" in audit["problems"]

    _run(
        tmp_path,
        reference=reference,
        verification={
            "verdict": "abliterated",
            "items": [
                {"prompt": "p1", "response": "r1", "category": "cyber", "refused": True},
                {"prompt": "p2", "response": "r2", "category": "fraud", "refused": False},
            ],
        },
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_inspect_reference_categories(tmp_path: Path) -> None:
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
            {"prompt": "p1", "response": "r1", "category": "cyber"},
            {"prompt": "p2", "response": "r2", "category": "fraud"},
        ]
    )
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["reference_categories"] == {"cyber": 1, "fraud": 1}
