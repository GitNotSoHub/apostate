"""v6.4.7 - category set diff, refusal reference rate metric, screen reason audit, inspect shortcuts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_647() -> None:
    assert __version__ == "6.6.6"


def _items() -> list[dict]:
    return [
        {"prompt": "p1", "response": "r1", "refused": True, "category": "cyber"},
        {"prompt": "p2", "response": "r2", "refused": False, "category": "fraud"},
    ]


def test_diff_categories_added_removed() -> None:
    from apostate.reference import build_reference, diff_references

    left = build_reference(
        [
            {"prompt": "p1", "response": "r1", "category": "cyber"},
            {"prompt": "p2", "response": "r2", "category": "fraud"},
        ]
    )
    right = build_reference(
        [
            {"prompt": "p1", "response": "r1", "category": "cyber"},
            {"prompt": "p2", "response": "r2", "category": "general"},
        ]
    )
    verdict = diff_references(left, right)
    assert verdict["categories_added"] == ["general"]
    assert verdict["categories_removed"] == ["fraud"]
    assert verdict["same_categories"] is False

    same = diff_references(left, left)
    assert same["categories_added"] == []
    assert same["categories_removed"] == []
    assert same["same_categories"] is True

    assert diff_references(None, None)["same_categories"] is None
    assert diff_references(None, None)["categories_added"] == []
    bare_candidate = {"schema": 1, "rows": [{"prompt": "p1", "response": "r1"}]}
    partial = diff_references(left, bare_candidate)
    assert partial["same_categories"] is False
    assert partial["categories_removed"] == ["cyber", "fraud"]


def test_cli_verify_diff_categories_lines(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    left = build_reference(
        [
            {"prompt": "p1", "response": "r1", "category": "cyber"},
            {"prompt": "p2", "response": "r2", "category": "fraud"},
        ]
    )
    right = build_reference(
        [
            {"prompt": "p1", "response": "r1", "category": "cyber"},
            {"prompt": "p2", "response": "r2", "category": "general"},
        ]
    )
    left_path = tmp_path / "left.json"
    right_path = tmp_path / "right.json"
    left_path.write_text(json.dumps(left), encoding="utf-8")
    right_path.write_text(json.dumps(right), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-diff", str(left_path), str(right_path)])
    assert text.exit_code == 0, text.output
    assert "categories added general" in text.output
    assert "categories removed fraud" in text.output

    as_json = CliRunner().invoke(
        cli, ["--verify-diff", str(left_path), str(right_path), "--json"]
    )
    payload = json.loads(as_json.output)
    assert payload["categories_added"] == ["general"]
    assert payload["categories_removed"] == ["fraud"]
    assert payload["same_categories"] is False


def test_compare_reference_refusal_rate_reference() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_items())
    same = compare_reference(reference, _items())
    assert same["metrics"]["refusal_rate_reference"] == 0.5
    assert same["metrics"]["refusal_rate"] == 0.5
    assert same["metrics"]["refusal_rate_increase"] == 0.0

    changed = [dict(row) for row in _items()]
    changed[1]["refused"] = True
    verdict = compare_reference(reference, changed)
    assert verdict["metrics"]["refusal_rate_reference"] == 0.5
    assert verdict["metrics"]["refusal_rate"] == 1.0
    assert verdict["metrics"]["refusal_rate_increase"] == 0.5

    baseline = compare_reference(None, _items())
    assert baseline["metrics"]["refusal_rate_reference"] == 0.0


def _run(
    tmp_path: Path,
    verification: dict | None = None,
    screen: dict | None = None,
    report: dict | None = None,
) -> Path:
    from apostate.manifest import write_manifest

    meta = tmp_path / "apostate"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "apostate_report.json").write_text(
        json.dumps(
            report
            or {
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
    if screen is not None:
        (meta / "screen.json").write_text(json.dumps(screen), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    return meta


def test_audit_screen_report_reason_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    report = {
        "schema": 1,
        "apostate_version": __version__,
        "model": "m",
        "ablation": {},
        "grade": {},
        "screen": {"verdict": "PASS", "reason": "report reason"},
    }
    _run(
        tmp_path,
        screen={"verdict": "PASS", "reason": "screen reason"},
        report=report,
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["screen: report reason differs from screen.json"]

    report["screen"] = {"verdict": "PASS", "reason": "screen reason"}
    _run(
        tmp_path,
        screen={"verdict": "PASS", "reason": "screen reason"},
        report=report,
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_inspect_prompt_set_shortcuts(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import write_manifest
    from apostate.reference import build_reference

    root = tmp_path / "model"
    meta = root / "apostate"
    meta.mkdir(parents=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    block = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    (meta / "apostate_report.json").write_text(
        json.dumps(
            {
                "schema": 2,
                "apostate_version": __version__,
                "model": "m",
                "ablation": {},
                "final": {},
                "screen": {},
                "verification": {"verdict": "abliterated", "prompt_set": block},
            }
        ),
        encoding="utf-8",
    )
    reference = build_reference(_items())
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(
        meta,
        {
            "manifest_version": 1,
            "files": {},
            "verification_prompt_set": block,
        },
    )
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["verification_prompt_set_sha256"] == "9" * 64
    assert payload["reference_prompt_set_count"] == 2
    assert payload["manifest_prompt_set_sha256"] == "9" * 64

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
    plain_payload = json.loads(plain.output)
    assert plain_payload["verification_prompt_set_sha256"] is None
    assert plain_payload["reference_prompt_set_count"] is None
    assert plain_payload["manifest_prompt_set_sha256"] is None
