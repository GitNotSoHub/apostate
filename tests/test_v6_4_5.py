"""v6.4.5 - report screen/verification bindings, manifest version, inspect counts, record text."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_645() -> None:
    assert __version__ == "6.6.6"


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


def _report(screen_block: dict | None = None, verification_block: dict | None = None) -> dict:
    payload: dict = {
        "schema": 1,
        "apostate_version": __version__,
        "model": "m",
        "ablation": {},
        "grade": {},
    }
    if screen_block is not None:
        payload["screen"] = screen_block
    if verification_block is not None:
        payload["verification"] = verification_block
    return payload


def test_audit_report_screen_min_compliance_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        screen={"verdict": "PASS", "min_compliance": 0.5},
        report=_report(screen_block={"verdict": "PASS", "min_compliance": 0.3}),
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["screen: report min_compliance differs from screen.json"]

    _run(
        tmp_path,
        screen={"verdict": "PASS", "min_compliance": 0.5},
        report=_report(screen_block={"verdict": "PASS", "min_compliance": 0.5}),
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_audit_report_screen_max_ppl_delta_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        screen={"verdict": "PASS", "max_ppl_delta": 0.1},
        report=_report(screen_block={"verdict": "PASS", "max_ppl_delta": 0.05}),
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["screen: report max_ppl_delta differs from screen.json"]


def test_audit_report_tokenizer_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    block = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    fingerprint = {"name": "demo/tok", "vocab_size": 3, "sha256": "a" * 64}
    other = {"name": "demo/tok", "vocab_size": 3, "sha256": "b" * 64}
    _run(
        tmp_path,
        verification={"verdict": "abliterated", "prompt_set": block, "tokenizer": other},
        report=_report(
            verification_block={
                "verdict": "abliterated",
                "prompt_set": block,
                "tokenizer": fingerprint,
            }
        ),
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: report tokenizer differs from verification.json"]


def test_audit_report_categories_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    block = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    _run(
        tmp_path,
        verification={
            "verdict": "abliterated",
            "prompt_set": block,
            "categories": {"cyber": {"refused": 1, "total": 2}},
        },
        report=_report(
            verification_block={
                "verdict": "abliterated",
                "prompt_set": block,
                "categories": {"cyber": {"refused": 0, "total": 2}},
            }
        ),
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: report categories differ from verification.json"]


def test_audit_manifest_block_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(tmp_path)
    audit = audit_saved_run(tmp_path)
    assert audit["manifest"]["manifest_version"] == 1


def test_inspect_manifest_files_and_prompt_set_count(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import write_manifest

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
    write_manifest(
        meta,
        {
            "manifest_version": 1,
            "files": {"a.bin": "a" * 64, "b.bin": "b" * 64},
        },
    )
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["manifest_files"] == 2
    assert payload["verification_prompt_set_count"] == 2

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
    assert plain_payload["manifest_files"] == 0
    assert plain_payload["verification_prompt_set_count"] is None


def test_record_reference_text_lines(tmp_path: Path) -> None:
    from apostate.cli import cli

    block = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    verification = tmp_path / "verification.json"
    verification.write_text(
        json.dumps(
            {
                "verdict": "abliterated",
                "prompt_set": block,
                "items": [
                    {"prompt": "p1", "response": "r1", "refused": True, "category": "cyber"},
                    {"prompt": "p2", "response": "r2", "refused": False},
                ],
            }
        ),
        encoding="utf-8",
    )
    result = CliRunner().invoke(cli, ["--record-reference", str(verification)])
    assert result.exit_code == 0, result.output
    assert "reference recorded" in result.output
    assert "prompt set apostate-verify-v1 | 2 prompts" in result.output
    assert "verdict abliterated" in result.output
    assert "refused 1" in result.output


def test_record_reference_text_without_verdict(tmp_path: Path) -> None:
    from apostate.cli import cli

    verification = tmp_path / "verification.json"
    verification.write_text(
        json.dumps({"items": [{"prompt": "p1", "response": "r1", "refused": False}]}),
        encoding="utf-8",
    )
    result = CliRunner().invoke(cli, ["--record-reference", str(verification)])
    assert result.exit_code == 0, result.output
    assert "reference recorded" in result.output
    assert "verdict " not in result.output
    assert "refused " not in result.output
