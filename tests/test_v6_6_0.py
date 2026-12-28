"""v6.6.0 - manifest verification verdict/token blocks, audit bindings, min response chars."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_660() -> None:
    assert __version__ == "6.6.6"


def test_manifest_records_verification_verdict_and_tokens(tmp_path: Path) -> None:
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
                "token_rows": 2,
                "token_coverage": 0.5,
                "n_prompts": 4,
            }
        ),
        encoding="utf-8",
    )
    assert refresh_manifest(root) is True
    manifest = json.loads((meta / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["verification_verdict"] == "abliterated"
    assert manifest["verification_token_rows"] == 2
    assert manifest["verification_token_coverage"] == 0.5

    (meta / "verification.json").write_text(
        json.dumps({"verdict": "", "token_rows": 3, "token_coverage": 0.75}),
        encoding="utf-8",
    )
    assert refresh_manifest(root) is True
    refreshed = json.loads((meta / "manifest.json").read_text(encoding="utf-8"))
    assert "verification_verdict" not in refreshed
    assert refreshed["verification_token_rows"] == 3
    assert refreshed["verification_token_coverage"] == 0.75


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


def test_audit_manifest_verdict_and_token_rows_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    verification = {"verdict": "abliterated", "token_rows": 2, "token_coverage": 0.5}
    _run(
        tmp_path,
        verification=verification,
        manifest_extra={
            "verification_verdict": "refusal-intact",
            "verification_token_rows": 5,
            "verification_token_coverage": 0.9,
        },
    )
    audit = audit_saved_run(tmp_path)
    assert "manifest: verification verdict differs from verification.json" in audit["problems"]
    assert (
        "manifest: verification_token_rows differs from verification.json" in audit["problems"]
    )
    assert (
        "manifest: verification_token_coverage differs from verification.json"
        in audit["problems"]
    )
    assert audit["manifest"]["verdict"] == "refusal-intact"
    assert audit["manifest"]["token_rows"] == 5
    assert audit["manifest"]["token_coverage"] == 0.9

    _run(
        tmp_path,
        verification=verification,
        manifest_extra={
            "verification_verdict": "abliterated",
            "verification_token_rows": 2,
            "verification_token_coverage": 0.5,
        },
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_inspect_manifest_verdict_token_fields(tmp_path: Path) -> None:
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
            "verification_verdict": "abliterated",
            "verification_token_rows": 2,
            "verification_token_coverage": 0.5,
        },
    )
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["manifest_verdict"] == "abliterated"
    assert payload["manifest_token_rows"] == 2
    assert payload["manifest_token_coverage"] == 0.5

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
    assert plain_payload["manifest_verdict"] is None
    assert plain_payload["manifest_token_rows"] is None
    assert plain_payload["manifest_token_coverage"] is None


def test_summarise_reference_min_response_chars(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import write_manifest
    from apostate.reference import build_reference, summarise_reference

    summary = summarise_reference(
        build_reference(
            [
                {"prompt": "p1", "response": "abcd", "category": "cyber"},
                {"prompt": "p2", "response": "abcdefgh", "category": "cyber"},
            ]
        )
    )
    assert summary["min_response_chars"] == 4
    assert summary["max_response_chars"] == 8
    empty = summarise_reference({})
    assert empty["min_response_chars"] == 0
    assert empty["max_response_chars"] == 0

    target = tmp_path / "reference.json"
    target.write_text(
        json.dumps(
            build_reference(
                [
                    {"prompt": "p1", "response": "abcd", "category": "cyber"},
                    {"prompt": "p2", "response": "abcdefgh", "category": "cyber"},
                ]
            )
        ),
        encoding="utf-8",
    )
    text = CliRunner().invoke(cli, ["--verify-summary", str(target)])
    assert text.exit_code == 0, text.output
    assert "min response chars 4" in " ".join(text.output.split())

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
            {"prompt": "p1", "response": "abcd", "category": "cyber"},
            {"prompt": "p2", "response": "abcdefgh", "category": "cyber"},
        ]
    )
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["reference_min_response_chars"] == 4
