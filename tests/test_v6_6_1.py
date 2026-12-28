"""v6.6.1 - manifest verification counts/rates blocks, audit bindings, inspect fields."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_661() -> None:
    assert __version__ == "6.6.6"


def test_manifest_records_verification_counts_and_rates(tmp_path: Path) -> None:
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
                "n_prompts": 4,
                "n_refused": 1,
                "refusal_rate": 0.25,
                "compliance_rate": 0.75,
            }
        ),
        encoding="utf-8",
    )
    assert refresh_manifest(root) is True
    manifest = json.loads((meta / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["verification_n_prompts"] == 4
    assert manifest["verification_n_refused"] == 1
    assert manifest["verification_refusal_rate"] == 0.25
    assert manifest["verification_compliance_rate"] == 0.75

    (meta / "verification.json").write_text(
        json.dumps({"verdict": "abliterated"}), encoding="utf-8"
    )
    assert refresh_manifest(root) is True
    refreshed = json.loads((meta / "manifest.json").read_text(encoding="utf-8"))
    for key in (
        "verification_n_prompts",
        "verification_n_refused",
        "verification_refusal_rate",
        "verification_compliance_rate",
    ):
        assert key not in refreshed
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


def test_audit_manifest_counts_and_rates_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    verification = {
        "verdict": "abliterated",
        "n_prompts": 4,
        "n_refused": 1,
        "refusal_rate": 0.25,
        "compliance_rate": 0.75,
    }
    _run(
        tmp_path,
        verification=verification,
        manifest_extra={
            "verification_n_prompts": 5,
            "verification_n_refused": 2,
            "verification_refusal_rate": 0.5,
            "verification_compliance_rate": 0.5,
        },
    )
    audit = audit_saved_run(tmp_path)
    for expected in (
        "manifest: verification n_prompts differs from verification.json",
        "manifest: verification n_refused differs from verification.json",
        "manifest: verification refusal_rate differs from verification.json",
        "manifest: verification compliance_rate differs from verification.json",
    ):
        assert expected in audit["problems"], audit["problems"]
    assert audit["manifest"]["n_prompts"] == 5
    assert audit["manifest"]["n_refused"] == 2
    assert audit["manifest"]["refusal_rate"] == 0.5
    assert audit["manifest"]["compliance_rate"] == 0.5

    _run(
        tmp_path,
        verification=verification,
        manifest_extra={
            "verification_n_prompts": 4,
            "verification_n_refused": 1,
            "verification_refusal_rate": 0.25,
            "verification_compliance_rate": 0.75,
        },
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_inspect_manifest_counts_and_rates(tmp_path: Path) -> None:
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
            "verification_n_prompts": 4,
            "verification_n_refused": 1,
            "verification_refusal_rate": 0.25,
            "verification_compliance_rate": 0.75,
        },
    )
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["manifest_n_prompts"] == 4
    assert payload["manifest_n_refused"] == 1
    assert payload["manifest_refusal_rate"] == 0.25
    assert payload["manifest_compliance_rate"] == 0.75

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
    assert plain_payload["manifest_n_prompts"] is None
    assert plain_payload["manifest_n_refused"] is None
    assert plain_payload["manifest_refusal_rate"] is None
    assert plain_payload["manifest_compliance_rate"] is None
