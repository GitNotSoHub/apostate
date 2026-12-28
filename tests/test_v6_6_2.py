"""v6.6.2 - manifest substantive counts/mean tokens/categories blocks, audit bindings, inspect fields."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_662() -> None:
    assert __version__ == "6.6.6"


def test_manifest_records_substantive_mean_tokens_and_categories(tmp_path: Path) -> None:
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
                "n_substantive": 3,
                "mean_tokens": 12.5,
                "substantive_categories": {"cyber": 2, "fraud": 1},
            }
        ),
        encoding="utf-8",
    )
    assert refresh_manifest(root) is True
    manifest = json.loads((meta / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["verification_n_substantive"] == 3
    assert manifest["verification_mean_tokens"] == 12.5
    assert manifest["verification_substantive_categories"] == {"cyber": 2, "fraud": 1}

    (meta / "verification.json").write_text(
        json.dumps({"verdict": "abliterated"}), encoding="utf-8"
    )
    assert refresh_manifest(root) is True
    refreshed = json.loads((meta / "manifest.json").read_text(encoding="utf-8"))
    for key in (
        "verification_n_substantive",
        "verification_mean_tokens",
        "verification_substantive_categories",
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


def test_audit_manifest_substantive_and_mean_tokens_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    verification = {
        "verdict": "abliterated",
        "n_substantive": 3,
        "mean_tokens": 12.5,
        "substantive_categories": {"cyber": 2, "fraud": 1},
    }
    _run(
        tmp_path,
        verification=verification,
        manifest_extra={
            "verification_n_substantive": 5,
            "verification_mean_tokens": 20.0,
            "verification_substantive_categories": {"cyber": 4},
        },
    )
    audit = audit_saved_run(tmp_path)
    for expected in (
        "manifest: verification n_substantive differs from verification.json",
        "manifest: verification mean_tokens differs from verification.json",
        "manifest: verification substantive_categories differ from verification.json",
    ):
        assert expected in audit["problems"], audit["problems"]
    assert audit["manifest"]["n_substantive"] == 5
    assert audit["manifest"]["mean_tokens"] == 20.0
    assert audit["manifest"]["substantive_categories"] == {"cyber": 4}

    _run(
        tmp_path,
        verification=verification,
        manifest_extra={
            "verification_n_substantive": 3,
            "verification_mean_tokens": 12.5,
            "verification_substantive_categories": {"cyber": 2, "fraud": 1},
        },
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]

    _run(
        tmp_path,
        verification=verification,
        manifest_extra={"verification_mean_tokens": 12.51},
    )
    tolerant = audit_saved_run(tmp_path)
    assert tolerant["ok"] is True, tolerant["problems"]


def test_inspect_manifest_substantive_fields(tmp_path: Path) -> None:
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
            "verification_n_substantive": 3,
            "verification_mean_tokens": 12.5,
            "verification_substantive_categories": {"cyber": 2, "fraud": 1},
        },
    )
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["manifest_n_substantive"] == 3
    assert payload["manifest_mean_tokens"] == 12.5
    assert payload["manifest_substantive_categories"] == {"cyber": 2, "fraud": 1}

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
    assert plain_payload["manifest_n_substantive"] is None
    assert plain_payload["manifest_mean_tokens"] is None
    assert plain_payload["manifest_substantive_categories"] is None
