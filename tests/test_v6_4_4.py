"""v6.4.4 - evidence vs verification audit bindings, range checks, inspect manifest fields."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_644() -> None:
    assert __version__ == "6.6.6"


def _run(
    tmp_path: Path,
    verification: dict | None = None,
    screen: dict | None = None,
    evidence: dict | None = None,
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
    if evidence is None:
        (meta / "evidence.json").write_text("{}\n", encoding="utf-8")
    else:
        (meta / "evidence.json").write_text(json.dumps(evidence), encoding="utf-8")
    (meta / "checksums.sha256").write_text("{}\n", encoding="utf-8")
    (meta / "manifest.sha256").write_text("{}\n", encoding="utf-8")
    if verification is not None:
        (meta / "verification.json").write_text(json.dumps(verification), encoding="utf-8")
    if screen is not None:
        (meta / "screen.json").write_text(json.dumps(screen), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    return meta


def test_audit_evidence_prompt_set_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    block = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    other = {"id": "apostate-verify-v1", "count": 2, "sha256": "8" * 64}
    _run(
        tmp_path,
        verification={"verdict": "abliterated", "prompt_set": block},
        evidence={"verification_prompt_set": other},
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["evidence: verification_prompt_set differs from verification.json"]

    _run(
        tmp_path,
        verification={"verdict": "abliterated", "prompt_set": block},
        evidence={"verification_prompt_set": block},
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_audit_evidence_thresholds_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    thresholds = {"max_refusal_rate": 0.1}
    _run(
        tmp_path,
        verification={"verdict": "abliterated", "thresholds": thresholds},
        evidence={"verification_thresholds": {"max_refusal_rate": 0.2}},
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["evidence: verification_thresholds differs from verification.json"]


def test_audit_evidence_tokenizer_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    fingerprint = {"name": "demo/tok", "vocab_size": 3, "sha256": "a" * 64}
    other = {"name": "demo/tok", "vocab_size": 3, "sha256": "b" * 64}
    _run(
        tmp_path,
        verification={"verdict": "abliterated", "tokenizer": fingerprint},
        evidence={"verification_tokenizer": other},
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["evidence: verification_tokenizer differs from verification.json"]


def test_audit_evidence_token_rows_and_coverage_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        verification={"verdict": "abliterated", "token_rows": 1, "token_coverage": 0.5},
        evidence={"verification_token_rows": 2},
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["evidence: verification_token_rows differs from verification.json"]

    _run(
        tmp_path,
        verification={"verdict": "abliterated", "token_rows": 1, "token_coverage": 0.5},
        evidence={"verification_token_rows": 1, "verification_token_coverage": 1.0},
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == [
        "evidence: verification_token_coverage differs from verification.json"
    ]

    _run(
        tmp_path,
        verification={"verdict": "abliterated", "token_rows": 1, "token_coverage": 0.5},
        evidence={"verification_token_rows": 1, "verification_token_coverage": 0.5},
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_audit_token_coverage_outside_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(tmp_path, verification={"verdict": "abliterated", "token_coverage": 1.5})
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: token_coverage outside [0, 1]"]


def test_audit_mean_tokens_negative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(tmp_path, verification={"verdict": "abliterated", "mean_tokens": -1.0})
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: mean_tokens is negative"]


def test_audit_prompt_set_count_negative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        verification={
            "verdict": "abliterated",
            "prompt_set": {"id": "apostate-verify-v1", "count": -1, "sha256": "9" * 64},
        },
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: prompt_set count is negative"]


def test_audit_screen_min_compliance_out_of_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(tmp_path, screen={"verdict": "PASS", "min_compliance": 1.5})
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["screen: min_compliance out of range"]


def test_inspect_manifest_reference_digest_and_prompt_set_id(tmp_path: Path) -> None:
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
    digest = "a" * 64
    write_manifest(
        meta,
        {
            "manifest_version": 1,
            "files": {},
            "verification_reference": {"digest": digest},
            "verification_prompt_set": {
                "id": "apostate-verify-v1",
                "count": 2,
                "sha256": "9" * 64,
            },
        },
    )
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["manifest_reference_digest"] == digest
    assert payload["manifest_prompt_set_id"] == "apostate-verify-v1"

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
    assert plain_payload["manifest_reference_digest"] is None
    assert plain_payload["manifest_prompt_set_id"] is None
