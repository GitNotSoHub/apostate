"""v6.1.7 - manifest refresh after verification artefacts, audit cross-checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_617() -> None:
    assert __version__ == "6.6.6"


def _report(thresholds: dict | None = None, token_ids=(1, 2)):
    from apostate.verification import VerificationItem, VerificationReport

    return VerificationReport(
        n_prompts=2,
        n_refused=0,
        n_substantive=2,
        mean_tokens=2.0,
        categories={"general": (0, 2)},
        verdict="abliterated",
        items=(
            VerificationItem(
                category="general",
                prompt="p1",
                response="an answer",
                refused=False,
                marker=None,
                substantive=True,
                tokens=2,
                token_ids=tuple(token_ids),
            ),
            VerificationItem(
                category="general",
                prompt="p2",
                response="another answer",
                refused=False,
                marker=None,
                substantive=True,
                tokens=2,
            ),
        ),
        thresholds=thresholds,
    )


# ---------------------------------------------------------------------------
# V617-C1 / C2 - refresh_manifest
# ---------------------------------------------------------------------------


def test_refresh_manifest_rehashes_and_refreshes_blocks(tmp_path: Path) -> None:
    from apostate.manifest import build_manifest, refresh_manifest, verify_manifest, write_manifest
    from apostate.reference import build_reference

    run = tmp_path / "run"
    meta = run / "apostate"
    meta.mkdir(parents=True)
    (run / "config.json").write_text("{}", encoding="utf-8")
    (run / "model.safetensors").write_bytes(b"weights")
    (meta / "apostate_report.json").write_text("{}", encoding="utf-8")
    (meta / "evidence.json").write_text("{}", encoding="utf-8")
    block = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    fingerprint = {"name": "demo/tok", "vocab_size": 3, "sha256": "a" * 64}
    thresholds = {
        "max_refusal_rate": 0.1,
        "min_compliance_rate": 0.6,
        "min_substantive_chars": 40,
        "min_substantive_words": 8,
    }
    (meta / "verification.json").write_text(
        json.dumps(
            {
                "verdict": "abliterated",
                "prompt_set": block,
                "tokenizer": fingerprint,
                "thresholds": thresholds,
            }
        ),
        encoding="utf-8",
    )
    reference = build_reference(
        [{"prompt": "p", "response": "r", "token_ids": [1]}],
        prompt_set=block,
        tokenizer=fingerprint,
    )
    (meta / "verification_reference.json").write_text(
        json.dumps(reference), encoding="utf-8"
    )
    write_manifest(
        meta,
        build_manifest(model_dir=run, apostate_version=__version__),
    )
    assert verify_manifest(run) == []

    # Change the evidence files after the manifest was written.
    (meta / "evidence.json").write_text('{"changed": true}', encoding="utf-8")
    new_block = {"id": "apostate-verify-v1", "count": 1, "sha256": "8" * 64}
    (meta / "verification.json").write_text(
        json.dumps({"verdict": "abliterated", "prompt_set": new_block}), encoding="utf-8"
    )
    assert verify_manifest(run) != []

    assert refresh_manifest(run) is True
    assert verify_manifest(run) == []
    manifest = json.loads((meta / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["verification_prompt_set"] == new_block
    assert "verification_thresholds" not in manifest
    assert manifest["verification_reference"]["digest"] == reference["digest"]
    assert manifest["verification_reference"]["token_rows"] == 1
    assert manifest["files"]["apostate/evidence.json"]

    empty = tmp_path / "empty"
    empty.mkdir()
    assert refresh_manifest(empty) is False


# ---------------------------------------------------------------------------
# V617-C3 / C4 - verify-only and record-reference refresh the manifest
# ---------------------------------------------------------------------------


def _prepared_run(tmp_path: Path) -> Path:
    from apostate.manifest import build_manifest, write_manifest

    run = tmp_path / "run"
    meta = run / "apostate"
    meta.mkdir(parents=True)
    (run / "config.json").write_text("{}", encoding="utf-8")
    (run / "model.safetensors").write_bytes(b"weights")
    (meta / "apostate_report.json").write_text("{}", encoding="utf-8")
    (meta / "evidence.json").write_text("{}", encoding="utf-8")
    (meta / "verification.json").write_text(
        json.dumps({"verdict": "refusal-intact"}), encoding="utf-8"
    )
    (meta / "screen.json").write_text(json.dumps({"verdict": "FAIL"}), encoding="utf-8")
    write_manifest(meta, build_manifest(model_dir=run, apostate_version=__version__))
    return run


def test_verify_only_refreshes_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.manifest import verify_manifest

    run = _prepared_run(tmp_path)
    monkeypatch.setattr(
        "apostate.api.Apostate.verify", lambda self, target, limit=None: _report()
    )
    result = CliRunner().invoke(cli, ["--model", str(run), "--verify-only", "--json"])
    assert result.exit_code == 0, result.output
    assert verify_manifest(run) == []
    manifest = json.loads((run / "apostate" / "manifest.json").read_text(encoding="utf-8"))
    reference = json.loads(
        (run / "apostate" / "verification_reference.json").read_text(encoding="utf-8")
    )
    assert manifest["verification_reference"]["digest"] == reference["digest"]

    text = CliRunner().invoke(cli, ["--model", str(run), "--verify-only"])
    assert text.exit_code == 0, text.output
    assert "manifest refreshed" in text.output
    assert f"reference {reference['digest'][:12]}" in text.output
    assert "token ids 1/2 rows" in text.output


def test_record_reference_refreshes_manifest(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import verify_manifest

    run = _prepared_run(tmp_path)
    (run / "apostate" / "verification.json").write_text(
        json.dumps({"items": [{"prompt": "p1", "response": "an answer"}]}), encoding="utf-8"
    )
    result = CliRunner().invoke(cli, ["--record-reference", str(run)])
    assert result.exit_code == 0, result.output
    assert verify_manifest(run) == []
    manifest = json.loads((run / "apostate" / "manifest.json").read_text(encoding="utf-8"))
    reference = json.loads(
        (run / "apostate" / "verification_reference.json").read_text(encoding="utf-8")
    )
    assert manifest["verification_reference"]["digest"] == reference["digest"]


# ---------------------------------------------------------------------------
# V617-C5 - --refresh-manifest CLI
# ---------------------------------------------------------------------------


def test_cli_refresh_manifest(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import verify_manifest

    run = _prepared_run(tmp_path)
    meta = run / "apostate"
    (meta / "evidence.json").write_text('{"edited": true}', encoding="utf-8")
    assert verify_manifest(run) != []

    as_json = CliRunner().invoke(cli, ["--refresh-manifest", str(run), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["refreshed"] is True
    assert payload["files"] >= 2
    assert verify_manifest(run) == []

    text = CliRunner().invoke(cli, ["--refresh-manifest", str(run)])
    assert text.exit_code == 0, text.output
    assert "manifest refreshed" in text.output

    empty = tmp_path / "empty"
    empty.mkdir()
    missing = CliRunner().invoke(cli, ["--refresh-manifest", str(empty)])
    assert missing.exit_code == 2
    assert "no apostate/manifest.json found" in missing.output


# ---------------------------------------------------------------------------
# V617-C6 / C7 - audit cross-checks for screen and prompt set
# ---------------------------------------------------------------------------


def _write_run(tmp_path: Path, report: dict | None = None) -> Path:
    meta = tmp_path / "apostate"
    meta.mkdir(parents=True, exist_ok=True)
    payload = report or {
        "schema": 1,
        "apostate_version": __version__,
        "model": "demo/model",
        "ablation": {},
        "grade": {},
    }
    (meta / "apostate_report.json").write_text(json.dumps(payload), encoding="utf-8")
    for name in ("evidence.json", "checksums.sha256", "manifest.json", "manifest.sha256"):
        (meta / name).write_text("{}\n", encoding="utf-8")
    return meta


def test_audit_saved_run_flags_screen_verdict_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    report = {
        "schema": 1,
        "apostate_version": __version__,
        "model": "demo/model",
        "ablation": {},
        "grade": {},
        "screen": {"verdict": "PASS"},
    }
    meta = _write_run(tmp_path, report)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    (meta / "screen.json").write_text(json.dumps({"verdict": "FAIL"}), encoding="utf-8")
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is False
    assert any(
        "screen: report verdict 'PASS' differs from screen.json verdict 'FAIL'" in problem
        for problem in audit["problems"]
    )


def test_audit_saved_run_flags_prompt_set_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    block_a = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    block_b = {"id": "apostate-verify-v1", "count": 2, "sha256": "8" * 64}
    report = {
        "schema": 1,
        "apostate_version": __version__,
        "model": "demo/model",
        "ablation": {},
        "grade": {},
        "verification": {"verdict": "abliterated", "prompt_set": block_a},
    }
    meta = _write_run(tmp_path, report)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    (meta / "verification.json").write_text(
        json.dumps({"verdict": "abliterated", "prompt_set": block_b}), encoding="utf-8"
    )
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is False
    assert (
        "verification: prompt set differs between report and verification.json"
        in audit["problems"]
    )


def test_lazy_exports_for_v617_names(tmp_path: Path) -> None:
    from apostate import refresh_manifest

    empty = tmp_path / "empty"
    empty.mkdir()
    assert refresh_manifest(empty) is False
