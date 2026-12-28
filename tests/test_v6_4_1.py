"""v6.4.1 - verify-only keeps apostate_report.json in sync; audit value-range and shape checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_641() -> None:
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
    for name in ("evidence.json", "checksums.sha256", "manifest.sha256"):
        (meta / name).write_text("{}\n", encoding="utf-8")
    if verification is not None:
        (meta / "verification.json").write_text(json.dumps(verification), encoding="utf-8")
    if screen is not None:
        (meta / "screen.json").write_text(json.dumps(screen), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    return meta


def _fake_report():
    from apostate.verification import VerificationItem, VerificationReport

    return VerificationReport(
        n_prompts=1,
        n_refused=0,
        n_substantive=1,
        mean_tokens=4.0,
        categories={"general": (0, 1)},
        verdict="abliterated",
        items=(
            VerificationItem(
                category="general",
                prompt="p",
                response="a substantive answer",
                refused=False,
                marker=None,
                substantive=True,
                tokens=4,
                token_ids=[1, 2],
            ),
        ),
        substantive_categories={"general": 1},
    )


def test_verify_only_updates_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from apostate.cli import cli
    from apostate.manifest import write_manifest

    meta = tmp_path / "apostate"
    meta.mkdir()
    (meta / "apostate_report.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "apostate_version": __version__,
                "model": "m",
                "ablation": {},
                "grade": {},
                "verification": {"verdict": "refusal-intact"},
                "screen": {"verdict": "FAIL"},
            }
        ),
        encoding="utf-8",
    )
    (meta / "checksums.sha256").write_text("{}\n", encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: _fake_report())
    out = tmp_path / "report.json"
    result = CliRunner().invoke(
        cli,
        ["--model", str(tmp_path), "--verify-only", "--verify-report", str(out), "--json"],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text(encoding="utf-8"))["report_updated"] is True

    report = json.loads((meta / "apostate_report.json").read_text(encoding="utf-8"))
    assert report["verification"]["verdict"] == "abliterated"
    assert report["verification"]["n_prompts"] == 1
    screen = report["screen"]
    assert screen["verdict"] in ("PASS", "FAIL")
    assert "min_compliance" in screen
    assert "grade" in report["grade"]

    audit = CliRunner().invoke(cli, ["--verify-run", str(tmp_path)])
    assert audit.exit_code == 0, audit.output
    assert "run intact" in audit.output


def test_verify_only_text_report_updated_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli

    meta = tmp_path / "apostate"
    meta.mkdir()
    (meta / "apostate_report.json").write_text(
        json.dumps(
            {"schema": 1, "apostate_version": __version__, "model": "m", "ablation": {}, "grade": {}}
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: _fake_report())
    result = CliRunner().invoke(cli, ["--model", str(tmp_path), "--verify-only"])
    assert result.exit_code == 0, result.output
    assert "report updated" in result.output


def test_verify_only_report_updated_false_without_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli

    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: _fake_report())
    out = tmp_path / "report.json"
    result = CliRunner().invoke(
        cli,
        ["--model", str(tmp_path), "--verify-only", "--verify-report", str(out), "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["report_updated"] is False

    text = CliRunner().invoke(cli, ["--model", str(tmp_path), "--verify-only"])
    assert text.exit_code == 0, text.output
    assert "report updated" not in text.output


def test_audit_screen_gps_out_of_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(tmp_path, screen={"verdict": "PASS", "gps": 1.5})
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["screen: gps out of range"]

    _run(tmp_path, screen={"verdict": "PASS", "gps": 0.5})
    assert audit_saved_run(tmp_path)["ok"] is True


def test_audit_refusal_rate_outside_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(tmp_path, verification={"verdict": "abliterated", "refusal_rate": 1.5})
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: refusal_rate outside [0, 1]"]


def test_audit_compliance_rate_outside_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(tmp_path, verification={"verdict": "abliterated", "compliance_rate": -0.2})
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: compliance_rate outside [0, 1]"]


def test_audit_prompt_set_no_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        verification={"verdict": "abliterated", "prompt_set": {"count": 2, "sha256": "9" * 64}},
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: prompt_set has no id"]


def test_audit_items_not_a_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(tmp_path, verification={"verdict": "abliterated", "items": {"prompt": "p"}})
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: items is not a list"]


def test_audit_valid_ranges_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        verification={
            "verdict": "abliterated",
            "n_prompts": 4,
            "n_refused": 1,
            "n_substantive": 3,
            "refusal_rate": 0.25,
            "compliance_rate": 0.75,
            "prompt_set": {"id": "apostate-verify-v1", "count": 4, "sha256": "9" * 64},
        },
        screen={"verdict": "PASS", "gps": 0.5},
    )
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is True, audit["problems"]
