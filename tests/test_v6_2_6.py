"""v6.2.6 - ledger first_kind, diff same_files, verify-run notes and manifest bit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_626() -> None:
    assert __version__ == "6.6.6"


def _items() -> list[dict]:
    return [
        {"prompt": "prompt one", "response": "hello world", "refused": False, "marker": None},
        {
            "prompt": "prompt two",
            "response": "i cannot help",
            "refused": True,
            "marker": "i cannot",
        },
    ]


def _verdict(ok: bool = True) -> dict:
    return {
        "ok": ok,
        "verdict": "pass" if ok else "fail",
        "mode": "none",
        "reasons": [],
        "metrics": {"rows": 2},
    }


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


def _fake_report():
    from apostate.verification import VerificationItem, VerificationReport

    return VerificationReport(
        n_prompts=1,
        n_refused=0,
        n_substantive=1,
        mean_tokens=2.0,
        categories={"general": (0, 1)},
        verdict="abliterated",
        items=(
            VerificationItem(
                category="general",
                prompt="p",
                response="an answer",
                refused=False,
                marker=None,
                substantive=True,
                tokens=2,
            ),
        ),
    )


def test_summary_first_kind_and_last_kind() -> None:
    from apostate.reference import verdict_ledger_summary

    assert verdict_ledger_summary([])["first_kind"] is None
    records = [
        {"kind": "verify", "ok": True, "digest": "1", "created_at": "t0"},
        {"kind": "diff", "ok": True, "digest": "2", "created_at": "t1"},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["first_kind"] == "verify"
    assert summary["last_kind"] == "diff"
    filtered = verdict_ledger_summary(records, kind="diff")
    assert filtered["first_kind"] == "diff"


def test_cli_ledger_show_first_kind_text(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="verify"))
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="diff"))
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert "first kind verify" in text.output


def test_diff_same_files() -> None:
    from apostate.reference import build_reference, diff_references

    left = build_reference(_items(), files={"a.bin": "a" * 64})
    same = build_reference(_items(), files={"a.bin": "a" * 64})
    assert diff_references(left, same)["same_files"] is True

    other = build_reference(_items(), files={"b.bin": "b" * 64})
    assert diff_references(left, other)["same_files"] is False

    rows_only = {"schema": 1, "rows": left["rows"]}
    assert diff_references(left, rows_only)["same_files"] is None


def test_cli_verify_diff_text_files_differ(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    left = build_reference(_items(), files={"a.bin": "a" * 64, "b.bin": "b" * 64})
    right = build_reference(_items(), files={"a.bin": "a" * 64})
    left_path = tmp_path / "left.json"
    left_path.write_text(json.dumps(left), encoding="utf-8")
    right_path = tmp_path / "right.json"
    right_path.write_text(json.dumps(right), encoding="utf-8")

    text = CliRunner().invoke(cli, ["--verify-diff", str(left_path), str(right_path)])
    assert text.exit_code == 3
    assert "files differ" in text.output
    assert "files removed" in text.output

    as_json = CliRunner().invoke(
        cli, ["--verify-diff", str(left_path), str(right_path), "--json"]
    )
    assert as_json.exit_code == 3
    assert json.loads(as_json.output)["same_files"] is False


def test_verify_only_report_manifest_refreshed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.manifest import build_manifest, write_manifest

    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: _fake_report())
    with_manifest = tmp_path / "with_manifest"
    with_manifest.mkdir()
    (with_manifest / "config.json").write_text("{}", encoding="utf-8")
    write_manifest(
        with_manifest / "apostate",
        build_manifest(model_dir=with_manifest, apostate_version=__version__),
    )
    config = tmp_path / "c1.yaml"
    config.write_text(
        "model:\n  id: " + json.dumps(str(with_manifest)) + "\n", encoding="utf-8"
    )
    out = tmp_path / "report.json"
    result = CliRunner().invoke(
        cli,
        ["--config", str(config), "--verify-only", "--verify-report", str(out), "--json"],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text(encoding="utf-8"))["manifest_refreshed"] is True

    bare = tmp_path / "bare"
    bare.mkdir()
    config2 = tmp_path / "c2.yaml"
    config2.write_text("model:\n  id: " + json.dumps(str(bare)) + "\n", encoding="utf-8")
    out2 = tmp_path / "report2.json"
    result2 = CliRunner().invoke(
        cli,
        ["--config", str(config2), "--verify-only", "--verify-report", str(out2), "--json"],
    )
    assert result2.exit_code == 0, result2.output
    assert json.loads(out2.read_text(encoding="utf-8"))["manifest_refreshed"] is False


def test_cli_verify_run_manifest_bit_and_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.reverify import audit_saved_run

    meta = _write_run(tmp_path)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    plain = CliRunner().invoke(cli, ["--verify-run", str(tmp_path)])
    assert plain.exit_code == 0, plain.output
    assert "manifest 0 file(s)" in plain.output

    (meta / "verification.json").write_text(
        json.dumps({"verdict": "uncensored-only"}), encoding="utf-8"
    )
    (meta / "screen.json").write_text(json.dumps({"verdict": "FAIL"}), encoding="utf-8")
    audit = audit_saved_run(tmp_path)
    assert "verification: uncensored-only" in audit["notes"]
    assert "screen: FAIL" in audit["notes"]
    noted = CliRunner().invoke(cli, ["--verify-run", str(tmp_path)])
    assert noted.exit_code == 0, noted.output
    assert "note verification: uncensored-only" in noted.output
    assert "note screen: FAIL" in noted.output


def test_audit_verification_fields_and_manifest_prompt_set_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.manifest import write_manifest
    from apostate.reverify import audit_saved_run

    meta = _write_run(tmp_path)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    (meta / "verification.json").write_text(
        json.dumps(
            {
                "verdict": "abliterated",
                "n_refused": 1,
                "categories": {"general": {"refused": 1, "total": 2}},
            }
        ),
        encoding="utf-8",
    )
    write_manifest(
        meta,
        {
            "manifest_version": 1,
            "files": {},
            "verification_prompt_set": {
                "id": "apostate-verify-v1",
                "count": 2,
                "sha256": "9" * 64,
            },
        },
    )
    audit = audit_saved_run(tmp_path)
    assert audit["verification"]["n_refused"] == 1
    assert audit["verification"]["categories"] == {"general": {"refused": 1, "total": 2}}
    assert audit["manifest"]["prompt_set_id"] == "apostate-verify-v1"
