"""v6.2.5 - summary file names, audit fields/verdict checks, ledger thresholds."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_625() -> None:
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


def test_summarise_reference_file_names(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference, summarise_reference

    reference = build_reference(
        _items(), files={"tokenizer.json": "a" * 64, "config.json": "b" * 64}
    )
    summary = summarise_reference(reference)
    assert summary["file_names"] == ["config.json", "tokenizer.json"]
    assert summarise_reference(build_reference(_items()))["file_names"] == []

    path = tmp_path / "verification_reference.json"
    path.write_text(json.dumps(reference), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-summary", str(path)])
    assert text.exit_code == 0, text.output
    assert "config.json, tokenizer.json" in text.output


def test_audit_verification_fields_and_missing_verdicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    meta = _write_run(tmp_path)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    (meta / "verification.json").write_text(
        json.dumps(
            {
                "verdict": "abliterated",
                "n_prompts": 2,
                "n_refused": 1,
                "n_substantive": 1,
                "mean_tokens": 3.0,
            }
        ),
        encoding="utf-8",
    )
    (meta / "screen.json").write_text(json.dumps({"verdict": "PASS"}), encoding="utf-8")
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True
    assert clean["verification"]["n_substantive"] == 1
    assert clean["verification"]["mean_tokens"] == 3.0

    (meta / "verification.json").write_text(json.dumps({"n_prompts": 2}), encoding="utf-8")
    (meta / "screen.json").write_text(json.dumps({"gps": 0.9}), encoding="utf-8")
    broken = audit_saved_run(tmp_path)
    assert broken["ok"] is False
    assert "verification: verdict missing" in broken["problems"]
    assert "screen: verdict missing" in broken["problems"]


def test_cli_verify_run_verify_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli

    _write_run(tmp_path)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    out = tmp_path / "audit.json"
    result = CliRunner().invoke(
        cli, ["--verify-run", str(tmp_path), "--verify-report", str(out), "--json"]
    )
    assert result.exit_code == 0, result.output
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["ok"] is True
    assert written["model_dir"] == str(tmp_path)
    assert json.loads(result.output)["ok"] is True


def test_ledger_thresholds_record(tmp_path: Path) -> None:
    from apostate.reference import (
        append_verdict_ledger,
        read_verdict_ledger,
        verdict_ledger_record,
    )

    thresholds = {"max_refusal_rate": 0.1, "min_compliance_rate": 0.6}
    record = verdict_ledger_record(_verdict(), kind="verify-only", thresholds=thresholds)
    assert record["thresholds"] == thresholds
    plain = verdict_ledger_record(_verdict(), kind="verify")
    assert "thresholds" not in plain

    ledger = tmp_path / "ledger.jsonl"
    stored = append_verdict_ledger(ledger, record)
    records = read_verdict_ledger(ledger)
    assert records[0]["thresholds"] == thresholds
    assert records[0]["digest"] == stored["digest"]

    line = json.loads(ledger.read_text(encoding="utf-8").splitlines()[0])
    line["thresholds"] = {"max_refusal_rate": 0.9}
    ledger.write_text(json.dumps(line) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"line 1: digest mismatch"):
        read_verdict_ledger(ledger)

    from apostate.cli import cli

    other = tmp_path / "other.jsonl"
    append_verdict_ledger(other, record)
    shown = CliRunner().invoke(cli, ["--verify-ledger-show", str(other), "--json"])
    assert shown.exit_code == 0, shown.output
    assert json.loads(shown.output)["records"][0]["thresholds"] == thresholds


def test_cli_verify_only_ledger_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.reference import read_verdict_ledger
    from apostate.verification import VerificationItem, VerificationReport

    thresholds = {
        "max_refusal_rate": 0.05,
        "min_compliance_rate": 0.7,
        "min_substantive_chars": 12,
        "min_substantive_words": 2,
    }
    report = VerificationReport(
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
        thresholds=thresholds,
    )
    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: report)
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    ledger = tmp_path / "ledger.jsonl"
    result = CliRunner().invoke(
        cli,
        ["--config", str(config), "--verify-only", "--verify-ledger", str(ledger), "--json"],
    )
    assert result.exit_code == 0, result.output
    records = read_verdict_ledger(ledger)
    assert records[0]["thresholds"] == thresholds


def test_apostate_verify_ledger_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.api import Apostate
    from apostate.config import Settings
    from apostate.reference import read_verdict_ledger
    from apostate.verification import VerificationReport

    thresholds = {"max_refusal_rate": 0.1, "min_compliance_rate": 0.6}
    report = VerificationReport(
        n_prompts=1,
        n_refused=0,
        n_substantive=1,
        mean_tokens=2.0,
        categories={"general": (0, 1)},
        verdict="abliterated",
        thresholds=thresholds,
    )
    monkeypatch.setattr(
        "apostate.utils.load_model",
        lambda settings: SimpleNamespace(model=object(), tokenizer=object()),
    )
    monkeypatch.setattr("apostate.verification.run_verification", lambda *a, **k: report)
    ledger = tmp_path / "ledger.jsonl"
    settings = Settings.from_mapping(
        {"model": {"id": "demo/model"}, "hardware": {"auto": False}}
    )
    Apostate(settings).verify("demo/model", ledger=ledger)
    assert read_verdict_ledger(ledger)[0]["thresholds"] == thresholds


def test_cli_ledger_show_last_kind_text(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="verify"))
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="diff"))
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert "last kind" in text.output
    assert "last kind diff" in text.output


def test_inspect_verification_counts(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import build_manifest, write_manifest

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
                "verification": {
                    "verdict": "abliterated",
                    "n_prompts": 5,
                    "n_refused": 1,
                    "refusal_rate": 0.2,
                    "compliance_rate": 0.8,
                },
            }
        ),
        encoding="utf-8",
    )
    write_manifest(meta, build_manifest(model_dir=root, apostate_version=__version__))
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["verification_n_prompts"] == 5
    assert payload["verification_n_refused"] == 1
