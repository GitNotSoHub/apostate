"""v6.3.6 - ledger mode filter/rollup, audit token checks, inspect reference rates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_636() -> None:
    assert __version__ == "6.6.6"


def _items() -> list[dict]:
    return [
        {"prompt": "p1", "response": "hello world", "refused": False, "category": "cyber"},
        {"prompt": "p2", "response": "i cannot help", "refused": True, "category": "cyber"},
    ]


def _verdict(ok: bool = True, mode: str = "none") -> dict:
    return {
        "ok": ok,
        "verdict": "pass" if ok else "fail",
        "mode": mode,
        "reasons": [],
        "metrics": {"rows": 2, "exact_match_rate": 1.0},
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }


def _run(tmp_path: Path, verification: dict, report: dict | None = None) -> Path:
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
    (meta / "verification.json").write_text(json.dumps(verification), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    return meta


def test_ledger_summary_mode_filter() -> None:
    from apostate.reference import verdict_ledger_summary

    records = [
        {"kind": "verify", "ok": True, "verdict": "pass", "mode": None, "digest": "1"},
        {"kind": "diff", "ok": False, "verdict": "fail", "mode": "strict", "digest": "2"},
        {"kind": "diff", "ok": True, "verdict": "pass", "mode": "loose", "digest": "3"},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["modes"] == {"loose": 1, "strict": 1}
    assert summary["first_mode"] is None
    assert summary["last_mode"] == "loose"

    strict = verdict_ledger_summary(records, mode="strict")
    assert strict["entries"] == 1
    assert strict["first_mode"] == "strict"
    assert strict["last_mode"] == "strict"
    assert strict["first_digest"] == "2"

    assert verdict_ledger_summary(records, mode="nope")["entries"] == 0
    assert verdict_ledger_summary(records, mode="nope")["modes"] == {}
    assert verdict_ledger_summary([])["first_mode"] is None
    assert verdict_ledger_summary([])["last_mode"] is None
    assert verdict_ledger_summary(records, kind="verify", mode="strict")["entries"] == 0


def test_cli_ledger_show_mode_filter(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(mode="none"), kind="diff"))
    append_verdict_ledger(
        ledger, verdict_ledger_record(_verdict(ok=False, mode="strict"), kind="diff")
    )

    as_json = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(ledger), "--verify-ledger-mode", "strict", "--json"]
    )
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["mode"] == "strict"
    assert payload["entries"] == 1
    assert payload["modes"] == {"strict": 1}
    assert payload["first_mode"] == "strict"
    assert payload["last_mode"] == "strict"

    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert "modes none 1, strict 1" in text.output
    assert "first mode none" in text.output
    assert "last mode strict" in text.output

    filtered = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(ledger), "--verify-ledger-mode", "strict"]
    )
    assert filtered.exit_code == 0, filtered.output
    flattened = " ".join(filtered.output.split())
    assert "filter mode strict" in flattened


def test_audit_mean_tokens_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    items = [
        {"prompt": "p1", "response": "r1", "refused": False, "tokens": 2},
        {"prompt": "p2", "response": "r2", "refused": False, "tokens": 4},
    ]
    _run(tmp_path, {"verdict": "abliterated", "mean_tokens": 9.0, "items": items})
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: mean_tokens differs from items"]

    _run(tmp_path, {"verdict": "abliterated", "mean_tokens": 3.0, "items": items})
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_audit_token_rows_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    items = [
        {"prompt": "p1", "response": "r1", "refused": False, "token_ids": [1, 2]},
        {"prompt": "p2", "response": "r2", "refused": False},
    ]
    _run(tmp_path, {"verdict": "abliterated", "token_rows": 2, "items": items})
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: token_rows differs from items"]

    _run(tmp_path, {"verdict": "abliterated", "token_rows": 1, "items": items})
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_audit_report_thresholds_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    block = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    thresholds = {"max_refusal_rate": 0.1, "min_compliance_rate": 0.6}
    report = {
        "schema": 1,
        "apostate_version": __version__,
        "model": "m",
        "ablation": {},
        "grade": {},
        "verification": {
            "verdict": "abliterated",
            "prompt_set": block,
            "thresholds": thresholds,
        },
    }
    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "prompt_set": block,
            "thresholds": dict(thresholds, max_refusal_rate=0.2),
        },
        report=report,
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == [
        "verification: report thresholds differ from verification.json"
    ]

    _run(
        tmp_path,
        {"verdict": "abliterated", "prompt_set": block, "thresholds": thresholds},
        report=report,
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_inspect_reference_refused_fields(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import build_manifest, write_manifest
    from apostate.reference import build_reference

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
    reference = build_reference(_items())
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, build_manifest(model_dir=root, apostate_version=__version__))
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["reference_refused"] == 1
    assert payload["reference_refusal_rate"] == 0.5
    assert payload["reference_refused_categories"] == {"cyber": 1}
