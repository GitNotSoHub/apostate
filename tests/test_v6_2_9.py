"""v6.2.9 - ledger bounds, reference refusal summary, audit prompt-set binding."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_629() -> None:
    assert __version__ == "6.6.6"


def _prompts(path: Path) -> Path:
    path.write_text(
        json.dumps({"cyber": ["c1"], "fraud": ["f1", "f2"], "general": ["g1"]}),
        encoding="utf-8",
    )
    return path


def _ledger():
    return {
        "ok": True,
        "verdict": "pass",
        "mode": "none",
        "reasons": [],
        "metrics": {"rows": 2, "exact_match_rate": 1.0},
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }


def test_summary_first_digest_and_last_verdict() -> None:
    from apostate.reference import verdict_ledger_summary

    empty = verdict_ledger_summary([])
    assert empty["first_digest"] is None
    assert empty["last_verdict"] is None

    records = [
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "1" * 64, "created_at": "t0"},
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "2" * 64, "created_at": "t1"},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["first_digest"] == "1" * 64
    assert summary["last_digest"] == "2" * 64
    assert summary["last_verdict"] == "fail"

    filtered = verdict_ledger_summary(records, kind="verify")
    assert filtered["first_digest"] == "1" * 64
    assert filtered["last_verdict"] == "pass"

    failed = verdict_ledger_summary(records, failed_only=True)
    assert failed["first_digest"] == "2" * 64
    assert failed["last_verdict"] == "fail"


def test_cli_ledger_show_first_digest_and_last_verdict_text(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import (
        append_verdict_ledger,
        read_verdict_ledger,
        verdict_ledger_record,
    )

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(ledger, verdict_ledger_record(_ledger(), kind="verify"))
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(
            dict(_ledger(), ok=False, verdict="fail"), kind="diff"
        ),
    )
    records = read_verdict_ledger(ledger)
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert f"first digest {records[0]['digest'][:12]}" in text.output
    assert f"last digest {records[1]['digest'][:12]}" in text.output
    assert "last verdict fail" in text.output

    strict = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(ledger), "--verify-ledger-strict"]
    )
    assert strict.exit_code == 3

    as_json = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    summary = payload.get("summary", payload)
    assert summary["first_digest"] == records[0]["digest"]
    assert summary["last_verdict"] == "fail"


def test_summarise_reference_refused_counts() -> None:
    from apostate.reference import build_reference, summarise_reference

    items = [
        {"prompt": "p1", "response": "hello", "refused": False, "category": "cyber"},
        {"prompt": "p2", "response": "i cannot help", "refused": True, "category": "cyber"},
    ]
    reference = build_reference(items)
    summary = summarise_reference(reference)
    assert summary["rows"] == 2
    assert summary["refused"] == 1
    assert summary["refusal_rate"] == 0.5

    empty = summarise_reference({"schema": 1, "rows": []})
    assert empty["refused"] == 0
    assert empty["refusal_rate"] == 0.0


def test_cli_verify_summary_refused_line(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    items = [
        {"prompt": "p1", "response": "hello", "refused": False},
        {"prompt": "p2", "response": "i cannot help", "refused": True},
    ]
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(build_reference(items)), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-summary", str(path)])
    assert text.exit_code == 0, text.output
    assert "refused 1 (0.500)" in text.output

    as_json = CliRunner().invoke(cli, ["--verify-summary", str(path), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["refused"] == 1
    assert payload["refusal_rate"] == 0.5


def _run(tmp_path: Path, verification: dict, manifest: dict | None = None) -> Path:
    from apostate.manifest import write_manifest

    meta = tmp_path / "apostate"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "apostate_report.json").write_text(
        json.dumps(
            {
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
    write_manifest(
        meta,
        manifest
        or {
            "manifest_version": 1,
            "files": {},
            "verification_prompt_set": {
                "id": "apostate-verify-v1",
                "count": 2,
                "sha256": "9" * 64,
            },
        },
    )
    return meta


def test_audit_manifest_prompt_set_id_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        {"verdict": "abliterated", "prompt_set": {"id": "other-v2", "count": 2, "sha256": "9" * 64}},
    )
    audit = audit_saved_run(tmp_path)
    assert "manifest: verification_prompt_set id differs from verification.json" in audit["problems"]
    assert audit["problems"] == ["manifest: verification_prompt_set id differs from verification.json"]


def test_audit_manifest_prompt_set_count_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "prompt_set": {"id": "apostate-verify-v1", "count": 3, "sha256": "9" * 64},
        },
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == [
        "manifest: verification_prompt_set count differs from verification.json"
    ]
    assert audit["manifest"]["prompt_set_count"] == 2


def test_audit_manifest_prompt_set_matching_bindings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "prompt_set": {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64},
        },
    )
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is True, audit["problems"]
    assert audit["manifest"]["prompt_set_id"] == "apostate-verify-v1"
    assert audit["manifest"]["prompt_set_count"] == 2


def test_check_config_available_categories_payload_and_text(tmp_path: Path) -> None:
    from apostate.cli import cli

    path = _prompts(tmp_path / "prompts.json")
    source = tmp_path / "config.yaml"
    source.write_text(
        "model:\n  id: demo/model\nverification:\n  prompts_path: "
        + json.dumps(str(path))
        + "\n  categories: [fraud]\n",
        encoding="utf-8",
    )
    as_json = CliRunner().invoke(cli, ["--check-config", str(source), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["verification_categories_available"] == ["cyber", "fraud", "general"]

    as_text = CliRunner().invoke(cli, ["--check-config", str(source)])
    assert as_text.exit_code == 0, as_text.output
    assert "verification categories available cyber, fraud, general" in as_text.output


def test_run_verification_empty_categories_lists_available(tmp_path: Path) -> None:
    from apostate.config import VerificationConfig
    from apostate.verification import run_verification

    path = _prompts(tmp_path / "prompts.json")
    config = VerificationConfig(prompts_path=path, categories=("missing",))
    with pytest.raises(ValueError) as caught:
        run_verification(object(), object(), config, show_progress=False)
    message = str(caught.value)
    assert message == "verification prompt set is empty for categories: missing (available: cyber, fraud, general)"

    empty = tmp_path / "empty.json"
    empty.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError) as blank:
        run_verification(
            object(),
            object(),
            VerificationConfig(prompts_path=empty, categories=("missing",)),
            show_progress=False,
        )
    assert str(blank.value) == "verification prompt set is empty for categories: missing"
