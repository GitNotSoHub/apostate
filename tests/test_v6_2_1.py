"""v6.2.1 - ledger chain-checked appends, show records, evidence reference digest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_621() -> None:
    assert __version__ == "6.6.6"


def _verdict(ok: bool = True) -> dict:
    return {
        "ok": ok,
        "verdict": "pass" if ok else "fail",
        "mode": "none",
        "reasons": [] if ok else ["exact_match_below_tolerance"],
        "metrics": {"rows": 2, "exact_match_rate": 1.0},
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }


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


# ---------------------------------------------------------------------------
# V621-C1 - append verifies the existing chain
# ---------------------------------------------------------------------------


def test_append_refuses_broken_ledger(tmp_path: Path) -> None:
    from apostate.reference import (
        append_verdict_ledger,
        verdict_ledger_record,
    )

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="verify"))
    line = json.loads(ledger.read_text(encoding="utf-8").splitlines()[0])
    line["ok"] = False
    ledger.write_text(json.dumps(line) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="line 1: digest mismatch"):
        append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="verify"))
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 1


def test_summary_last_created_at() -> None:
    from apostate.reference import verdict_ledger_summary

    assert verdict_ledger_summary([])["last_created_at"] is None
    records = [
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "1", "created_at": "t0"},
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "2", "created_at": "t1"},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["last_created_at"] == "t1"
    assert summary["last_digest"] == "2"


# ---------------------------------------------------------------------------
# V621-C2 / C4 - --verify-ledger-show records and CLI append errors
# ---------------------------------------------------------------------------


def test_cli_verify_ledger_show_records(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(json.dumps(build_reference(_items())), encoding="utf-8")
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps({"items": _items()}), encoding="utf-8")
    ledger = tmp_path / "ledger.jsonl"
    first = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-ledger",
            str(ledger),
            "--json",
        ],
    )
    assert first.exit_code == 0, first.output

    changed = _items()
    changed[0]["response"] = "goodbye world"
    changed_path = tmp_path / "changed.json"
    changed_path.write_text(json.dumps({"items": changed}), encoding="utf-8")
    second = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(changed_path),
            "--verify-ledger",
            str(ledger),
            "--json",
        ],
    )
    assert second.exit_code == 3

    shown = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert shown.exit_code == 0, shown.output
    payload = json.loads(shown.output)
    assert [row["index"] for row in payload["records"]] == [1, 2]
    assert payload["records"][0]["kind"] == "verify"
    assert payload["records"][0]["ok"] is True
    assert payload["records"][1]["ok"] is False
    assert payload["records"][1]["reasons"]
    assert payload["last_created_at"] == payload["records"][1]["created_at"]

    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert "#1 verify ok" in text.output
    assert "#2 verify FAILED" in text.output


def test_cli_ledger_append_errors_are_usage(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import (
        append_verdict_ledger,
        build_reference,
        verdict_ledger_record,
    )

    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(json.dumps(build_reference(_items())), encoding="utf-8")
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps({"items": _items()}), encoding="utf-8")

    tampered = tmp_path / "tampered.jsonl"
    append_verdict_ledger(tampered, verdict_ledger_record(_verdict(), kind="verify"))
    line = json.loads(tampered.read_text(encoding="utf-8").splitlines()[0])
    line["ok"] = False
    tampered.write_text(json.dumps(line) + "\n", encoding="utf-8")
    refused = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-ledger",
            str(tampered),
            "--json",
        ],
    )
    assert refused.exit_code == 2
    assert "--verify-ledger" in refused.output
    assert "digest mismatch" in refused.output

    blocked = tmp_path / "blocked.jsonl"
    blocked.mkdir()
    unwritable = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-ledger",
            str(blocked),
            "--json",
        ],
    )
    assert unwritable.exit_code == 2
    assert "--verify-ledger" in unwritable.output


# ---------------------------------------------------------------------------
# V621-C5 / C6 / C7 - evidence records and cross-checks the reference digest
# ---------------------------------------------------------------------------


def test_verify_only_evidence_reference_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.verification import VerificationItem, VerificationReport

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
    )
    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: report)
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--config", str(config), "--verify-only", "--json"])
    assert result.exit_code == 0, result.output
    reference = json.loads(
        (tmp_path / "apostate" / "verification_reference.json").read_text(encoding="utf-8")
    )
    evidence = json.loads((tmp_path / "apostate" / "evidence.json").read_text(encoding="utf-8"))
    assert evidence["verification_reference_digest"] == reference["digest"]


def test_audit_saved_run_evidence_reference_digest_crosscheck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    meta = _write_run(tmp_path)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    reference = build_reference(_items())
    (meta / "verification_reference.json").write_text(
        json.dumps(reference), encoding="utf-8"
    )
    (meta / "evidence.json").write_text(
        json.dumps({"verification_reference_digest": reference["digest"]}), encoding="utf-8"
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True
    assert clean["evidence"]["verification_reference_digest"] == reference["digest"]

    (meta / "evidence.json").write_text(
        json.dumps({"verification_reference_digest": "0" * 64}), encoding="utf-8"
    )
    dirty = audit_saved_run(tmp_path)
    assert dirty["ok"] is False
    assert "evidence: verification_reference_digest differs from reference" in dirty["problems"]


# ---------------------------------------------------------------------------
# V621-C8 / C9 - doctor schema and canonical_json export
# ---------------------------------------------------------------------------


def test_doctor_reports_ledger_schema() -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    settings = Settings.from_mapping(
        {"model": {"id": "demo/model"}, "hardware": {"auto": False}}
    )
    doctor = Apostate(settings).doctor()
    assert doctor["contracts"]["verdict_ledger_schema"] == 1
    assert doctor["contracts"]["reference_schema"] == 1


def test_canonical_json_lazy_export() -> None:
    from apostate import canonical_json

    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'
