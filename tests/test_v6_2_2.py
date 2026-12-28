"""v6.2.2 - ledger kind filter, tokenizer validation, inspect evidence binding."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_622() -> None:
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


def test_verdict_ledger_summary_kind_filter() -> None:
    from apostate.reference import verdict_ledger_summary

    records = [
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "1", "created_at": "t0"},
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "2", "created_at": "t1"},
        {"kind": "verify", "ok": False, "verdict": "fail", "digest": "3", "created_at": "t2"},
    ]
    overall = verdict_ledger_summary(records)
    assert overall["entries"] == 3
    assert overall["first_created_at"] == "t0"
    assert overall["last_created_at"] == "t2"

    filtered = verdict_ledger_summary(records, kind="verify")
    assert filtered["entries"] == 2
    assert filtered["passed"] == 1 and filtered["failed"] == 1
    assert filtered["kinds"] == {"verify": 2}
    assert filtered["first_created_at"] == "t0"
    assert filtered["last_digest"] == "3"
    assert filtered["last_created_at"] == "t2"

    empty = verdict_ledger_summary(records, kind="missing")
    assert empty["entries"] == 0
    assert empty["first_created_at"] is None and empty["last_created_at"] is None


def test_ledger_schema_validation(tmp_path: Path) -> None:
    from apostate.reference import (
        VERDICT_LEDGER_SCHEMA,
        append_verdict_ledger,
        read_verdict_ledger,
        verdict_ledger_record,
    )

    ledger = tmp_path / "ledger.jsonl"
    with pytest.raises(ValueError, match="unsupported verdict ledger schema 2"):
        append_verdict_ledger(ledger, {"schema": 2, "kind": "verify", "ok": True})
    assert not ledger.exists()

    manual = verdict_ledger_record(_verdict(), kind="verify")
    del manual["schema"]
    stored = append_verdict_ledger(ledger, manual)
    assert stored["schema"] == VERDICT_LEDGER_SCHEMA

    ledger.write_text(
        json.dumps({"schema": 2, "kind": "verify"}) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"line 1: unsupported record schema 2"):
        read_verdict_ledger(ledger)


def test_cli_verify_ledger_kind_filter(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(
        ledger, verdict_ledger_record(_verdict(), kind="verify", created_at="t0")
    )
    append_verdict_ledger(
        ledger, verdict_ledger_record(_verdict(ok=False), kind="diff", created_at="t1")
    )
    append_verdict_ledger(
        ledger, verdict_ledger_record(_verdict(), kind="verify", created_at="t2")
    )

    all_rows = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert all_rows.exit_code == 0, all_rows.output
    payload = json.loads(all_rows.output)
    assert payload["entries"] == 3
    assert payload["kind"] is None
    assert len(payload["records"]) == 3

    verify_only = CliRunner().invoke(
        cli,
        [
            "--verify-ledger-show",
            str(ledger),
            "--verify-ledger-kind",
            "verify",
            "--json",
        ],
    )
    assert verify_only.exit_code == 0, verify_only.output
    filtered = json.loads(verify_only.output)
    assert filtered["kind"] == "verify"
    assert filtered["entries"] == 2
    assert filtered["passed"] == 2 and filtered["failed"] == 0
    assert filtered["kinds"] == {"verify": 2}
    assert [row["kind"] for row in filtered["records"]] == ["verify", "verify"]
    assert filtered["first_created_at"] == "t0"
    assert filtered["last_created_at"] == "t2"

    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert "last created" in text.output
    assert "t2" in text.output


def test_build_reference_validates_tokenizer() -> None:
    from apostate.reference import build_reference

    for bad, needle in (
        ("nope", "'tokenizer' must be an object"),
        ({"name": 7}, "'tokenizer.name' must be a string or null"),
        ({"vocab_size": -1}, "'tokenizer.vocab_size' must be a non-negative integer"),
        ({"sha256": "zz"}, "'tokenizer.sha256' must be a lowercase SHA-256 hex string"),
    ):
        with pytest.raises(ValueError, match=re.escape(needle)):
            build_reference(_items(), tokenizer=bad)  # type: ignore[arg-type]
    accepted = build_reference(
        _items(), tokenizer={"name": "demo/tok", "vocab_size": 3, "sha256": None}
    )
    assert accepted["tokenizer"]["name"] == "demo/tok"


def _saved_model(
    tmp_path: Path, name: str = "model", evidence: dict | None = None
) -> Path:
    from apostate.manifest import build_manifest, write_manifest
    from apostate.reference import build_reference

    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")
    meta = root / "apostate"
    meta.mkdir(exist_ok=True)
    reference = build_reference(_items())
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    (meta / "evidence.json").write_text(json.dumps(evidence or {}), encoding="utf-8")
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
    write_manifest(meta, build_manifest(model_dir=root, apostate_version=__version__))
    return root


def test_inspect_reference_evidence_ok(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    digest = build_reference(_items())["digest"]
    matching = _saved_model(tmp_path, "matching", {"verification_reference_digest": digest})
    result = CliRunner().invoke(cli, ["--inspect", str(matching), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["reference_evidence_ok"] is True

    wrong = _saved_model(tmp_path, "wrong", {"verification_reference_digest": "0" * 64})
    payload = json.loads(CliRunner().invoke(cli, ["--inspect", str(wrong), "--json"]).output)
    assert payload["reference_evidence_ok"] is False

    missing = _saved_model(tmp_path, "missing", {})
    payload = json.loads(CliRunner().invoke(cli, ["--inspect", str(missing), "--json"]).output)
    assert payload["reference_evidence_ok"] is None


def test_apostate_verify_ledger_param(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from apostate.api import Apostate
    from apostate.config import Settings
    from apostate.reference import read_verdict_ledger
    from apostate.verification import VerificationReport

    report = VerificationReport(
        n_prompts=1,
        n_refused=0,
        n_substantive=1,
        mean_tokens=2.0,
        categories={"general": (0, 1)},
        verdict="abliterated",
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
    returned = Apostate(settings).verify("demo/model", ledger=ledger)
    assert returned is report
    records = read_verdict_ledger(ledger)
    assert len(records) == 1
    assert records[0]["kind"] == "verify-only"
    assert records[0]["ok"] is True
    assert records[0]["verdict"] == "abliterated"
    assert records[0]["metrics"]["compliance_rate"] == 1.0


def test_lazy_exports_for_v622_names() -> None:
    from apostate import (
        compare_probes,
        fold_back,
        read_journal,
        summarise_subspace,
        validate_subspace,
    )

    assert callable(compare_probes) and callable(fold_back)
    assert callable(read_journal)
    assert callable(summarise_subspace) and callable(validate_subspace)
