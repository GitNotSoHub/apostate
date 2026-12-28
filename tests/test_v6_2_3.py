"""v6.2.3 - manifest-binding audit checks, ledger failed/limit filters, inspect manifest binding."""

from __future__ import annotations

import json
from pathlib import Path

from apostate import __version__
from click.testing import CliRunner


def test_version_is_623() -> None:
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


def test_verdict_ledger_summary_failed_only() -> None:
    from apostate.reference import verdict_ledger_summary

    records = [
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "1", "created_at": "t0"},
        {"kind": "verify", "ok": False, "verdict": "fail", "digest": "2", "created_at": "t1"},
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "3", "created_at": "t2"},
    ]
    failed = verdict_ledger_summary(records, failed_only=True)
    assert failed["entries"] == 2
    assert failed["passed"] == 0 and failed["failed"] == 2
    assert failed["first_created_at"] == "t1"
    assert failed["last_digest"] == "3"

    combined = verdict_ledger_summary(records, kind="verify", failed_only=True)
    assert combined["entries"] == 1
    assert combined["last_digest"] == "2"
    assert combined["kinds"] == {"verify": 1}


def test_cli_ledger_failed_and_limit_filters(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(
        ledger, verdict_ledger_record(_verdict(), kind="verify", created_at="t0")
    )
    append_verdict_ledger(
        ledger, verdict_ledger_record(_verdict(ok=False), kind="verify", created_at="t1")
    )
    append_verdict_ledger(
        ledger, verdict_ledger_record(_verdict(ok=False), kind="diff", created_at="t2")
    )
    append_verdict_ledger(
        ledger, verdict_ledger_record(_verdict(), kind="verify", created_at="t3")
    )

    failed = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(ledger), "--verify-ledger-failed", "--json"]
    )
    assert failed.exit_code == 0, failed.output
    payload = json.loads(failed.output)
    assert payload["failed_only"] is True
    assert payload["entries"] == 2
    assert payload["passed"] == 0 and payload["failed"] == 2
    assert [row["ok"] for row in payload["records"]] == [False, False]

    combined = CliRunner().invoke(
        cli,
        [
            "--verify-ledger-show",
            str(ledger),
            "--verify-ledger-failed",
            "--verify-ledger-kind",
            "verify",
            "--json",
        ],
    )
    assert combined.exit_code == 0, combined.output
    payload = json.loads(combined.output)
    assert payload["entries"] == 1
    assert payload["records"][0]["kind"] == "verify"

    limited = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(ledger), "--verify-ledger-limit", "2", "--json"]
    )
    assert limited.exit_code == 0, limited.output
    payload = json.loads(limited.output)
    assert payload["limit"] == 2
    assert payload["entries"] == 2
    assert payload["first_created_at"] == "t2"
    assert payload["last_created_at"] == "t3"
    assert len(payload["records"]) == 2

    text = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(ledger), "--verify-ledger-failed"]
    )
    assert text.exit_code == 0, text.output
    assert "2 entries | 0 passed | 2 failed" in text.output


def _full_run(tmp_path: Path) -> tuple[Path, dict, dict]:
    from apostate.manifest import build_manifest, write_manifest
    from apostate.reference import build_reference

    root = tmp_path / "run"
    meta = root / "apostate"
    meta.mkdir(parents=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    report = {
        "schema": 1,
        "apostate_version": __version__,
        "model": "demo/model",
        "ablation": {},
        "grade": {},
    }
    (meta / "apostate_report.json").write_text(json.dumps(report), encoding="utf-8")
    block = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    fingerprint = {"name": "demo/tok", "vocab_size": 3, "sha256": "a" * 64}
    thresholds = {
        "max_refusal_rate": 0.1,
        "min_compliance_rate": 0.6,
        "min_substantive_chars": 40,
        "min_substantive_words": 8,
    }
    reference = build_reference(_items(), prompt_set=block, tokenizer=fingerprint)
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    (meta / "verification.json").write_text(
        json.dumps(
            {
                "verdict": "abliterated",
                "prompt_set": block,
                "tokenizer": fingerprint,
                "thresholds": thresholds,
                "items": _items(),
            }
        ),
        encoding="utf-8",
    )
    (meta / "screen.json").write_text(json.dumps({"verdict": "PASS"}), encoding="utf-8")
    (meta / "evidence.json").write_text(
        json.dumps({"verification_reference_digest": reference["digest"]}), encoding="utf-8"
    )
    (meta / "checksums.sha256").write_text("{}\n", encoding="utf-8")
    write_manifest(meta, build_manifest(model_dir=root, apostate_version=__version__))
    return root, reference, thresholds


def test_audit_saved_run_manifest_bindings(tmp_path: Path) -> None:
    from apostate.manifest import write_manifest
    from apostate.reverify import audit_saved_run

    root, reference, thresholds = _full_run(tmp_path)
    clean = audit_saved_run(root)
    assert clean["ok"] is True
    assert clean["manifest"]["reference_digest"] == reference["digest"]
    assert clean["manifest"]["thresholds"] == thresholds
    assert clean["manifest"]["prompt_set_sha256"] == "9" * 64
    assert clean["manifest"]["tokenizer"]["name"] == "demo/tok"

    meta = root / "apostate"
    tampered = json.loads((meta / "manifest.json").read_text(encoding="utf-8"))
    tampered["verification_reference"]["digest"] = "0" * 64
    tampered["verification_prompt_set"]["sha256"] = "0" * 64
    tampered["verification_tokenizer"] = {"name": "other/tok", "vocab_size": 3, "sha256": "a" * 64}
    tampered["verification_thresholds"] = {"max_refusal_rate": 0.5}
    write_manifest(meta, tampered)
    audit = audit_saved_run(root)
    assert audit["ok"] is False
    assert "manifest: verification_reference digest differs from the reference" in audit["problems"]
    assert (
        "manifest: verification_prompt_set sha256 differs from verification.json"
        in audit["problems"]
    )
    assert "manifest: verification_tokenizer differs from verification.json" in audit["problems"]
    assert "manifest: verification_thresholds differs from verification.json" in audit["problems"]


def test_inspect_manifest_reference_ok(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import write_manifest

    root, _reference, _thresholds = _full_run(tmp_path)
    model = root
    meta = model / "apostate"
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
    from apostate.manifest import build_manifest

    write_manifest(meta, build_manifest(model_dir=model, apostate_version=__version__))
    ok = CliRunner().invoke(cli, ["--inspect", str(model), "--json"])
    assert ok.exit_code == 0, ok.output
    assert json.loads(ok.output)["manifest_reference_ok"] is True

    tampered = json.loads((meta / "manifest.json").read_text(encoding="utf-8"))
    tampered["verification_reference"]["digest"] = "0" * 64
    write_manifest(meta, tampered)
    bad = CliRunner().invoke(cli, ["--inspect", str(model), "--json"])
    assert bad.exit_code == 0, bad.output
    payload = json.loads(bad.output)
    assert payload["manifest_ok"] is True
    assert payload["manifest_reference_ok"] is False

    stripped = json.loads((meta / "manifest.json").read_text(encoding="utf-8"))
    stripped.pop("verification_reference", None)
    write_manifest(meta, stripped)
    none = CliRunner().invoke(cli, ["--inspect", str(model), "--json"])
    assert json.loads(none.output)["manifest_reference_ok"] is None
