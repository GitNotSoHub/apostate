"""v6.2.4 - inspect manifest bindings, ledger strict mode, summary last_kind."""

from __future__ import annotations

import json
from pathlib import Path

from apostate import __version__
from click.testing import CliRunner


def test_version_is_624() -> None:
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


def test_summary_last_kind() -> None:
    from apostate.reference import verdict_ledger_summary

    assert verdict_ledger_summary([])["last_kind"] is None
    records = [
        {"kind": "verify", "ok": True, "digest": "1"},
        {"kind": "diff", "ok": True, "digest": "2"},
    ]
    assert verdict_ledger_summary(records)["last_kind"] == "diff"
    assert verdict_ledger_summary(records, kind="verify")["last_kind"] == "verify"


def test_cli_ledger_verdicts_text_and_strict(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(
        ledger, verdict_ledger_record(_verdict(), kind="verify", created_at="t0")
    )
    append_verdict_ledger(
        ledger, verdict_ledger_record(_verdict(ok=False), kind="verify", created_at="t1")
    )
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert "verdicts" in text.output
    assert "fail 1, pass 1" in text.output
    assert "first created" in text.output

    strict = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(ledger), "--verify-ledger-strict", "--json"]
    )
    assert strict.exit_code == 3
    payload = json.loads(strict.output)
    assert payload["strict"] is True
    assert payload["failed"] == 1 and payload["passed"] == 1

    passing = tmp_path / "passing.jsonl"
    append_verdict_ledger(passing, verdict_ledger_record(_verdict(), kind="verify"))
    ok = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(passing), "--verify-ledger-strict", "--json"]
    )
    assert ok.exit_code == 0, ok.output


def _model_with_verification(tmp_path: Path, name: str = "model") -> Path:
    from apostate.manifest import build_manifest, write_manifest
    from apostate.reference import build_reference

    root = tmp_path / name
    meta = root / "apostate"
    meta.mkdir(parents=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    block = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    fingerprint = {"name": "demo/tok", "vocab_size": 3, "sha256": "a" * 64}
    thresholds = {
        "max_refusal_rate": 0.1,
        "min_compliance_rate": 0.6,
        "min_substantive_chars": 40,
        "min_substantive_words": 8,
    }
    items = _items()
    reference = build_reference(items, prompt_set=block, tokenizer=fingerprint)
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    (meta / "verification.json").write_text(
        json.dumps(
            {
                "verdict": "abliterated",
                "prompt_set": block,
                "tokenizer": fingerprint,
                "thresholds": thresholds,
                "items": items,
            }
        ),
        encoding="utf-8",
    )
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
                    "prompt_set": block,
                    "tokenizer": fingerprint,
                    "thresholds": thresholds,
                },
            }
        ),
        encoding="utf-8",
    )
    write_manifest(meta, build_manifest(model_dir=root, apostate_version=__version__))
    return root


def test_audit_manifest_block_files_count(tmp_path: Path) -> None:
    from apostate.reverify import audit_saved_run

    model = _model_with_verification(tmp_path)
    audit = audit_saved_run(model)
    manifest = json.loads((model / "apostate" / "manifest.json").read_text(encoding="utf-8"))
    assert audit["manifest"]["files"] == len(manifest["files"])
    assert audit["manifest"]["files"] >= 4


def test_inspect_manifest_bindings(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import build_manifest, write_manifest

    model = _model_with_verification(tmp_path)
    ok = CliRunner().invoke(cli, ["--inspect", str(model), "--json"])
    assert ok.exit_code == 0, ok.output
    payload = json.loads(ok.output)
    assert payload["manifest_reference_ok"] is True
    assert payload["manifest_prompt_set_ok"] is True
    assert payload["manifest_tokenizer_ok"] is True
    assert payload["manifest_thresholds_ok"] is True
    assert payload["manifest_bindings_ok"] is True

    meta = model / "apostate"
    tampered = json.loads((meta / "manifest.json").read_text(encoding="utf-8"))
    tampered["verification_thresholds"] = {"max_refusal_rate": 0.5}
    write_manifest(meta, tampered)
    bad = CliRunner().invoke(cli, ["--inspect", str(model), "--json"])
    payload = json.loads(bad.output)
    assert payload["manifest_ok"] is True
    assert payload["manifest_thresholds_ok"] is False
    assert payload["manifest_bindings_ok"] is False

    plain = tmp_path / "plain"
    (plain / "apostate").mkdir(parents=True)
    (plain / "config.json").write_text("{}", encoding="utf-8")
    (plain / "apostate" / "apostate_report.json").write_text(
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
    write_manifest(
        plain / "apostate", build_manifest(model_dir=plain, apostate_version=__version__)
    )
    none = CliRunner().invoke(cli, ["--inspect", str(plain), "--json"])
    payload = json.loads(none.output)
    assert payload["manifest_bindings_ok"] is None
