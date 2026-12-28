"""v6.4.0 - torch-free audit/manifest imports, reason filters and roll-up, items entry check."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_640() -> None:
    assert __version__ == "6.6.6"


def _prompts(path: Path) -> Path:
    path.write_text(
        json.dumps({"cyber": ["c1"], "fraud": ["f1", "f2"]}),
        encoding="utf-8",
    )
    return path


def _verdict(ok: bool = True, reasons: list[str] | None = None) -> dict:
    return {
        "ok": ok,
        "verdict": "pass" if ok else "fail",
        "mode": "none",
        "reasons": reasons or [],
        "metrics": {"rows": 2, "exact_match_rate": 1.0},
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }


def _run(tmp_path: Path, verification: dict) -> Path:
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
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    return meta


_IMPORT_BLOCK_SCRIPT = """
import sys, importlib.abc, tempfile, json, hashlib
from pathlib import Path

BLOCKED = ("torch", "transformers", "pydantic", "yaml", "numpy")

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError("blocked import: " + fullname, name=fullname)
        return None

sys.meta_path.insert(0, Blocker())
import apostate.reverify as rv
import apostate.manifest as mf

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory) / "run"
    meta = root / "apostate"
    meta.mkdir(parents=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    digest = hashlib.sha256((root / "config.json").read_bytes()).hexdigest()
    (meta / "checksums.sha256").write_text(digest + "  config.json\\n", encoding="utf-8")
    good = rv.audit_checksums(root)
    assert good["present"] and good["verified"] == 1, good
    (root / "config.json").write_text('{"edited": true}', encoding="utf-8")
    modified = rv.audit_checksums(root)
    assert modified["problems"] == ["modified config.json"], modified

    run = Path(directory) / "refresh"
    (run / "apostate").mkdir(parents=True)
    (run / "config.json").write_text("{}", encoding="utf-8")
    (run / "apostate" / "manifest.json").write_text(
        json.dumps({"manifest_version": 1, "files": {}}), encoding="utf-8"
    )
    assert mf.refresh_manifest(run) is True
    refreshed = json.loads((run / "apostate" / "manifest.json").read_text(encoding="utf-8"))
    assert "config.json" in refreshed["files"], refreshed

print("IMPORT_BLOCK_OK")
"""


def test_reverify_and_manifest_work_without_torch() -> None:
    root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_BLOCK_SCRIPT],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "IMPORT_BLOCK_OK" in result.stdout


def test_audit_items_non_object_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "items": [{"prompt": "p", "response": "r", "refused": False}, "bad"],
        },
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: items contains a non-object entry"]

    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "items": [{"prompt": "p", "response": "r", "refused": False}],
        },
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_cli_ledger_failed_passed_mutually_exclusive(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="diff"))
    result = CliRunner().invoke(
        cli,
        [
            "--verify-ledger-show",
            str(ledger),
            "--verify-ledger-failed",
            "--verify-ledger-passed",
        ],
    )
    assert result.exit_code == 2
    assert "mutually exclusive" in result.output


def test_ledger_summary_reason_filter_and_reasons_distribution() -> None:
    from apostate.reference import verdict_ledger_summary

    records = [
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "1",
            "reasons": ["exact_match_below_tolerance", "refusal_rate_increase"],
        },
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "2",
            "reasons": ["exact_match_below_tolerance"],
        },
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "3", "reasons": []},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["reasons"] == {
        "exact_match_below_tolerance": 2,
        "refusal_rate_increase": 1,
    }
    assert verdict_ledger_summary([])["reasons"] == {}

    exact = verdict_ledger_summary(records, reason="exact_match_below_tolerance")
    assert exact["entries"] == 2
    assert exact["reasons"] == {
        "exact_match_below_tolerance": 2,
        "refusal_rate_increase": 1,
    }

    refusal = verdict_ledger_summary(records, reason="refusal_rate_increase")
    assert refusal["entries"] == 1
    assert refusal["first_digest"] == "1"

    assert verdict_ledger_summary(records, reason="missing")["entries"] == 0
    assert verdict_ledger_summary(records, reason="missing")["reasons"] == {}


def test_cli_ledger_show_reason_filter_and_reasons_line(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(
            _verdict(ok=False, reasons=["exact_match_below_tolerance", "refusal_rate_increase"]),
            kind="diff",
        ),
    )
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(_verdict(ok=False, reasons=["exact_match_below_tolerance"]), kind="diff"),
    )

    as_json = CliRunner().invoke(
        cli,
        [
            "--verify-ledger-show",
            str(ledger),
            "--verify-ledger-reason",
            "refusal_rate_increase",
            "--json",
        ],
    )
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["reason"] == "refusal_rate_increase"
    assert payload["entries"] == 1
    assert payload["reasons"] == {
        "exact_match_below_tolerance": 1,
        "refusal_rate_increase": 1,
    }

    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert "reasons exact_match_below_tolerance 2, refusal_rate_increase 1" in text.output

    filtered = CliRunner().invoke(
        cli,
        [
            "--verify-ledger-show",
            str(ledger),
            "--verify-ledger-reason",
            "exact_match_below_tolerance",
        ],
    )
    assert filtered.exit_code == 0, filtered.output
    assert "reason exact_match_below_tolerance" in " ".join(filtered.output.split())


def test_check_config_categories_ok(tmp_path: Path) -> None:
    from apostate.cli import cli

    path = _prompts(tmp_path / "prompts.json")
    valid = tmp_path / "valid.yaml"
    valid.write_text(
        "model:\n  id: demo/model\nverification:\n  prompts_path: "
        + json.dumps(str(path))
        + "\n  categories: [fraud]\n",
        encoding="utf-8",
    )
    ok_result = CliRunner().invoke(cli, ["--check-config", str(valid), "--json"])
    assert ok_result.exit_code == 0, ok_result.output
    assert json.loads(ok_result.output)["verification_categories_ok"] is True

    invalid = tmp_path / "invalid.yaml"
    invalid.write_text(
        "model:\n  id: demo/model\nverification:\n  prompts_path: "
        + json.dumps(str(path))
        + "\n  categories: [fraud, ghost]\n",
        encoding="utf-8",
    )
    bad_result = CliRunner().invoke(cli, ["--check-config", str(invalid), "--json"])
    assert bad_result.exit_code == 0, bad_result.output
    payload = json.loads(bad_result.output)
    assert payload["verification_categories_ok"] is False
    assert payload["verification_categories_missing"] == ["ghost"]
