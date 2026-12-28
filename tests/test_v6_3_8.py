"""v6.3.8 - missing categories in check-config/plan, audit prompt-set & coverage checks, ledger thresholds bounds."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_638() -> None:
    assert __version__ == "6.6.6"


def _prompts(path: Path) -> Path:
    path.write_text(
        json.dumps({"cyber": ["c1"], "fraud": ["f1", "f2"], "general": ["g1"]}),
        encoding="utf-8",
    )
    return path


def _verdict(ok: bool = True) -> dict:
    return {
        "ok": ok,
        "verdict": "pass" if ok else "fail",
        "mode": "none",
        "reasons": [],
        "metrics": {"rows": 2, "exact_match_rate": 1.0},
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }


def _run(tmp_path: Path, verification: dict | None) -> Path:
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
    if verification is not None:
        (meta / "verification.json").write_text(json.dumps(verification), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    return meta


def test_check_config_categories_missing(tmp_path: Path) -> None:
    from apostate.cli import cli

    path = _prompts(tmp_path / "prompts.json")
    source = tmp_path / "config.yaml"
    source.write_text(
        "model:\n  id: demo/model\nverification:\n  prompts_path: "
        + json.dumps(str(path))
        + "\n  categories: [fraud, ghost]\n",
        encoding="utf-8",
    )
    as_json = CliRunner().invoke(cli, ["--check-config", str(source), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["verification_categories_missing"] == ["ghost"]

    as_text = CliRunner().invoke(cli, ["--check-config", str(source)])
    assert as_text.exit_code == 0, as_text.output
    assert "verification categories missing ghost" in as_text.output

    clean_source = tmp_path / "clean.yaml"
    clean_source.write_text(
        "model:\n  id: demo/model\nverification:\n  prompts_path: "
        + json.dumps(str(path))
        + "\n  categories: [fraud]\n",
        encoding="utf-8",
    )
    clean = CliRunner().invoke(cli, ["--check-config", str(clean_source), "--json"])
    assert json.loads(clean.output)["verification_categories_missing"] == []
    clean_text = CliRunner().invoke(cli, ["--check-config", str(clean_source)])
    assert "verification categories missing" not in clean_text.output


def test_plan_categories_missing(tmp_path: Path) -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    path = _prompts(tmp_path / "prompts.json")
    settings = Settings.from_mapping(
        {
            "model": {"id": "demo/model"},
            "hardware": {"auto": False},
            "verification": {"prompts_path": str(path), "categories": ["fraud", "ghost"]},
        }
    )
    plan = Apostate(settings).plan()
    assert plan["verification_categories_missing"] == ["ghost"]
    assert plan["verification_category_counts"] == {"cyber": 1, "fraud": 2, "general": 1}


def test_audit_prompt_set_count_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    block = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    _run(tmp_path, {"verdict": "abliterated", "n_prompts": 3, "prompt_set": block})
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: prompt_set count differs from n_prompts"]

    consistent = dict(block, count=3)
    _run(tmp_path, {"verdict": "abliterated", "n_prompts": 3, "prompt_set": consistent})
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]

    _run(tmp_path, {"verdict": "abliterated", "prompt_set": block})
    assert audit_saved_run(tmp_path)["ok"] is True


def test_audit_token_coverage_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    items = [
        {"prompt": "p1", "response": "r1", "refused": False, "token_ids": [1, 2]},
        {"prompt": "p2", "response": "r2", "refused": False},
    ]
    _run(tmp_path, {"verdict": "abliterated", "token_coverage": 1.0, "items": items})
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: token_coverage differs from items"]

    _run(tmp_path, {"verdict": "abliterated", "token_coverage": 0.5, "items": items})
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_ledger_summary_first_last_thresholds() -> None:
    from apostate.reference import verdict_ledger_summary

    first_t = {"max_refusal_rate": 0.1, "min_compliance_rate": 0.6}
    last_t = {"max_refusal_rate": 0.2}
    records = [
        {"kind": "verify-only", "ok": True, "verdict": "pass", "digest": "1", "thresholds": first_t},
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "2"},
        {"kind": "diff", "ok": True, "verdict": "pass", "digest": "3", "thresholds": last_t},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["first_thresholds"] == first_t
    assert summary["last_thresholds"] == last_t

    verify_only = verdict_ledger_summary(records, kind="verify-only")
    assert verify_only["first_thresholds"] == first_t
    assert verify_only["last_thresholds"] == first_t

    empty = verdict_ledger_summary([])
    assert empty["first_thresholds"] is None
    assert empty["last_thresholds"] is None

    failed = verdict_ledger_summary(records, failed_only=True)
    assert failed["first_thresholds"] is None
    assert failed["last_thresholds"] is None


def test_cli_ledger_show_thresholds_lines(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(
            _verdict(),
            kind="verify-only",
            thresholds={"max_refusal_rate": 0.1, "min_compliance_rate": 0.6},
        ),
    )
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(_verdict(), kind="diff", thresholds={"max_refusal_rate": 0.2}),
    )
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert (
        "first thresholds max_refusal_rate=0.1, min_compliance_rate=0.6" in text.output
    )
    assert "last thresholds max_refusal_rate=0.2" in text.output

    as_json = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["first_thresholds"] == {
        "max_refusal_rate": 0.1,
        "min_compliance_rate": 0.6,
    }
    assert payload["last_thresholds"] == {"max_refusal_rate": 0.2}


def test_cli_verify_run_verification_bit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(tmp_path / "with", {"verdict": "abliterated"})
    text = CliRunner().invoke(cli, ["--verify-run", str(tmp_path / "with")])
    assert text.exit_code == 0, text.output
    flattened = " ".join(text.output.split())
    assert "verification abliterated" in flattened

    _run(tmp_path / "without", None)
    plain = CliRunner().invoke(cli, ["--verify-run", str(tmp_path / "without")])
    assert plain.exit_code == 0, plain.output
    assert "verification " not in " ".join(plain.output.split())
