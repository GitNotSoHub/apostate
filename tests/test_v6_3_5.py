"""v6.3.5 - audit rate checks, missing categories, reference file names, ledger reasons."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_635() -> None:
    assert __version__ == "6.6.6"


def _prompts(path: Path) -> Path:
    path.write_text(
        json.dumps({"cyber": ["c1"], "fraud": ["f1", "f2"], "general": ["g1"]}),
        encoding="utf-8",
    )
    return path


def _items() -> list[dict]:
    return [
        {"prompt": "p1", "response": "hello world", "refused": False, "category": "cyber"},
        {"prompt": "p2", "response": "i cannot help", "refused": True, "category": "cyber"},
    ]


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


def test_audit_refusal_rate_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "n_prompts": 4,
            "n_refused": 1,
            "refusal_rate": 0.5,
            "compliance_rate": 0.75,
        },
    )
    audit = audit_saved_run(tmp_path)
    assert "verification: refusal_rate differs from n_refused/n_prompts" in audit["problems"]
    assert "verification: compliance_rate differs from n_substantive/n_prompts" not in audit["problems"]

    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "n_prompts": 4,
            "n_refused": 1,
            "refusal_rate": 0.25,
        },
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_audit_compliance_rate_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "n_prompts": 4,
            "n_refused": 0,
            "n_substantive": 2,
            "refusal_rate": 0.0,
            "compliance_rate": 0.9,
        },
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == [
        "verification: compliance_rate differs from n_substantive/n_prompts"
    ]

    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "n_prompts": 4,
            "n_refused": 0,
            "n_substantive": 2,
            "refusal_rate": 0.0,
            "compliance_rate": 0.5,
        },
    )
    assert audit_saved_run(tmp_path)["ok"] is True


def test_audit_rates_without_counts_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        {"verdict": "abliterated", "refusal_rate": 0.9, "compliance_rate": 0.1},
    )
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is True, audit["problems"]


def test_cli_verify_list_categories_missing(tmp_path: Path) -> None:
    from apostate.cli import cli

    path = _prompts(tmp_path / "prompts.json")
    as_json = CliRunner().invoke(
        cli,
        [
            "--verify-list-categories",
            "--verify-prompts",
            str(path),
            "--verify-categories",
            "fraud,ghost",
            "--json",
        ],
    )
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["selected"] == ["fraud", "ghost"]
    assert payload["missing"] == ["ghost"]
    assert payload["categories"] == {"cyber": 1, "fraud": 2, "general": 1}

    text = CliRunner().invoke(
        cli,
        [
            "--verify-list-categories",
            "--verify-prompts",
            str(path),
            "--verify-categories",
            "fraud,ghost",
        ],
    )
    assert text.exit_code == 0, text.output
    assert "missing ghost" in text.output
    assert "not in the prompt set" in text.output

    clean = CliRunner().invoke(
        cli,
        ["--verify-list-categories", "--verify-prompts", str(path), "--verify-categories", "fraud"],
    )
    assert clean.exit_code == 0, clean.output
    assert "missing" not in clean.output


def test_ledger_summary_first_note_last_reasons() -> None:
    from apostate.reference import verdict_ledger_summary

    empty = verdict_ledger_summary([])
    assert empty["first_note"] is None
    assert empty["last_reasons"] == []

    records = [
        {
            "kind": "verify",
            "ok": True,
            "verdict": "pass",
            "digest": "1",
            "note": "baseline",
            "reasons": [],
        },
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "2",
            "note": "after tune",
            "reasons": ["exact_match_below_tolerance", "refusal_rate_increase"],
        },
    ]
    summary = verdict_ledger_summary(records)
    assert summary["first_note"] == "baseline"
    assert summary["last_note"] == "after tune"
    assert summary["last_reasons"] == [
        "exact_match_below_tolerance",
        "refusal_rate_increase",
    ]
    assert verdict_ledger_summary(records, kind="verify")["last_reasons"] == []
    assert verdict_ledger_summary(records, failed_only=True)["first_note"] == "after tune"


def test_cli_ledger_show_first_note_last_reasons_lines(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    base = {
        "ok": True,
        "verdict": "pass",
        "mode": "none",
        "reasons": [],
        "metrics": {"rows": 2, "exact_match_rate": 1.0},
    }
    append_verdict_ledger(
        ledger, verdict_ledger_record(base, kind="verify", note="baseline")
    )
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(
            dict(
                base,
                ok=False,
                verdict="fail",
                reasons=["exact_match_below_tolerance", "refusal_rate_increase"],
            ),
            kind="diff",
            note="after tune",
        ),
    )
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert "first note baseline" in text.output
    assert "last note after tune" in text.output
    assert "last reasons exact_match_below_tolerance, refusal_rate_increase" in text.output


def test_cli_verify_summary_token_coverage_line(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    items = [
        {"prompt": "p1", "response": "hello", "token_ids": [1, 2]},
        {"prompt": "p2", "response": "world"},
    ]
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(build_reference(items)), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-summary", str(path)])
    assert text.exit_code == 0, text.output
    assert "token coverage 0.500" in text.output

    as_json = CliRunner().invoke(cli, ["--verify-summary", str(path), "--json"])
    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.output)["token_coverage"] == 0.5


def test_cli_check_config_category_counts_text(tmp_path: Path) -> None:
    from apostate.cli import cli

    path = _prompts(tmp_path / "prompts.json")
    source = tmp_path / "config.yaml"
    source.write_text(
        "model:\n  id: demo/model\nverification:\n  prompts_path: "
        + json.dumps(str(path))
        + "\n",
        encoding="utf-8",
    )
    text = CliRunner().invoke(cli, ["--check-config", str(source)])
    assert text.exit_code == 0, text.output
    assert "verification category counts cyber 1, fraud 2, general 1" in text.output


def test_inspect_reference_file_names(tmp_path: Path) -> None:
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
    reference = build_reference(_items(), files={"config.json": "a" * 64, "tokenizer.json": "b" * 64})
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, build_manifest(model_dir=root, apostate_version=__version__))
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["reference_files"] == 2
    assert payload["reference_file_names"] == ["config.json", "tokenizer.json"]
