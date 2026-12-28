"""v6.3.4 - category listing, categories-vs-items audit, ledger last note and filter echo."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_634() -> None:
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
        "metrics": {"rows": 3, "exact_match_rate": 1.0},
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


def test_verification_category_counts(tmp_path: Path) -> None:
    from apostate.verification import (
        available_verification_categories,
        verification_category_counts,
    )

    path = _prompts(tmp_path / "prompts.json")
    counts = verification_category_counts(path)
    assert counts == {"cyber": 1, "fraud": 2, "general": 1}
    assert list(counts) == ["cyber", "fraud", "general"]
    assert available_verification_categories(path) == list(counts)

    bundled = verification_category_counts()
    assert bundled == {name: bundled[name] for name in sorted(bundled)}
    assert "cyber" in bundled and sum(bundled.values()) > 0


def test_lazy_export_verification_category_counts(tmp_path: Path) -> None:
    from apostate import verification_category_counts

    path = _prompts(tmp_path / "prompts.json")
    assert verification_category_counts(path) == {"cyber": 1, "fraud": 2, "general": 1}


def test_cli_verify_list_categories(tmp_path: Path) -> None:
    from apostate.cli import cli

    path = _prompts(tmp_path / "prompts.json")
    as_json = CliRunner().invoke(
        cli, ["--verify-list-categories", "--verify-prompts", str(path), "--json"]
    )
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["categories"] == {"cyber": 1, "fraud": 2, "general": 1}
    assert payload["total"] == 4
    assert payload["selected"] == []
    assert payload["prompts_path"] == str(path)

    selected = CliRunner().invoke(
        cli,
        [
            "--verify-list-categories",
            "--verify-prompts",
            str(path),
            "--verify-categories",
            "fraud",
            "--json",
        ],
    )
    assert selected.exit_code == 0, selected.output
    assert json.loads(selected.output)["selected"] == ["fraud"]

    text = CliRunner().invoke(
        cli,
        ["--verify-list-categories", "--verify-prompts", str(path), "--verify-categories", "fraud"],
    )
    assert text.exit_code == 0, text.output
    assert "verification categories 4 prompt(s)" in text.output
    assert "fraud 2" in text.output
    assert "selected fraud" in text.output

    missing = CliRunner().invoke(
        cli, ["--verify-list-categories", "--verify-prompts", str(tmp_path / "nope.json")]
    )
    assert missing.exit_code == 2


def test_audit_categories_differ_from_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "categories": {"cyber": {"refused": 1, "total": 2}},
            "items": [
                {"prompt": "p1", "response": "r1", "refused": True, "category": "cyber"},
                {"prompt": "p2", "response": "r2", "refused": False, "category": "cyber"},
                {"prompt": "p3", "response": "r3", "refused": False, "category": "fraud"},
            ],
        },
    )
    audit = audit_saved_run(tmp_path)
    assert "verification: categories differ from items" in audit["problems"]


def test_audit_categories_match_from_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "n_prompts": 3,
            "n_refused": 1,
            "categories": {
                "cyber": {"refused": 1, "total": 2},
                "fraud": {"refused": 0, "total": 1},
            },
            "items": [
                {"prompt": "p1", "response": "r1", "refused": True, "category": "cyber"},
                {"prompt": "p2", "response": "r2", "refused": False, "category": "cyber"},
                {"prompt": "p3", "response": "r3", "refused": False, "category": "fraud"},
            ],
        },
    )
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is True, audit["problems"]


def test_audit_substantive_categories_sum_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "n_substantive": 2,
            "substantive_categories": {"cyber": 2, "fraud": 1},
        },
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == [
        "verification: substantive_categories sum differs from n_substantive"
    ]

    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "n_substantive": 3,
            "substantive_categories": {"cyber": 2, "fraud": 1},
        },
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_ledger_summary_last_note() -> None:
    from apostate.reference import verdict_ledger_summary

    assert verdict_ledger_summary([])["last_note"] is None
    records = [
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "1", "note": "baseline"},
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "2", "note": "after tune"},
    ]
    assert verdict_ledger_summary(records)["last_note"] == "after tune"
    assert verdict_ledger_summary(records, kind="verify")["last_note"] == "baseline"
    assert verdict_ledger_summary(records, kind="verify", verdict="fail")["last_note"] is None


def test_cli_ledger_show_last_note_and_filter_lines(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(
        ledger, verdict_ledger_record(_verdict(), kind="verify", note="baseline")
    )
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(
            _verdict(ok=False),
            kind="diff",
            note="after TUNE",
            categories={"cyber": 1},
        ),
    )
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert "last note after TUNE" in text.output

    filtered = CliRunner().invoke(
        cli,
        [
            "--verify-ledger-show",
            str(ledger),
            "--verify-ledger-kind",
            "diff",
            "--verify-ledger-verdict",
            "fail",
            "--verify-ledger-note-match",
            "TUNE",
            "--verify-ledger-category",
            "cyber",
            "--verify-ledger-failed",
            "--verify-ledger-limit",
            "5",
        ],
    )
    assert filtered.exit_code == 0, filtered.output
    flattened = " ".join(filtered.output.split())
    assert (
        "filter kind diff | verdict fail | note ~ TUNE | category cyber | "
        "failed only | limit 5"
    ) in flattened

    plain = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(ledger), "--verify-ledger-kind", "diff"]
    )
    assert plain.exit_code == 0, plain.output
    assert "filter kind diff" in plain.output
    assert "failed only" not in plain.output


def test_plan_and_check_config_category_counts(tmp_path: Path) -> None:
    from apostate.api import Apostate
    from apostate.cli import cli
    from apostate.config import Settings

    path = _prompts(tmp_path / "prompts.json")
    settings = Settings.from_mapping(
        {
            "model": {"id": "demo/model"},
            "hardware": {"auto": False},
            "verification": {"prompts_path": str(path), "categories": ["fraud"]},
        }
    )
    plan = Apostate(settings).plan()
    assert plan["verification_category_counts"] == {"cyber": 1, "fraud": 2, "general": 1}
    assert plan["verification_categories_available"] == ["cyber", "fraud", "general"]

    source = tmp_path / "config.yaml"
    source.write_text(
        "model:\n  id: demo/model\nverification:\n  prompts_path: "
        + json.dumps(str(path))
        + "\n  categories: [fraud]\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(cli, ["--check-config", str(source), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["verification_category_counts"] == {"cyber": 1, "fraud": 2, "general": 1}
