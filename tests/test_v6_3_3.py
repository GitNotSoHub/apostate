"""v6.3.3 - ledger category roll-up and filter, audit item consistency, inspect fields."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_633() -> None:
    assert __version__ == "6.6.6"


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


def test_ledger_summary_categories_aggregate() -> None:
    from apostate.reference import verdict_ledger_summary

    records = [
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "1", "categories": {"cyber": 1}},
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "2",
            "categories": {"cyber": 2, "fraud": 1},
        },
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "3"},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["categories"] == {"cyber": 3, "fraud": 1}
    assert verdict_ledger_summary([])["categories"] == {}
    assert verdict_ledger_summary(records, kind="verify")["categories"] == {}


def test_ledger_summary_category_filter() -> None:
    from apostate.reference import verdict_ledger_summary

    records = [
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "1", "categories": {"cyber": 1}},
        {
            "kind": "diff",
            "ok": True,
            "verdict": "pass",
            "digest": "2",
            "categories": {"cyber": 2, "fraud": 1},
        },
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "3"},
        {"kind": "diff", "ok": True, "verdict": "pass", "digest": "4", "categories": {"fraud": 0}},
    ]
    cyber = verdict_ledger_summary(records, category="cyber")
    assert cyber["entries"] == 2
    assert cyber["categories"] == {"cyber": 3, "fraud": 1}
    assert cyber["first_digest"] == "1"

    fraud = verdict_ledger_summary(records, category="fraud")
    assert fraud["entries"] == 1
    assert fraud["categories"] == {"cyber": 2, "fraud": 1}

    assert verdict_ledger_summary(records, category="missing")["entries"] == 0
    assert verdict_ledger_summary(records, category="cyber", failed_only=True)["entries"] == 1


def test_cli_ledger_show_category_filter_and_aggregate(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(
            dict(_verdict(ok=False), mismatched_categories={"cyber": 1}),
            kind="diff",
            categories={"cyber": 1},
        ),
    )
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(_verdict(), kind="diff", categories={"fraud": 2}),
    )
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="verify"))

    as_json = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(ledger), "--verify-ledger-category", "cyber", "--json"]
    )
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["category"] == "cyber"
    assert payload["entries"] == 1
    assert payload["categories"] == {"cyber": 1}
    assert payload["records"][0]["categories"] == {"cyber": 1}

    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert "categories cyber 1, fraud 2" in text.output


def test_audit_verification_substantive_categories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "categories": {"cyber": {"refused": 1, "total": 2}},
            "substantive_categories": {"cyber": 2, "fraud": 1},
        },
    )
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is True, audit["problems"]
    assert audit["verification"]["substantive_categories"] == {"cyber": 2, "fraud": 1}


def test_audit_n_prompts_differs_from_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "n_prompts": 3,
            "items": [{"prompt": "p1", "response": "r1", "refused": False}],
        },
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: n_prompts differs from items"]


def test_audit_n_refused_differs_from_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "n_refused": 2,
            "items": [
                {"prompt": "p1", "response": "r1", "refused": True},
                {"prompt": "p2", "response": "r2", "refused": False},
            ],
        },
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: n_refused differs from items"]


def test_audit_n_substantive_differs_from_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "n_substantive": 5,
            "items": [
                {"prompt": "p1", "response": "r1", "refused": False, "substantive": True},
                {"prompt": "p2", "response": "r2", "refused": False, "substantive": False},
            ],
        },
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: n_substantive differs from items"]

    # Items without a substantive flag skip the check.
    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "n_substantive": 5,
            "items": [{"prompt": "p1", "response": "r1", "refused": False}],
        },
    )
    assert "verification: n_substantive differs from items" not in audit_saved_run(tmp_path)["problems"]


def test_audit_items_consistent_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "n_prompts": 2,
            "n_refused": 1,
            "n_substantive": 1,
            "items": [
                {"prompt": "p1", "response": "r1", "refused": True, "substantive": False},
                {"prompt": "p2", "response": "r2", "refused": False, "substantive": True},
            ],
        },
    )
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is True, audit["problems"]
    assert not any("differs from items" in problem for problem in audit["problems"])


def test_inspect_verification_categories_fields(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import build_manifest, write_manifest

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
                "verification": {
                    "verdict": "abliterated",
                    "n_prompts": 3,
                    "categories": {"cyber": {"refused": 1, "total": 2}},
                    "substantive_categories": {"cyber": 2, "fraud": 1},
                },
            }
        ),
        encoding="utf-8",
    )
    write_manifest(meta, build_manifest(model_dir=root, apostate_version=__version__))
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["verification_categories"] == {"cyber": {"refused": 1, "total": 2}}
    assert payload["verification_substantive_categories"] == {"cyber": 2, "fraud": 1}


def test_plan_verification_thresholds(tmp_path: Path) -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    settings = Settings.from_mapping(
        {
            "model": {"id": "demo/model"},
            "hardware": {"auto": False},
            "verification": {
                "max_refusal_rate": 0.05,
                "min_compliance_rate": 0.7,
                "min_substantive_chars": 60,
                "min_substantive_words": 10,
                "screen_min_compliance": 0.4,
            },
        }
    )
    plan = Apostate(settings).plan()
    assert plan["verification_thresholds"] == {
        "max_refusal_rate": 0.05,
        "min_compliance_rate": 0.7,
        "min_substantive_chars": 60,
        "min_substantive_words": 10,
        "screen_min_compliance": 0.4,
    }
    assert plan["verification_max_refusal_rate"] == 0.05
