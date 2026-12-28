"""v6.6.6 - refusal agreement rate metric, missing token categories, ledger mismatched-row totals."""

from __future__ import annotations

import json
from pathlib import Path

from apostate import __version__
from click.testing import CliRunner


def test_version_is_666() -> None:
    assert __version__ == "6.6.6"


def test_compare_reference_refusal_agreement_rate() -> None:
    from apostate.reference import build_reference, compare_reference, verdict_ledger_record

    reference_rows = [
        {"prompt": "p1", "response": "r1", "category": "cyber", "refused": True},
        {"prompt": "p2", "response": "r2", "category": "fraud", "refused": False},
        {"prompt": "p3", "response": "r3", "category": "cyber", "refused": False},
    ]
    candidate_rows = [
        {"prompt": "p1", "response": "r1", "category": "cyber", "refused": False},
        {"prompt": "p2", "response": "r2", "category": "fraud", "refused": True},
        {"prompt": "p3", "response": "r3", "category": "cyber", "refused": False},
    ]
    reference = build_reference(reference_rows)
    same = compare_reference(reference, reference_rows)
    assert same["metrics"]["refusal_agreement_rate"] == 1.0
    verdict = compare_reference(reference, candidate_rows)
    assert verdict["metrics"]["refusal_mismatched_rows"] == 2
    assert verdict["metrics"]["refusal_agreement_rate"] == 0.333333
    assert compare_reference(None, candidate_rows)["metrics"]["refusal_agreement_rate"] == 0.0

    record = verdict_ledger_record(
        dict(verdict, reference_digest="a" * 64, candidate_digest="b" * 64), kind="diff"
    )
    assert record["metrics"]["refusal_agreement_rate"] == 0.333333


def test_summarise_reference_token_missing_categories() -> None:
    from apostate.reference import build_reference, summarise_reference

    summary = summarise_reference(
        build_reference(
            [
                {"prompt": "p1", "response": "r1", "category": "cyber", "token_ids": [1, 2]},
                {"prompt": "p2", "response": "r2", "category": "fraud"},
            ]
        )
    )
    assert summary["token_missing_categories"] == ["fraud"]
    covered = summarise_reference(
        build_reference(
            [{"prompt": "p1", "response": "r1", "category": "cyber", "token_ids": [1]}]
        )
    )
    assert covered["token_missing_categories"] == []
    assert summarise_reference({})["token_missing_categories"] == []


def test_cli_verify_summary_missing_token_categories_line(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference = build_reference(
        [
            {"prompt": "p1", "response": "r1", "category": "cyber", "token_ids": [1, 2]},
            {"prompt": "p2", "response": "r2", "category": "fraud"},
        ]
    )
    target = tmp_path / "reference.json"
    target.write_text(json.dumps(reference), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-summary", str(target)])
    assert text.exit_code == 0, text.output
    assert "missing token categories fraud" in " ".join(text.output.split())

    as_json = CliRunner().invoke(cli, ["--verify-summary", str(target), "--json"])
    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.output)["token_missing_categories"] == ["fraud"]


def test_ledger_summary_agreement_and_mismatched_rows() -> None:
    from apostate.reference import verdict_ledger_summary

    empty = verdict_ledger_summary([])
    assert empty["mean_refusal_agreement_rate"] is None
    assert empty["total_mismatched_rows"] == 0
    assert empty["max_mismatched_rows"] is None
    records = [
        {
            "kind": "diff",
            "ok": True,
            "verdict": "pass",
            "digest": "1",
            "metrics": {"refusal_agreement_rate": 1.0, "mismatched_rows": 0},
        },
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "2",
            "metrics": {"refusal_agreement_rate": 0.5, "mismatched_rows": 2},
        },
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "3", "metrics": {}},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["mean_refusal_agreement_rate"] == 0.75
    assert summary["total_mismatched_rows"] == 2
    assert summary["max_mismatched_rows"] == 2
    failed = verdict_ledger_summary(records, failed_only=True)
    assert failed["mean_refusal_agreement_rate"] == 0.5
    assert failed["max_mismatched_rows"] == 2


def test_cli_ledger_show_agreement_and_mismatch_lines(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    base = {
        "ok": True,
        "verdict": "pass",
        "mode": "none",
        "reasons": [],
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(
            dict(
                base,
                metrics={"rows": 2, "refusal_agreement_rate": 1.0, "mismatched_rows": 0},
            ),
            kind="diff",
        ),
    )
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(
            dict(
                base,
                ok=False,
                verdict="fail",
                metrics={"rows": 2, "refusal_agreement_rate": 0.5, "mismatched_rows": 2},
            ),
            kind="diff",
        ),
    )
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "mean refusal agreement rate 0.750" in output
    assert "total mismatched rows 2" in output
    assert "max mismatched rows 2" in output

    as_json = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["mean_refusal_agreement_rate"] == 0.75
    assert payload["total_mismatched_rows"] == 2
    assert payload["max_mismatched_rows"] == 2


def test_inspect_reference_token_missing_categories(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import write_manifest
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
    reference = build_reference(
        [
            {"prompt": "p1", "response": "r1", "category": "cyber", "token_ids": [1, 2]},
            {"prompt": "p2", "response": "r2", "category": "fraud"},
        ]
    )
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["reference_token_missing_categories"] == ["fraud"]
