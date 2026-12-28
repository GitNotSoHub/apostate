"""v6.6.5 - ledger max_rows filter, worst-case exact/prefix/token coverage, CLI lines."""

from __future__ import annotations

import json
from pathlib import Path

from apostate import __version__
from click.testing import CliRunner


def test_version_is_665() -> None:
    assert __version__ == "6.6.6"


def test_ledger_summary_max_rows_filter() -> None:
    from apostate.reference import verdict_ledger_summary

    records = [
        {"kind": "diff", "ok": True, "verdict": "pass", "digest": "1", "metrics": {"rows": 4}},
        {"kind": "diff", "ok": True, "verdict": "pass", "digest": "2", "metrics": {"rows": 2}},
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "3"},
    ]
    assert verdict_ledger_summary(records, max_rows=3)["entries"] == 1
    assert verdict_ledger_summary(records, max_rows=4)["entries"] == 2
    assert verdict_ledger_summary(records, max_rows=1)["entries"] == 0
    assert verdict_ledger_summary(records, min_rows=2, max_rows=4)["entries"] == 2
    assert verdict_ledger_summary(records, min_rows=3, max_rows=3)["entries"] == 0
    assert verdict_ledger_summary([], max_rows=1)["entries"] == 0


def test_ledger_summary_worst_case_match_rates() -> None:
    from apostate.reference import verdict_ledger_summary

    empty = verdict_ledger_summary([])
    assert empty["min_exact_match_rate"] is None
    assert empty["min_prefix_agreement"] is None
    assert empty["max_token_coverage"] is None
    assert empty["min_token_coverage"] is None
    records = [
        {
            "kind": "diff",
            "ok": True,
            "verdict": "pass",
            "digest": "1",
            "metrics": {
                "exact_match_rate": 1.0,
                "prefix_agreement": 1.0,
                "token_coverage": 1.0,
            },
        },
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "2",
            "metrics": {
                "exact_match_rate": 0.5,
                "prefix_agreement": 0.6,
                "token_coverage": 0.25,
            },
        },
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "3", "metrics": {}},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["min_exact_match_rate"] == 0.5
    assert summary["min_prefix_agreement"] == 0.6
    assert summary["max_token_coverage"] == 1.0
    assert summary["min_token_coverage"] == 0.25
    passed = verdict_ledger_summary(records, passed_only=True)
    assert passed["min_exact_match_rate"] == 1.0
    assert passed["min_prefix_agreement"] == 1.0


def test_cli_ledger_show_max_rows_filter(tmp_path: Path) -> None:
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
        ledger, verdict_ledger_record(dict(base, metrics={"rows": 4}), kind="diff")
    )
    append_verdict_ledger(
        ledger, verdict_ledger_record(dict(base, metrics={"rows": 2}), kind="diff")
    )
    text = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(ledger), "--verify-ledger-max-rows", "3"]
    )
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "filter max rows 3" in output
    assert "verdict ledger 1 entries" in output

    as_json = CliRunner().invoke(
        cli,
        ["--verify-ledger-show", str(ledger), "--verify-ledger-max-rows", "3", "--json"],
    )
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["max_rows"] == 3
    assert payload["entries"] == 1


def test_cli_ledger_show_worst_case_match_lines(tmp_path: Path) -> None:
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
                metrics={
                    "rows": 2,
                    "exact_match_rate": 1.0,
                    "prefix_agreement": 1.0,
                    "token_coverage": 1.0,
                },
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
                metrics={
                    "rows": 2,
                    "exact_match_rate": 0.5,
                    "prefix_agreement": 0.6,
                    "token_coverage": 0.25,
                },
            ),
            kind="diff",
        ),
    )
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "min exact match rate 0.500" in output
    assert "min prefix agreement 0.600" in output
    assert "max token coverage 1.000" in output
    assert "min token coverage 0.250" in output

    as_json = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["min_exact_match_rate"] == 0.5
    assert payload["min_prefix_agreement"] == 0.6
    assert payload["max_token_coverage"] == 1.0
    assert payload["min_token_coverage"] == 0.25
