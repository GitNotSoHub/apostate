"""v6.6.4 - ledger min_rows filter + max refusal rates, reference token bounds, CLI/inspect lines."""

from __future__ import annotations

import json
from pathlib import Path

from apostate import __version__
from click.testing import CliRunner


def test_version_is_664() -> None:
    assert __version__ == "6.6.6"


def test_summarise_reference_token_bounds() -> None:
    from apostate.reference import build_reference, summarise_reference

    items = [
        {"prompt": "p1", "response": "r1", "category": "cyber", "token_ids": [1, 2, 3]},
        {"prompt": "p2", "response": "r2", "category": "cyber", "token_ids": [4, 5]},
    ]
    summary = summarise_reference(build_reference(items))
    assert summary["max_tokens"] == 3
    assert summary["min_tokens"] == 2

    no_ids = summarise_reference(
        build_reference([{"prompt": "p1", "response": "r1", "category": "cyber"}])
    )
    assert no_ids["max_tokens"] == 0
    assert no_ids["min_tokens"] == 0

    empty = summarise_reference({})
    assert empty["max_tokens"] == 0
    assert empty["min_tokens"] == 0


def test_ledger_summary_min_rows_filter() -> None:
    from apostate.reference import verdict_ledger_summary

    records = [
        {"kind": "diff", "ok": True, "verdict": "pass", "digest": "1", "metrics": {"rows": 4}},
        {"kind": "diff", "ok": True, "verdict": "pass", "digest": "2", "metrics": {"rows": 2}},
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "3"},
    ]
    assert verdict_ledger_summary(records, min_rows=3)["entries"] == 1
    assert verdict_ledger_summary(records, min_rows=2)["entries"] == 2
    assert verdict_ledger_summary(records, min_rows=5)["entries"] == 0
    assert verdict_ledger_summary(records, min_rows=0)["entries"] == 2
    assert verdict_ledger_summary([], min_rows=1)["entries"] == 0


def test_ledger_summary_max_refusal_rates() -> None:
    from apostate.reference import verdict_ledger_summary

    assert verdict_ledger_summary([])["max_refusal_rate"] is None
    assert verdict_ledger_summary([])["max_refusal_rate_increase"] is None
    records = [
        {
            "kind": "diff",
            "ok": True,
            "verdict": "pass",
            "digest": "1",
            "metrics": {"refusal_rate": 0.0, "refusal_rate_increase": 0.1},
        },
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "2",
            "metrics": {"refusal_rate": 0.5, "refusal_rate_increase": 0.4},
        },
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "3", "metrics": {}},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["max_refusal_rate"] == 0.5
    assert summary["max_refusal_rate_increase"] == 0.4
    passed = verdict_ledger_summary(records, passed_only=True)
    assert passed["max_refusal_rate"] == 0.0
    assert passed["max_refusal_rate_increase"] == 0.1


def test_cli_ledger_show_min_rows_filter(tmp_path: Path) -> None:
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
        cli, ["--verify-ledger-show", str(ledger), "--verify-ledger-min-rows", "3"]
    )
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "filter min rows 3" in output
    assert "verdict ledger 1 entries" in output

    as_json = CliRunner().invoke(
        cli,
        ["--verify-ledger-show", str(ledger), "--verify-ledger-min-rows", "3", "--json"],
    )
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["min_rows"] == 3
    assert payload["entries"] == 1


def test_cli_ledger_show_max_refusal_lines(tmp_path: Path) -> None:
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
                metrics={"rows": 2, "refusal_rate": 0.0, "refusal_rate_increase": 0.1},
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
                metrics={"rows": 2, "refusal_rate": 0.5, "refusal_rate_increase": 0.4},
            ),
            kind="diff",
        ),
    )
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "max refusal rate 0.500" in output
    assert "max refusal rate increase 0.400" in output

    as_json = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["max_refusal_rate"] == 0.5
    assert payload["max_refusal_rate_increase"] == 0.4


def test_cli_verify_summary_token_bounds_lines(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference = build_reference(
        [
            {"prompt": "p1", "response": "r1", "category": "cyber", "token_ids": [1, 2, 3]},
            {"prompt": "p2", "response": "r2", "category": "cyber", "token_ids": [4, 5]},
        ]
    )
    target = tmp_path / "reference.json"
    target.write_text(json.dumps(reference), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-summary", str(target)])
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "max tokens 3" in output
    assert "min tokens 2" in output

    as_json = CliRunner().invoke(cli, ["--verify-summary", str(target), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["max_tokens"] == 3
    assert payload["min_tokens"] == 2


def test_inspect_reference_token_bounds(tmp_path: Path) -> None:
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
            {"prompt": "p1", "response": "r1", "category": "cyber", "token_ids": [1, 2, 3]},
            {"prompt": "p2", "response": "r2", "category": "cyber", "token_ids": [4, 5]},
        ]
    )
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["reference_max_tokens"] == 3
    assert payload["reference_min_tokens"] == 2
