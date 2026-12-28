"""v6.5.7 - first token mismatch, ledger refusal-mismatch filter, first mismatches + row totals."""

from __future__ import annotations

import json
from pathlib import Path

from apostate import __version__
from click.testing import CliRunner


def test_version_is_657() -> None:
    assert __version__ == "6.6.6"


def _token_rows(token_ids: list[list[int]]) -> list[dict]:
    return [
        {
            "prompt": f"p{index + 1}",
            "response": f"r{index + 1}",
            "category": "cyber" if index == 0 else "fraud",
            "refused": False,
            "token_ids": list(token_ids[index]),
        }
        for index in range(len(token_ids))
    ]


def test_compare_reference_first_token_mismatch() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_token_rows([[1, 2, 3], [4, 5]]))
    same = compare_reference(reference, _token_rows([[1, 2, 3], [4, 5]]))
    assert same["first_token_mismatch"] is None

    verdict = compare_reference(reference, _token_rows([[1, 9, 3], [4, 5]]))
    assert verdict["first_token_mismatch"] == {
        "index": 0,
        "prompt": "p1",
        "token_divergence": 1,
        "category": "cyber",
    }
    assert compare_reference(None, _token_rows([[1]]))["first_token_mismatch"] is None


def test_cli_verify_diff_first_token_line(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    left = build_reference(_token_rows([[1, 2, 3], [4, 5]]))
    right = build_reference(_token_rows([[1, 9, 3], [4, 5]]))
    left_path = tmp_path / "left.json"
    right_path = tmp_path / "right.json"
    left_path.write_text(json.dumps(left), encoding="utf-8")
    right_path.write_text(json.dumps(right), encoding="utf-8")

    text = CliRunner().invoke(cli, ["--verify-diff", str(left_path), str(right_path)])
    assert text.exit_code == 0, text.output
    assert "first token mismatch row 0 diverges at token 1 in cyber" in " ".join(
        text.output.split()
    )

    as_json = CliRunner().invoke(
        cli, ["--verify-diff", str(left_path), str(right_path), "--json"]
    )
    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.output)["first_token_mismatch"] == {
        "index": 0,
        "prompt": "p1",
        "token_divergence": 1,
        "category": "cyber",
    }


def test_ledger_summary_refusal_mismatch_filter() -> None:
    from apostate.reference import verdict_ledger_summary

    records = [
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "1", "refusal_mismatches": [0]},
        {"kind": "diff", "ok": True, "verdict": "pass", "digest": "2", "refusal_mismatches": []},
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "3"},
    ]
    assert verdict_ledger_summary(records, refusal_mismatch=True)["entries"] == 1
    assert verdict_ledger_summary(records, refusal_mismatch=True)["failed"] == 1
    assert verdict_ledger_summary(records, refusal_mismatch=False)["entries"] == 3
    assert verdict_ledger_summary([], refusal_mismatch=True)["entries"] == 0


def test_cli_ledger_show_refusal_mismatch_filter(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    base = {
        "ok": False,
        "verdict": "fail",
        "mode": "none",
        "reasons": [],
        "metrics": {"rows": 3, "exact_match_rate": 1.0},
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }
    append_verdict_ledger(
        ledger,
        verdict_ledger_record(dict(base, refusal_mismatches=[0, 1], ok=True, verdict="pass"), kind="diff"),
    )
    append_verdict_ledger(ledger, verdict_ledger_record(base, kind="diff"))
    text = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(ledger), "--verify-ledger-refusal-mismatch"]
    )
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "filter refusal mismatch" in output
    assert "verdict ledger 1 entries" in output
    assert "first refusal mismatches 0, 1" in output
    assert "total rows 3" in output

    as_json = CliRunner().invoke(
        cli,
        [
            "--verify-ledger-show",
            str(ledger),
            "--verify-ledger-refusal-mismatch",
            "--json",
        ],
    )
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["refusal_mismatch"] is True
    assert payload["entries"] == 1
    assert payload["first_refusal_mismatches"] == [0, 1]
    assert payload["total_rows"] == 3


def test_ledger_summary_first_refusal_mismatches_and_totals() -> None:
    from apostate.reference import verdict_ledger_summary

    empty = verdict_ledger_summary([])
    assert empty["first_refusal_mismatches"] == []
    assert empty["total_rows"] == 0
    assert empty["total_token_rows"] == 0
    records = [
        {
            "kind": "diff",
            "ok": False,
            "verdict": "fail",
            "digest": "1",
            "refusal_mismatches": [0, 1],
            "metrics": {"rows": 4, "token_rows": 2},
        },
        {
            "kind": "diff",
            "ok": True,
            "verdict": "pass",
            "digest": "2",
            "metrics": {"rows": 2, "token_rows": 1, "refusal_mismatches": 9},
        },
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "3"},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["first_refusal_mismatches"] == [0, 1]
    assert summary["total_rows"] == 6
    assert summary["total_token_rows"] == 3
    assert verdict_ledger_summary(records, kind="verify")["first_refusal_mismatches"] == []


def test_cli_ledger_show_totals_lines(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    base = {
        "ok": True,
        "verdict": "pass",
        "mode": "none",
        "reasons": [],
        "metrics": {"rows": 4, "token_rows": 2},
        "reference_digest": "a" * 64,
        "candidate_digest": "b" * 64,
    }
    append_verdict_ledger(ledger, verdict_ledger_record(base, kind="diff"))
    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    output = " ".join(text.output.split())
    assert "total rows 4" in output
    assert "total token rows 2" in output
    assert "first refusal mismatches" not in output

    as_json = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["total_rows"] == 4
    assert payload["total_token_rows"] == 2
    assert payload["first_refusal_mismatches"] == []
