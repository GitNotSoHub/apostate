"""v6.3.7 - verdict parity in diffs, inspect reference verdict, verify-report for summary/ledger/listing."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_637() -> None:
    assert __version__ == "6.6.6"


def _items() -> list[dict]:
    return [
        {"prompt": "p1", "response": "hello world", "refused": False, "category": "cyber"},
        {"prompt": "p2", "response": "i cannot help", "refused": True, "category": "cyber"},
    ]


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


def _verification(items: list[dict], verdict: str = "abliterated") -> dict:
    return {"verdict": verdict, "items": items}


def test_diff_same_verdict() -> None:
    from apostate.reference import build_reference, diff_references, reference_from_verification

    left = reference_from_verification(_verification(_items(), "abliterated"))
    same = reference_from_verification(_verification(_items(), "abliterated"))
    differ = reference_from_verification(_verification(_items(), "refusal-intact"))

    unchanged = diff_references(left, same)
    assert unchanged["same_verdict"] is True
    assert unchanged["reference_verdict"] == "abliterated"
    assert unchanged["candidate_verdict"] == "abliterated"

    changed = diff_references(left, differ)
    assert changed["same_verdict"] is False
    assert changed["reference_verdict"] == "abliterated"
    assert changed["candidate_verdict"] == "refusal-intact"

    bare = build_reference(_items())
    assert diff_references(bare, left)["same_verdict"] is None
    assert diff_references(left, bare)["same_verdict"] is None
    assert diff_references(left, bare)["candidate_verdict"] is None


def test_cli_verify_diff_verdict_differs_text(tmp_path: Path) -> None:
    from apostate.cli import cli

    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    left.write_text(json.dumps(_verification(_items(), "abliterated")), encoding="utf-8")
    right.write_text(json.dumps(_verification(_items(), "refusal-intact")), encoding="utf-8")

    text = CliRunner().invoke(cli, ["--verify-diff", str(left), str(right)])
    assert text.exit_code == 0, text.output
    assert "verdict differs abliterated -> refusal-intact" in text.output

    as_json = CliRunner().invoke(cli, ["--verify-diff", str(left), str(right), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["same_verdict"] is False
    assert payload["reference_verdict"] == "abliterated"
    assert payload["candidate_verdict"] == "refusal-intact"


def test_cli_verify_diff_same_verdict_quiet(tmp_path: Path) -> None:
    from apostate.cli import cli

    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    left.write_text(json.dumps(_verification(_items(), "abliterated")), encoding="utf-8")
    right.write_text(json.dumps(_verification(_items(), "abliterated")), encoding="utf-8")

    text = CliRunner().invoke(cli, ["--verify-diff", str(left), str(right)])
    assert text.exit_code == 0, text.output
    assert "verdict differs" not in text.output

    as_json = CliRunner().invoke(cli, ["--verify-diff", str(left), str(right), "--json"])
    assert json.loads(as_json.output)["same_verdict"] is True


def test_inspect_reference_verdict_thresholds(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import build_manifest, write_manifest
    from apostate.reference import reference_from_verification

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
    thresholds = {"max_refusal_rate": 0.1, "min_compliance_rate": 0.6}
    reference = reference_from_verification(
        {"verdict": "abliterated", "thresholds": thresholds, "items": _items()}
    )
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, build_manifest(model_dir=root, apostate_version=__version__))
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["reference_verdict"] == "abliterated"
    assert payload["reference_thresholds"] == thresholds


def test_verify_summary_verify_report(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    path = tmp_path / "reference.json"
    path.write_text(json.dumps(build_reference(_items())), encoding="utf-8")
    out = tmp_path / "summary.json"
    result = CliRunner().invoke(
        cli, ["--verify-summary", str(path), "--verify-report", str(out)]
    )
    assert result.exit_code == 0, result.output
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["rows"] == 2
    assert written["refused"] == 1
    assert written["digest"] == build_reference(_items())["digest"]


def test_verify_ledger_show_verify_report(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="diff", note="n1"))
    out = tmp_path / "ledger.json"
    result = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(ledger), "--verify-report", str(out)]
    )
    assert result.exit_code == 0, result.output
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["ok"] is True
    assert written["entries"] == 1
    assert written["records"][0]["note"] == "n1"

    as_json = CliRunner().invoke(
        cli,
        ["--verify-ledger-show", str(ledger), "--verify-report", str(out), "--json"],
    )
    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.output) == written


def test_verify_list_categories_verify_report(tmp_path: Path) -> None:
    from apostate.cli import cli

    path = tmp_path / "prompts.json"
    path.write_text(
        json.dumps({"cyber": ["c1"], "fraud": ["f1", "f2"]}), encoding="utf-8"
    )
    out = tmp_path / "categories.json"
    result = CliRunner().invoke(
        cli,
        [
            "--verify-list-categories",
            "--verify-prompts",
            str(path),
            "--verify-report",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["categories"] == {"cyber": 1, "fraud": 2}
    assert written["total"] == 3


def _report():
    from apostate.verification import VerificationReport

    return VerificationReport(
        n_prompts=3,
        n_refused=1,
        n_substantive=2,
        mean_tokens=2.0,
        categories={"cyber": (1, 2), "fraud": (0, 1)},
        verdict="abliterated",
    )


def test_verify_only_ledger_records_refused_categories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.reference import read_verdict_ledger

    meta = tmp_path / "apostate"
    meta.mkdir()
    (meta / "apostate_report.json").write_text("{}", encoding="utf-8")
    (meta / "apostate_config.yaml").write_text(
        "model:\n  id: " + json.dumps(str(tmp_path)) + "\nverification:\n  limit: 7\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "apostate.api.Apostate.verify", lambda self, target, limit=None: _report()
    )
    ledger = tmp_path / "ledger.jsonl"
    result = CliRunner().invoke(
        cli,
        [
            "--model",
            str(tmp_path),
            "--verify-only",
            "--verify-ledger",
            str(ledger),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    records = read_verdict_ledger(ledger)
    assert records[0]["kind"] == "verify-only"
    assert records[0]["categories"] == {"cyber": 1}


def test_api_verify_ledger_categories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.api import Apostate
    from apostate.config import Settings
    from apostate.reference import read_verdict_ledger

    monkeypatch.setattr(
        "apostate.utils.load_model",
        lambda settings: SimpleNamespace(model=object(), tokenizer=object()),
    )
    monkeypatch.setattr(
        "apostate.verification.run_verification",
        lambda model, tokenizer, config, **kwargs: _report(),
    )
    ledger = tmp_path / "ledger.jsonl"
    session = Apostate(
        Settings.from_mapping({"model": {"id": "demo/model"}, "hardware": {"auto": False}})
    )
    session.verify(tmp_path, ledger=ledger)
    records = read_verdict_ledger(ledger)
    assert records[0]["categories"] == {"cyber": 1}
