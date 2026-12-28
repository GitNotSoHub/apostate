"""v6.3.9 - passed-only ledger filter, pass rate, reference verdict/threshold audit, verify-only ref fields."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_639() -> None:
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


def _run(
    tmp_path: Path,
    verification: dict | None = None,
    reference: dict | None = None,
    report: dict | None = None,
) -> Path:
    from apostate.manifest import write_manifest

    meta = tmp_path / "apostate"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "apostate_report.json").write_text(
        json.dumps(
            report
            or {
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
    if reference is not None:
        (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    return meta


def test_ledger_summary_passed_only_and_pass_rate() -> None:
    from apostate.reference import verdict_ledger_summary

    records = [
        {"kind": "verify", "ok": True, "verdict": "pass", "digest": "1"},
        {"kind": "diff", "ok": False, "verdict": "fail", "digest": "2"},
        {"kind": "diff", "ok": True, "verdict": "pass", "digest": "3"},
    ]
    summary = verdict_ledger_summary(records)
    assert summary["passed"] == 2
    assert summary["failed"] == 1
    assert summary["pass_rate"] == round(2 / 3, 6)

    passed = verdict_ledger_summary(records, passed_only=True)
    assert passed["entries"] == 2
    assert passed["passed"] == 2
    assert passed["failed"] == 0
    assert passed["pass_rate"] == 1.0
    assert passed["first_digest"] == "1"

    both = verdict_ledger_summary(records, passed_only=True, failed_only=True)
    assert both["entries"] == 0
    assert both["pass_rate"] == 0.0
    assert verdict_ledger_summary([])["pass_rate"] == 0.0


def test_cli_ledger_show_passed_flag_and_pass_rate(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import append_verdict_ledger, verdict_ledger_record

    ledger = tmp_path / "ledger.jsonl"
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(), kind="verify"))
    append_verdict_ledger(ledger, verdict_ledger_record(_verdict(ok=False), kind="diff"))

    as_json = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(ledger), "--verify-ledger-passed", "--json"]
    )
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["passed_only"] is True
    assert payload["entries"] == 1
    assert payload["pass_rate"] == 1.0
    assert payload["records"][0]["kind"] == "verify"

    text = CliRunner().invoke(cli, ["--verify-ledger-show", str(ledger)])
    assert text.exit_code == 0, text.output
    assert "pass rate 0.500" in text.output

    filtered = CliRunner().invoke(
        cli, ["--verify-ledger-show", str(ledger), "--verify-ledger-passed"]
    )
    assert filtered.exit_code == 0, filtered.output
    assert "passed only" in " ".join(filtered.output.split())


def test_audit_reference_verdict_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import reference_from_verification
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    block = {"id": "apostate-verify-v1", "count": 1, "sha256": "9" * 64}
    items = [{"prompt": "p", "response": "r", "refused": False, "category": "cyber"}]
    reference = reference_from_verification(
        {"verdict": "abliterated", "prompt_set": block, "items": items}
    )
    _run(tmp_path, {"verdict": "refusal-intact", "prompt_set": block, "items": items}, reference)
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["reference: verdict differs from verification.json"]

    _run(tmp_path, {"verdict": "abliterated", "prompt_set": block, "items": items}, reference)
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_audit_reference_thresholds_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import reference_from_verification
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    block = {"id": "apostate-verify-v1", "count": 1, "sha256": "9" * 64}
    items = [{"prompt": "p", "response": "r", "refused": False, "category": "cyber"}]
    reference = reference_from_verification(
        {
            "verdict": "abliterated",
            "thresholds": {"max_refusal_rate": 0.1},
            "prompt_set": block,
            "items": items,
        }
    )
    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "thresholds": {"max_refusal_rate": 0.2},
            "prompt_set": block,
            "items": items,
        },
        reference,
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["reference: thresholds differ from verification.json"]

    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "thresholds": {"max_refusal_rate": 0.1},
            "prompt_set": block,
            "items": items,
        },
        reference,
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_audit_substantive_categories_differ_from_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    items = [
        {"prompt": "p1", "response": "r1", "refused": False, "category": "cyber", "substantive": True},
        {"prompt": "p2", "response": "r2", "refused": False, "category": "cyber", "substantive": False},
    ]
    _run(
        tmp_path,
        {
            "verdict": "abliterated",
            "substantive_categories": {"cyber": 1, "fraud": 1},
            "items": items,
        },
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: substantive_categories differ from items"]

    _run(
        tmp_path,
        {"verdict": "abliterated", "substantive_categories": {"cyber": 1}, "items": items},
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_verify_only_reference_carries_verdict_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.verification import VerificationReport

    meta = tmp_path / "apostate"
    meta.mkdir()
    (meta / "apostate_report.json").write_text("{}", encoding="utf-8")
    (meta / "apostate_config.yaml").write_text(
        "model:\n  id: " + json.dumps(str(tmp_path)) + "\nverification:\n  limit: 7\n",
        encoding="utf-8",
    )
    thresholds = {"max_refusal_rate": 0.1, "min_compliance_rate": 0.6}
    report = VerificationReport(
        n_prompts=1,
        n_refused=0,
        n_substantive=1,
        mean_tokens=2.0,
        categories={"general": (0, 1)},
        verdict="abliterated",
        thresholds=thresholds,
    )
    monkeypatch.setattr(
        "apostate.api.Apostate.verify", lambda self, target, limit=None: report
    )
    result = CliRunner().invoke(cli, ["--model", str(tmp_path), "--verify-only", "--json"])
    assert result.exit_code == 0, result.output
    stored = json.loads((meta / "verification_reference.json").read_text(encoding="utf-8"))
    assert stored["verdict"] == "abliterated"
    assert stored["thresholds"] == thresholds
    assert stored["digest"]

    inspected = CliRunner().invoke(cli, ["--inspect", str(tmp_path), "--json"])
    assert inspected.exit_code == 0, inspected.output
    payload = json.loads(inspected.output)
    assert payload["reference_verdict"] == "abliterated"
    assert payload["reference_thresholds"] == thresholds


def test_verify_summary_prompt_set_category_note(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import reference_from_verification

    block = {
        "id": "apostate-verify-v1",
        "count": 2,
        "sha256": "9" * 64,
        "categories": {"cyber": 1, "fraud": 1},
    }
    doc = reference_from_verification({"verdict": "abliterated", "prompt_set": block, "items": _items()})
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-summary", str(path)])
    assert text.exit_code == 0, text.output
    assert "prompt set apostate-verify-v1 | 2 prompts | 2 categories |" in text.output

    plain = reference_from_verification({"prompt_set": {"id": "x", "count": 2, "sha256": "8" * 64}, "items": _items()})
    path2 = tmp_path / "plain.json"
    path2.write_text(json.dumps(plain), encoding="utf-8")
    text2 = CliRunner().invoke(cli, ["--verify-summary", str(path2)])
    assert text2.exit_code == 0, text2.output
    assert "categories |" not in text2.output


def test_inspect_reference_prompt_set_id(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import reference_from_verification

    block = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    reference = reference_from_verification({"verdict": "abliterated", "prompt_set": block, "items": _items()})
    _run(tmp_path / "with", reference=reference)
    result = CliRunner().invoke(cli, ["--inspect", str(tmp_path / "with"), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["reference_prompt_set_id"] == "apostate-verify-v1"

    _run(tmp_path / "without")
    plain = CliRunner().invoke(cli, ["--inspect", str(tmp_path / "without"), "--json"])
    assert plain.exit_code == 0, plain.output
    assert json.loads(plain.output)["reference_prompt_set_id"] is None


def test_verify_run_reference_bit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    reference = build_reference(_items())
    _run(tmp_path, verification={"verdict": "abliterated"}, reference=reference)
    text = CliRunner().invoke(cli, ["--verify-run", str(tmp_path)])
    assert text.exit_code == 0, text.output
    flattened = " ".join(text.output.split())
    assert f"reference {reference['digest'][:12]}" in flattened
