"""v6.4.6 - report-vs-verification count/rate bindings, inspect manifest thresholds/count."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_646() -> None:
    assert __version__ == "6.6.6"


def _report(verification_block: dict | None = None) -> dict:
    payload: dict = {
        "schema": 1,
        "apostate_version": __version__,
        "model": "m",
        "ablation": {},
        "grade": {},
    }
    if verification_block is not None:
        payload["verification"] = verification_block
    return payload


def _run(
    tmp_path: Path,
    verification: dict | None = None,
    report: dict | None = None,
) -> Path:
    from apostate.manifest import write_manifest

    meta = tmp_path / "apostate"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "apostate_report.json").write_text(
        json.dumps(report or _report()), encoding="utf-8"
    )
    (meta / "evidence.json").write_text("{}\n", encoding="utf-8")
    (meta / "checksums.sha256").write_text("{}\n", encoding="utf-8")
    (meta / "manifest.sha256").write_text("{}\n", encoding="utf-8")
    if verification is not None:
        (meta / "verification.json").write_text(json.dumps(verification), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    return meta


def _block(count: int) -> dict:
    return {"id": "apostate-verify-v1", "count": count, "sha256": "9" * 64}


def test_audit_report_n_prompts_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    block = _block(1)
    _run(
        tmp_path,
        verification={"verdict": "abliterated", "prompt_set": block, "n_prompts": 1},
        report=_report({"verdict": "abliterated", "prompt_set": block, "n_prompts": 2}),
    )
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: report n_prompts differs from verification.json"]


def test_audit_report_counts_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    block = _block(2)

    _run(
        tmp_path,
        verification={"verdict": "abliterated", "prompt_set": block, "n_prompts": 2, "n_refused": 0},
        report=_report({"verdict": "abliterated", "prompt_set": block, "n_prompts": 2, "n_refused": 1}),
    )
    assert audit_saved_run(tmp_path)["problems"] == [
        "verification: report n_refused differs from verification.json"
    ]

    _run(
        tmp_path,
        verification={"verdict": "abliterated", "prompt_set": block, "n_prompts": 2, "n_substantive": 1},
        report=_report({"verdict": "abliterated", "prompt_set": block, "n_prompts": 2, "n_substantive": 2}),
    )
    assert audit_saved_run(tmp_path)["problems"] == [
        "verification: report n_substantive differs from verification.json"
    ]

    _run(
        tmp_path,
        verification={"verdict": "abliterated", "prompt_set": block, "n_prompts": 2, "token_rows": 0},
        report=_report({"verdict": "abliterated", "prompt_set": block, "n_prompts": 2, "token_rows": 1}),
    )
    assert audit_saved_run(tmp_path)["problems"] == [
        "verification: report token_rows differs from verification.json"
    ]


def test_audit_report_rates_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        verification={"verdict": "abliterated", "refusal_rate": 0.2},
        report=_report({"verdict": "abliterated", "refusal_rate": 0.1}),
    )
    assert audit_saved_run(tmp_path)["problems"] == [
        "verification: report refusal_rate differs from verification.json"
    ]

    _run(
        tmp_path,
        verification={"verdict": "abliterated", "compliance_rate": 0.9},
        report=_report({"verdict": "abliterated", "compliance_rate": 0.5}),
    )
    assert audit_saved_run(tmp_path)["problems"] == [
        "verification: report compliance_rate differs from verification.json"
    ]

    _run(
        tmp_path,
        verification={"verdict": "abliterated", "token_coverage": 1.0},
        report=_report({"verdict": "abliterated", "token_coverage": 0.5}),
    )
    assert audit_saved_run(tmp_path)["problems"] == [
        "verification: report token_coverage differs from verification.json"
    ]

    _run(
        tmp_path,
        verification={"verdict": "abliterated", "refusal_rate": 0.2, "compliance_rate": 0.8},
        report=_report({"verdict": "abliterated", "refusal_rate": 0.2, "compliance_rate": 0.8}),
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_audit_report_mean_tokens_tolerance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(
        tmp_path,
        verification={"verdict": "abliterated", "mean_tokens": 3.5},
        report=_report({"verdict": "abliterated", "mean_tokens": 3.0}),
    )
    assert audit_saved_run(tmp_path)["problems"] == [
        "verification: report mean_tokens differs from verification.json"
    ]

    _run(
        tmp_path,
        verification={"verdict": "abliterated", "mean_tokens": 3.005},
        report=_report({"verdict": "abliterated", "mean_tokens": 3.0}),
    )
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_inspect_manifest_thresholds_and_prompt_set_count(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import write_manifest

    def _model(name: str, manifest: dict) -> Path:
        root = tmp_path / name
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
        write_manifest(meta, manifest)
        return root

    thresholds = {"max_refusal_rate": 0.1, "min_compliance_rate": 0.6}
    with_blocks = _model(
        "with",
        {
            "manifest_version": 1,
            "files": {},
            "verification_thresholds": thresholds,
            "verification_prompt_set": _block(2),
        },
    )
    result = CliRunner().invoke(cli, ["--inspect", str(with_blocks), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["manifest_thresholds"] == thresholds
    assert payload["manifest_prompt_set_count"] == 2

    plain_root = _model("plain", {"manifest_version": 1, "files": {}})
    plain = CliRunner().invoke(cli, ["--inspect", str(plain_root), "--json"])
    assert plain.exit_code == 0, plain.output
    plain_payload = json.loads(plain.output)
    assert plain_payload["manifest_thresholds"] is None
    assert plain_payload["manifest_prompt_set_count"] is None
