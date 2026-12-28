"""v6.1.6 - audit verification/screen blocks, verify prompts_path, manifest thresholds."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_616() -> None:
    assert __version__ == "6.6.6"


def _write_run(tmp_path: Path, report: dict | None = None) -> Path:
    meta = tmp_path / "apostate"
    meta.mkdir(parents=True, exist_ok=True)
    payload = report or {
        "schema": 1,
        "apostate_version": __version__,
        "model": "demo/model",
        "ablation": {},
        "grade": {},
    }
    (meta / "apostate_report.json").write_text(json.dumps(payload), encoding="utf-8")
    for name in ("evidence.json", "checksums.sha256", "manifest.json", "manifest.sha256"):
        (meta / name).write_text("{}\n", encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------
# V616-C1..C5 - audit verification/screen blocks, cross-check and problems
# ---------------------------------------------------------------------------


def test_audit_saved_run_reports_verification_and_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    meta = _write_run(tmp_path)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    assert audit_saved_run(tmp_path)["verification"] is None
    assert audit_saved_run(tmp_path)["screen"] is None

    verification = {
        "verdict": "abliterated",
        "n_prompts": 2,
        "refusal_rate": 0.0,
        "compliance_rate": 1.0,
        "token_rows": 2,
        "token_coverage": 1.0,
        "prompt_set": {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64},
        "thresholds": {
            "max_refusal_rate": 0.1,
            "min_compliance_rate": 0.6,
            "min_substantive_chars": 40,
            "min_substantive_words": 8,
        },
        "tokenizer": {"name": "demo/tok", "vocab_size": 3, "sha256": "a" * 64},
    }
    screen = {
        "verdict": "PASS",
        "gps": 0.9,
        "reason": "refusal suppressed with capability intact",
        "min_compliance": 0.3,
        "max_ppl_delta": 0.05,
    }
    (meta / "verification.json").write_text(json.dumps(verification), encoding="utf-8")
    (meta / "screen.json").write_text(json.dumps(screen), encoding="utf-8")
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is True
    assert audit["verification"]["verdict"] == "abliterated"
    assert audit["verification"]["n_prompts"] == 2
    assert audit["verification"]["token_rows"] == 2
    assert audit["verification"]["prompt_set"]["id"] == "apostate-verify-v1"
    assert audit["verification"]["thresholds"]["min_compliance_rate"] == 0.6
    assert audit["verification"]["tokenizer"]["name"] == "demo/tok"
    assert audit["screen"]["verdict"] == "PASS"
    assert audit["screen"]["gps"] == 0.9
    assert audit["screen"]["min_compliance"] == 0.3


def test_audit_saved_run_flags_verdict_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    report = {
        "schema": 1,
        "apostate_version": __version__,
        "model": "demo/model",
        "ablation": {},
        "grade": {},
        "verification": {"verdict": "abliterated"},
    }
    meta = _write_run(tmp_path, report)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    (meta / "verification.json").write_text(
        json.dumps({"verdict": "refusal-intact"}), encoding="utf-8"
    )
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is False
    assert any(
        "verification: report verdict 'abliterated' differs from "
        "verification.json verdict 'refusal-intact'" in problem
        for problem in audit["problems"]
    )
    assert audit["verification"]["verdict"] == "refusal-intact"


def test_audit_saved_run_flags_malformed_verification_and_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    meta = _write_run(tmp_path)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    (meta / "verification.json").write_text("{", encoding="utf-8")
    (meta / "screen.json").write_text("[]", encoding="utf-8")
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is False
    assert any(
        problem.startswith("verification: unreadable verification.json")
        for problem in audit["problems"]
    )
    assert "screen: screen.json is not an object" in audit["problems"]
    assert audit["verification"] is None
    assert audit["screen"] is None


def test_cli_verify_run_prints_verification_and_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli

    meta = _write_run(tmp_path)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    (meta / "verification.json").write_text(
        json.dumps({"verdict": "abliterated"}), encoding="utf-8"
    )
    (meta / "screen.json").write_text(
        json.dumps({"verdict": "PASS", "gps": 0.9}), encoding="utf-8"
    )
    result = CliRunner().invoke(cli, ["--verify-run", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "verification abliterated" in result.output
    assert "screen PASS" in result.output


# ---------------------------------------------------------------------------
# V616-C6 - Apostate.verify(prompts_path=...)
# ---------------------------------------------------------------------------


def test_apostate_verify_prompts_path_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    captured: dict[str, object] = {}

    monkeypatch.setattr(
        "apostate.utils.load_model",
        lambda settings: SimpleNamespace(model=object(), tokenizer=object()),
    )

    def fake_run(model, tokenizer, config, *, classifier=None):
        captured["config"] = config
        return SimpleNamespace(to_dict=lambda: {"verdict": "abliterated"})

    monkeypatch.setattr("apostate.verification.run_verification", fake_run)
    prompts = tmp_path / "custom.txt"
    prompts.write_text("p\n", encoding="utf-8")
    settings = Settings.from_mapping(
        {"model": {"id": "demo/model"}, "hardware": {"auto": False}}
    )
    Apostate(settings).verify("demo/model", limit=3, prompts_path=prompts)
    config = captured["config"]
    assert config.prompts_path == prompts
    assert config.limit == 3


# ---------------------------------------------------------------------------
# V616-C7..C9 - manifest thresholds, inspect rates, plan prompts path
# ---------------------------------------------------------------------------


def test_manifest_records_verification_thresholds(tmp_path: Path) -> None:
    from apostate.manifest import build_manifest

    root = tmp_path / "model"
    root.mkdir()
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")
    meta = root / "apostate"
    meta.mkdir()
    thresholds = {
        "max_refusal_rate": 0.1,
        "min_compliance_rate": 0.6,
        "min_substantive_chars": 40,
        "min_substantive_words": 8,
    }
    (meta / "verification.json").write_text(
        json.dumps({"verdict": "abliterated", "thresholds": thresholds}), encoding="utf-8"
    )
    manifest = build_manifest(model_dir=root, apostate_version=__version__)
    assert manifest["verification_thresholds"] == thresholds

    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "config.json").write_text("{}", encoding="utf-8")
    (plain / "model.safetensors").write_bytes(b"weights")
    assert "verification_thresholds" not in build_manifest(
        model_dir=plain, apostate_version=__version__
    )


def _saved_model(
    tmp_path: Path, name: str = "model", verification: dict | None = None
) -> Path:
    from apostate.manifest import build_manifest, write_manifest

    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")
    manifest = build_manifest(model_dir=root, apostate_version=__version__)
    write_manifest(root / "apostate", manifest)
    meta = root / "apostate"
    meta.mkdir(exist_ok=True)
    (meta / "apostate_report.json").write_text(
        json.dumps(
            {
                "schema": 2,
                "apostate_version": __version__,
                "model": "m",
                "ablation": {},
                "final": {},
                "screen": {},
                "verification": verification,
            }
        ),
        encoding="utf-8",
    )
    return root


def test_inspect_surfaces_verification_rates(tmp_path: Path) -> None:
    from apostate.cli import cli

    model = _saved_model(
        tmp_path,
        "with_rates",
        verification={"verdict": "abliterated", "refusal_rate": 0.0, "compliance_rate": 1.0},
    )
    result = CliRunner().invoke(cli, ["--inspect", str(model), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["verification_refusal_rate"] == 0.0
    assert payload["verification_compliance_rate"] == 1.0

    plain = _saved_model(tmp_path, "plain")
    none = CliRunner().invoke(cli, ["--inspect", str(plain), "--json"])
    payload = json.loads(none.output)
    assert payload["verification_refusal_rate"] is None
    assert payload["verification_compliance_rate"] is None


def test_plan_reports_verification_prompts_path(
    tmp_path: Path, tiny_model_dir: Path
) -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    prompts = tmp_path / "custom.txt"
    prompts.write_text("prompt\n", encoding="utf-8")
    settings = Settings.from_mapping(
        {
            "model": {"id": "demo/model"},
            "hardware": {"auto": False},
            "verification": {"prompts_path": str(prompts)},
        }
    )
    plan = Apostate(settings).plan()
    assert plan["verification_prompts_path"] == str(prompts)

    default_plan = Apostate(
        Settings.from_mapping({"model": {"id": "demo/model"}, "hardware": {"auto": False}})
    ).plan()
    assert default_plan["verification_prompts_path"] is None
