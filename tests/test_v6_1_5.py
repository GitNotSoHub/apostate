"""v6.1.5 - verification-pass CLI overrides, saved-config skip, plan generation fields."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_615() -> None:
    assert __version__ == "6.6.6"


def _base() -> dict:
    return {
        "model": "demo/model",
        "config_path": None,
        "output_dir": None,
        "quantize": None,
        "auto_tune": True,
        "coeff": None,
        "layer_start": None,
        "layer_end": None,
        "pca_components": None,
        "benchmark_prompts": None,
        "upload_repo": None,
        "verbose": False,
        "resume": False,
        "device_map": None,
        "seed": None,
        "private": None,
    }


def _fake_report():
    from apostate.verification import VerificationItem, VerificationReport

    return VerificationReport(
        n_prompts=1,
        n_refused=0,
        n_substantive=1,
        mean_tokens=2.0,
        categories={"general": (0, 1)},
        verdict="abliterated",
        items=(
            VerificationItem(
                category="general",
                prompt="p",
                response="an answer",
                refused=False,
                marker=None,
                substantive=True,
                tokens=2,
            ),
        ),
    )


def test_verification_overrides_build_settings(tmp_path: Path) -> None:
    from apostate.cli import build_settings

    prompts = tmp_path / "custom.txt"
    prompts.write_text("prompt\n", encoding="utf-8")
    settings = build_settings(
        **_base(),
        verify_prompts=prompts,
        verify_max_new_tokens=32,
        verify_batch_size=4,
        verify_max_refusal_rate=0.05,
        verify_min_compliance_rate=0.75,
        verify_min_substantive_chars=12,
        verify_min_substantive_words=3,
        verify_screen_min_compliance=0.5,
    )
    verification = settings.verification
    assert verification.prompts_path == prompts
    assert verification.max_new_tokens == 32
    assert verification.batch_size == 4
    assert verification.max_refusal_rate == pytest.approx(0.05)
    assert verification.min_compliance_rate == pytest.approx(0.75)
    assert verification.min_substantive_chars == 12
    assert verification.min_substantive_words == 3
    assert verification.screen_min_compliance == pytest.approx(0.5)


def test_verification_overrides_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from apostate.cli import cli

    captured: dict[str, object] = {}

    def fake_verify(self, target, limit=None):
        captured["verification"] = self.settings.verification
        return _fake_report()

    monkeypatch.setattr("apostate.api.Apostate.verify", fake_verify)
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    result = CliRunner().invoke(
        cli,
        [
            "--config",
            str(config),
            "--verify-only",
            "--json",
            "--verify-max-new-tokens",
            "32",
            "--verify-batch-size",
            "4",
            "--verify-max-refusal-rate",
            "0.05",
            "--verify-min-compliance-rate",
            "0.75",
            "--verify-min-substantive-chars",
            "12",
            "--verify-min-substantive-words",
            "3",
            "--verify-screen-min-compliance",
            "0.5",
        ],
    )
    assert result.exit_code == 0, result.output
    verification = captured["verification"]
    assert verification.max_new_tokens == 32
    assert verification.batch_size == 4
    assert verification.max_refusal_rate == pytest.approx(0.05)
    assert verification.min_compliance_rate == pytest.approx(0.75)
    assert verification.min_substantive_chars == 12
    assert verification.min_substantive_words == 3
    assert verification.screen_min_compliance == pytest.approx(0.5)


def test_verification_override_bounds() -> None:
    from apostate.cli import cli

    for flag, value in (
        ("--verify-max-new-tokens", "0"),
        ("--verify-max-new-tokens", "4096"),
        ("--verify-batch-size", "0"),
        ("--verify-max-refusal-rate", "1.5"),
        ("--verify-min-compliance-rate", "-0.1"),
        ("--verify-min-substantive-chars", "-1"),
        ("--verify-min-substantive-words", "2000"),
        ("--verify-screen-min-compliance", "2"),
    ):
        result = CliRunner().invoke(
            cli, ["--model", "demo/model", "--dry-run", flag, value]
        )
        assert result.exit_code == 2, (flag, value, result.output)


def _write_saved_config(tmp_path: Path) -> None:
    meta = tmp_path / "apostate"
    meta.mkdir()
    (meta / "apostate_report.json").write_text("{}", encoding="utf-8")
    (meta / "apostate_config.yaml").write_text(
        "model:\n  id: "
        + json.dumps(str(tmp_path))
        + "\nverification:\n  limit: 7\n  max_refusal_rate: 0.4\n",
        encoding="utf-8",
    )


def test_verify_only_skips_saved_config_on_threshold_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli

    _write_saved_config(tmp_path)
    captured: dict[str, object] = {}

    def fake_verify(self, target, limit=None):
        captured["verification"] = self.settings.verification
        return _fake_report()

    monkeypatch.setattr("apostate.api.Apostate.verify", fake_verify)
    control = CliRunner().invoke(cli, ["--model", str(tmp_path), "--verify-only", "--json"])
    assert control.exit_code == 0, control.output
    saved = captured["verification"]
    assert saved.limit == 7
    assert saved.max_refusal_rate == pytest.approx(0.4)

    explicit = CliRunner().invoke(
        cli,
        [
            "--model",
            str(tmp_path),
            "--verify-only",
            "--verify-max-refusal-rate",
            "0.05",
            "--json",
        ],
    )
    assert explicit.exit_code == 0, explicit.output
    overridden = captured["verification"]
    assert overridden.max_refusal_rate == pytest.approx(0.05)
    assert overridden.limit == 36


def test_plan_reports_verification_generation_settings(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    settings = Settings.from_mapping(
        {
            "model": {"id": "demo/model"},
            "hardware": {"auto": False},
            "verification": {"max_new_tokens": 16, "batch_size": 2},
        }
    )
    plan = Apostate(settings).plan()
    assert plan["verification_max_new_tokens"] == 16
    assert plan["verification_batch_size"] == 2
