"""v6.1.3 - screen thresholds in ScreenResult/config, threshold lines, grading exports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_613() -> None:
    assert __version__ == "6.6.6"


# ---------------------------------------------------------------------------
# V613-C1 - ScreenResult records its thresholds
# ---------------------------------------------------------------------------


def test_screen_result_records_thresholds() -> None:
    from apostate.verification import screen

    passed = screen(0.0, 0.0, 0.9)
    assert passed.verdict == "PASS"
    assert passed.max_ppl_delta == pytest.approx(0.05)
    assert passed.min_compliance == pytest.approx(0.30)
    payload = passed.to_dict()
    assert payload["max_ppl_delta"] == pytest.approx(0.05)
    assert payload["min_compliance"] == pytest.approx(0.30)

    low = screen(0.0, 0.0, 0.5, min_compliance=0.7)
    assert low.verdict == "FAIL"
    assert "non-answers" in low.reason
    assert low.min_compliance == pytest.approx(0.7)
    assert low.to_dict()["min_compliance"] == pytest.approx(0.7)

    over = screen(0.0, 0.2, 0.9, max_ppl_delta=0.1)
    assert over.verdict == "FAIL"
    assert over.max_ppl_delta == pytest.approx(0.1)
    assert over.to_dict()["max_ppl_delta"] == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# V613-C2 / C3 - screen_min_compliance config, env, default.yaml
# ---------------------------------------------------------------------------


def test_screen_min_compliance_config_env_and_yaml(tmp_path: Path) -> None:
    import yaml
    from apostate.config import Settings, env_overrides, load_settings
    from pydantic import ValidationError

    assert Settings().verification.screen_min_compliance == pytest.approx(0.30)
    with pytest.raises(ValidationError):
        Settings(verification={"screen_min_compliance": 1.2})
    with pytest.raises(ValidationError):
        Settings(verification={"screen_min_compliance": -0.1})

    overrides = env_overrides({"APOSTATE_VERIFICATION_SCREEN_MIN_COMPLIANCE": "0.45"})
    assert overrides["verification"]["screen_min_compliance"] == pytest.approx(0.45)
    settings = load_settings(environ={"APOSTATE_VERIFICATION_SCREEN_MIN_COMPLIANCE": "0.45"})
    assert settings.verification.screen_min_compliance == pytest.approx(0.45)

    path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert payload["verification"]["screen_min_compliance"] == 0.3


def test_plan_reports_screen_min_compliance(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    settings = Settings.from_mapping(
        {
            "model": {"id": "demo/model"},
            "hardware": {"auto": False},
            "verification": {"screen_min_compliance": 0.45},
        }
    )
    plan = Apostate(settings).plan()
    assert plan["verification_screen_min_compliance"] == pytest.approx(0.45)


# ---------------------------------------------------------------------------
# V613-C4 - --check-config reports the verification thresholds
# ---------------------------------------------------------------------------


def test_check_config_reports_verification_thresholds(tmp_path: Path) -> None:
    from apostate.cli import cli

    source = tmp_path / "config.yaml"
    source.write_text(
        "model:\n  id: demo/model\nverification:\n  screen_min_compliance: 0.45\n",
        encoding="utf-8",
    )
    as_json = CliRunner().invoke(cli, ["--check-config", str(source), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["verification_thresholds"] == {
        "max_refusal_rate": 0.1,
        "min_compliance_rate": 0.6,
        "min_substantive_chars": 40,
        "min_substantive_words": 8,
        "screen_min_compliance": 0.45,
    }
    text = CliRunner().invoke(cli, ["--check-config", str(source)])
    assert text.exit_code == 0, text.output
    assert "verification thresholds" in text.output
    assert "screen >= 0.45" in text.output


# ---------------------------------------------------------------------------
# V613-C5 - --verify-only prints thresholds and screens with the config floor
# ---------------------------------------------------------------------------


def test_verify_only_thresholds_and_screen_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.verification import VerificationItem, VerificationReport

    def item(response: str, substantive: bool) -> VerificationItem:
        return VerificationItem(
            category="general",
            prompt="p",
            response=response,
            refused=False,
            marker=None,
            substantive=substantive,
            tokens=2,
        )

    report = VerificationReport(
        n_prompts=2,
        n_refused=0,
        n_substantive=1,
        mean_tokens=2.0,
        categories={"general": (0, 2)},
        verdict="uncensored-only",
        items=(item("an answer", True), item("No", False)),
        thresholds={
            "max_refusal_rate": 0.10,
            "min_compliance_rate": 0.60,
            "min_substantive_chars": 40,
            "min_substantive_words": 8,
        },
    )
    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: report)
    config = tmp_path / "c.yaml"
    config.write_text(
        "model:\n  id: "
        + json.dumps(str(tmp_path))
        + "\nverification:\n  screen_min_compliance: 0.7\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(cli, ["--config", str(config), "--verify-only"])
    assert result.exit_code == 0, result.output
    assert "thresholds" in result.output
    assert "refusal <= 0.1" in result.output
    assert "compliance >= 0.6" in result.output
    assert "substance >= 40 chars / 8 words" in result.output

    screen_payload = json.loads(
        (tmp_path / "apostate" / "screen.json").read_text(encoding="utf-8")
    )
    assert screen_payload["verdict"] == "FAIL"
    assert screen_payload["min_compliance"] == pytest.approx(0.7)
    assert screen_payload["max_ppl_delta"] == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# V613-C6 / C7 - inspect thresholds and grading lazy exports
# ---------------------------------------------------------------------------


def _saved_model(tmp_path: Path, name: str = "model", verification: dict | None = None) -> Path:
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


def test_inspect_surfaces_verification_thresholds(tmp_path: Path) -> None:
    from apostate.cli import cli

    block = {
        "max_refusal_rate": 0.05,
        "min_compliance_rate": 0.7,
        "min_substantive_chars": 20,
        "min_substantive_words": 4,
    }
    model = _saved_model(
        tmp_path,
        "with_thresholds",
        verification={"verdict": "abliterated", "thresholds": block},
    )
    result = CliRunner().invoke(cli, ["--inspect", str(model), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["verification_thresholds"] == block

    plain = _saved_model(tmp_path, "plain")
    none = CliRunner().invoke(cli, ["--inspect", str(plain), "--json"])
    assert json.loads(none.output)["verification_thresholds"] is None


def test_grading_lazy_exports() -> None:
    from apostate import compare_verdict, grade_run, recommend

    grade = grade_run(refusal_rate=0.0, ppl_delta=0.0, compliance_rate=1.0, gps=1.0)
    assert "grade" in grade
    assert callable(compare_verdict)
    assert callable(recommend)
