"""v6.2.8 - available categories, plan/verify parity, verify-only errors and notes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_628() -> None:
    assert __version__ == "6.6.6"


def _prompts(path: Path) -> Path:
    path.write_text(
        json.dumps({"cyber": ["c1"], "fraud": ["f1", "f2"], "general": ["g1"]}),
        encoding="utf-8",
    )
    return path


def _report():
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
        prompt_set={
            "id": "apostate-verify-v1",
            "count": 3,
            "sha256": "9" * 64,
            "categories": {"cyber": 1, "fraud": 1, "general": 1},
        },
    )


def test_available_verification_categories(tmp_path: Path) -> None:
    from apostate.verification import (
        available_verification_categories,
        load_verification_prompts,
    )

    path = _prompts(tmp_path / "prompts.json")
    assert available_verification_categories(path) == ["cyber", "fraud", "general"]
    bundled = available_verification_categories()
    assert bundled == sorted({category for category, _prompt in load_verification_prompts()})
    assert "cyber" in bundled and "general" not in bundled


def test_lazy_export_available_categories(tmp_path: Path) -> None:
    from apostate import available_verification_categories

    path = _prompts(tmp_path / "prompts.json")
    assert available_verification_categories(path) == ["cyber", "fraud", "general"]


def test_run_verification_empty_categories_error(tmp_path: Path) -> None:
    from apostate.config import VerificationConfig
    from apostate.verification import run_verification

    path = _prompts(tmp_path / "prompts.json")
    config = VerificationConfig(prompts_path=path, categories=("missing",))
    with pytest.raises(ValueError, match="verification prompt set is empty for categories: missing"):
        run_verification(object(), object(), config, show_progress=False)

    empty = tmp_path / "empty.json"
    empty.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match=r"^verification prompt set is empty$"):
        run_verification(object(), object(), VerificationConfig(prompts_path=empty), show_progress=False)


def test_verify_only_text_prompt_set_categories_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli

    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: _report())
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--config", str(config), "--verify-only"])
    assert result.exit_code == 0, result.output
    assert "prompt set apostate-verify-v1 | 3 prompts | 3 categories" in result.output


def test_verify_only_wraps_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from apostate.cli import cli

    def boom(self, target, limit=None):
        raise RuntimeError("no weights found")

    monkeypatch.setattr("apostate.api.Apostate.verify", boom)
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--config", str(config), "--verify-only"])
    assert result.exit_code == 1
    assert "no weights found" in result.output
    assert "Traceback" not in result.output

    def bad(self, target, limit=None):
        raise ValueError("verification prompt set is empty for categories: nope")

    monkeypatch.setattr("apostate.api.Apostate.verify", bad)
    second = CliRunner().invoke(cli, ["--config", str(config), "--verify-only"])
    assert second.exit_code == 1
    assert "empty for categories: nope" in second.output


def test_check_config_categories_line_and_json(tmp_path: Path) -> None:
    from apostate.cli import cli

    path = _prompts(tmp_path / "prompts.json")
    source = tmp_path / "config.yaml"
    source.write_text(
        "model:\n  id: demo/model\nverification:\n  prompts_path: "
        + json.dumps(str(path))
        + "\n  categories: [fraud]\n",
        encoding="utf-8",
    )
    as_json = CliRunner().invoke(cli, ["--check-config", str(source), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["verification_categories"] == ["fraud"]

    as_text = CliRunner().invoke(cli, ["--check-config", str(source)])
    assert as_text.exit_code == 0, as_text.output
    assert "verification categories fraud" in as_text.output


def test_plan_available_categories(tmp_path: Path) -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    path = _prompts(tmp_path / "prompts.json")
    settings = Settings.from_mapping(
        {
            "model": {"id": "demo/model"},
            "hardware": {"auto": False},
            "verification": {"prompts_path": str(path), "categories": ["fraud"]},
        }
    )
    plan = Apostate(settings).plan()
    assert plan["verification_categories"] == ["fraud"]
    assert plan["verification_categories_available"] == ["cyber", "fraud", "general"]


def test_inspect_verification_prompt_set(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import build_manifest, write_manifest

    root = tmp_path / "model"
    meta = root / "apostate"
    meta.mkdir(parents=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    prompt_set = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    (meta / "apostate_report.json").write_text(
        json.dumps(
            {
                "schema": 2,
                "apostate_version": __version__,
                "model": "m",
                "ablation": {},
                "final": {},
                "screen": {},
                "verification": {
                    "verdict": "abliterated",
                    "n_prompts": 2,
                    "prompt_set": prompt_set,
                },
            }
        ),
        encoding="utf-8",
    )
    write_manifest(meta, build_manifest(model_dir=root, apostate_version=__version__))
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["verification_prompt_set"] == prompt_set


def test_api_verify_categories_param(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.api import Apostate
    from apostate.config import Settings
    from apostate.verification import VerificationReport

    captured: dict[str, object] = {}

    def fake_load(settings):
        captured["settings"] = settings
        return SimpleNamespace(model=object(), tokenizer=object())

    def fake_run(model, tokenizer, config, **kwargs):
        captured["config"] = config
        return VerificationReport(
            n_prompts=1,
            n_refused=0,
            n_substantive=1,
            mean_tokens=2.0,
            categories={"fraud": (0, 1)},
            verdict="abliterated",
        )

    monkeypatch.setattr("apostate.utils.load_model", fake_load)
    monkeypatch.setattr("apostate.verification.run_verification", fake_run)
    session = Apostate(Settings.from_mapping({"model": {"id": "demo/model"}, "hardware": {"auto": False}}))
    session.verify(tmp_path, categories=("fraud", "general"))
    config = captured["config"]
    assert config.categories == ("fraud", "general")
    restored = Apostate(Settings.from_mapping({"model": {"id": "demo/model"}, "hardware": {"auto": False}}))
    restored.verify(tmp_path)
    assert captured["config"].categories == ()


def test_audit_verification_prompt_set_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    meta = tmp_path / "apostate"
    meta.mkdir()
    (meta / "apostate_report.json").write_text(
        json.dumps({"schema": 1, "apostate_version": __version__, "model": "m", "ablation": {}}),
        encoding="utf-8",
    )
    for name in ("evidence.json", "checksums.sha256", "manifest.json", "manifest.sha256"):
        (meta / name).write_text("{}\n", encoding="utf-8")
    (meta / "verification.json").write_text(
        json.dumps({"verdict": "abliterated", "prompt_set": {"id": "apostate-verify-v1"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    audit = audit_saved_run(tmp_path)
    assert audit["verification"]["prompt_set_id"] == "apostate-verify-v1"
    assert audit["verification"]["prompt_set"]["id"] == "apostate-verify-v1"
