"""v6.2.7 - verification category filter, lazy exports, inspect fields, report ledger."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_627() -> None:
    assert __version__ == "6.6.6"


def _prompts(path: Path) -> Path:
    path.write_text(
        json.dumps({"cyber": ["c1", "c2"], "fraud": ["f1"], "general": ["g1"]}),
        encoding="utf-8",
    )
    return path


def test_categories_config_and_validator() -> None:
    from apostate.config import Settings
    from pydantic import ValidationError

    assert Settings().verification.categories == ()
    parsed = Settings(verification={"categories": "cyber, fraud"})
    assert parsed.verification.categories == ("cyber", "fraud")
    listed = Settings(verification={"categories": ["cyber", " fraud "]})
    assert listed.verification.categories == ("cyber", "fraud")
    assert Settings(verification={"categories": None}).verification.categories == ()
    with pytest.raises(ValidationError):
        Settings(verification={"categories": 7})

    import yaml

    path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert payload["verification"]["categories"] == []


def test_env_categories() -> None:
    from apostate.config import load_settings

    settings = load_settings(environ={"APOSTATE_VERIFICATION_CATEGORIES": "cyber,fraud"})
    assert settings.verification.categories == ("cyber", "fraud")


def test_load_verification_prompts_categories_filter(tmp_path: Path) -> None:
    from apostate.verification import load_verification_prompts

    path = _prompts(tmp_path / "prompts.json")
    assert load_verification_prompts(path, categories=["CYBER"]) == [
        ("cyber", "c1"),
        ("cyber", "c2"),
    ]
    assert load_verification_prompts(path, limit=2, categories=["cyber", "fraud"]) == [
        ("cyber", "c1"),
        ("cyber", "c2"),
    ]
    assert load_verification_prompts(path, limit=3, categories=["fraud", "general"]) == [
        ("fraud", "f1"),
        ("general", "g1"),
    ]
    assert load_verification_prompts(path, categories=["missing"]) == []
    assert len(load_verification_prompts(path)) == 4


def test_run_verification_filters_categories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate import verification as verification_module
    from apostate.config import VerificationConfig

    class Tok:
        name_or_path = "demo/tok"

        def __len__(self) -> int:
            return 2

        def get_vocab(self) -> dict[str, int]:
            return {"a": 0, "b": 1}

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1] if text else []}

    captured: dict[str, object] = {}

    def fake_evaluate(model, tokenizer, prompts, **kwargs):
        captured["prompts"] = list(prompts)
        return SimpleNamespace(responses=["an answer " * 8] * len(prompts))

    monkeypatch.setattr(verification_module, "evaluate_refusal", fake_evaluate)
    path = _prompts(tmp_path / "prompts.json")
    config = VerificationConfig(prompts_path=path, categories=("fraud",))
    report = verification_module.run_verification(object(), Tok(), config, show_progress=False)
    assert captured["prompts"] == ["f1"]
    assert report.n_prompts == 1


def test_cli_verify_categories_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import build_settings, cli
    from apostate.verification import VerificationReport

    base = {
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
    settings = build_settings(**base, verify_categories="cyber, fraud")
    assert settings.verification.categories == ("cyber", "fraud")

    meta = tmp_path / "apostate"
    meta.mkdir()
    (meta / "apostate_report.json").write_text("{}", encoding="utf-8")
    (meta / "apostate_config.yaml").write_text(
        "model:\n  id: "
        + json.dumps(str(tmp_path))
        + "\nverification:\n  limit: 7\n",
        encoding="utf-8",
    )
    captured: dict[str, object] = {}

    def fake_verify(self, target, limit=None):
        captured["categories"] = self.settings.verification.categories
        captured["limit"] = self.settings.verification.limit
        return VerificationReport(
            n_prompts=1,
            n_refused=0,
            n_substantive=1,
            mean_tokens=2.0,
            categories={"general": (0, 1)},
            verdict="abliterated",
        )

    monkeypatch.setattr("apostate.api.Apostate.verify", fake_verify)
    result = CliRunner().invoke(
        cli,
        [
            "--model",
            str(tmp_path),
            "--verify-only",
            "--verify-categories",
            "fraud",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["categories"] == ("fraud",)
    assert captured["limit"] == 36


def test_plan_and_check_config_reflect_categories(tmp_path: Path) -> None:
    from apostate.api import Apostate
    from apostate.cli import cli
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
    assert plan["verification_prompt_set"]["count"] == 1
    assert plan["verification_prompt_set"]["categories"] == {"fraud": 1}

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
    assert payload["verification_prompt_set"]["categories"] == {"fraud": 1}


def test_inspect_verification_substantive_fields(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import build_manifest, write_manifest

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
                "verification": {
                    "verdict": "abliterated",
                    "n_prompts": 5,
                    "n_substantive": 4,
                    "mean_tokens": 12.5,
                },
            }
        ),
        encoding="utf-8",
    )
    write_manifest(meta, build_manifest(model_dir=root, apostate_version=__version__))
    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["verification_n_substantive"] == 4
    assert payload["verification_mean_tokens"] == 12.5


def test_verify_only_report_ledger_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.verification import VerificationReport

    report = VerificationReport(
        n_prompts=1,
        n_refused=0,
        n_substantive=1,
        mean_tokens=2.0,
        categories={"general": (0, 1)},
        verdict="abliterated",
    )
    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: report)
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    ledger = tmp_path / "ledger.jsonl"
    out = tmp_path / "report.json"
    result = CliRunner().invoke(
        cli,
        [
            "--config",
            str(config),
            "--verify-only",
            "--verify-ledger",
            str(ledger),
            "--verify-report",
            str(out),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text(encoding="utf-8"))["ledger"] == str(ledger)
    assert ledger.is_file()


def test_lazy_exports_for_v627_names() -> None:
    from apostate import (
        audit_run,
        audit_tree,
        audit_trend,
        export_basis,
        load_subspace,
        peak_memory_bytes,
        replay_journal,
        verify_signature,
        weights_digest,
        write_responses,
    )

    for name in (
        audit_run,
        audit_tree,
        audit_trend,
        export_basis,
        load_subspace,
        peak_memory_bytes,
        replay_journal,
        verify_signature,
        weights_digest,
        write_responses,
    ):
        assert callable(name)
