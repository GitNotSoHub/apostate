"""Hooks, façade, presets and plan mode (v3.0.0)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from apostate.config import ConfigurationError, Settings, apply_preset
from apostate.hooks import HookContext, HookRegistry


def test_hooks_run_in_order_and_isolate_failures() -> None:
    registry = HookRegistry()
    seen: list[str] = []

    def boom(context: HookContext) -> None:
        raise RuntimeError("hook exploded")

    registry.register("saved", boom)
    registry.register("saved", lambda context: seen.append(context.stage))

    registry.emit("saved", HookContext(stage="saved", settings=Settings()))
    assert seen == ["saved"], "a failing hook must not stop the next one"


def test_unknown_stage_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown stage"):
        HookRegistry().register("nope", lambda context: None)


def test_plan_mode_does_not_load_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("the model must not be loaded in plan mode")

    monkeypatch.setattr("apostate.utils.load_model", boom)
    monkeypatch.setattr("apostate.cli.load_model", boom)
    config = tmp_path / "config.yaml"
    config.write_text(
        "model:\n  id: org/base\noutput:\n  output_dir: " + str(tmp_path / "out") + "\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(cli, ["--config", str(config), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "plan" in result.output


def test_presets_change_the_budget() -> None:
    fast = apply_preset(Settings(), "fast")
    quality = apply_preset(Settings(), "quality")
    assert fast.search.max_iterations < quality.search.max_iterations
    assert fast.verification.limit < quality.verification.limit
    assert quality.output.compare > 0


def test_an_unknown_preset_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="unknown preset"):
        apply_preset(Settings(), "turbo")


def test_the_facade_plans_without_a_model(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    session = Apostate(
        Settings.model_validate(
            {
                "model": {"id": str(tiny_model_dir), "device_map": "cpu"},
                "hardware": {"auto": False},
            }
        )
    )
    plan = session.plan()
    assert plan["model"] == str(tiny_model_dir)
    assert plan["phases"][0] == "load"


def test_checksums_are_written(tiny_model_dir: Path, tmp_path: Path) -> None:
    from apostate.cli import _write_artifacts

    out_dir = tmp_path / "model"
    out_dir.mkdir()
    (out_dir / "model.safetensors").write_bytes(b"weights")
    (out_dir / "Modelfile").write_text("FROM model.gguf\n", encoding="utf-8")
    settings = Settings.model_validate(
        {
            "output": {"output_dir": str(tmp_path), "metadata_dir": "apostate"},
            "hardware": {"auto": False},
        }
    )
    from apostate.hub import build_card_context

    context = build_card_context(
        base_model="org/base",
        model_name="m",
        repo_id="org/m",
        strength=1.0,
        layer_start=0,
        layer_end=4,
        n_layers=4,
        direction_mode="per-layer",
        pca_components=2,
        orthogonalize=True,
        n_pairs=4,
        quantize="none",
        seed=0,
        refusal_rate=0.0,
        baseline_refusal_rate=0.8,
        perplexity=5.0,
        baseline_perplexity=4.8,
        ppl_delta=0.04,
        n_benchmark_prompts=20,
        apostate_version="3.0.0",
    )
    meta = _write_artifacts(
        settings,
        out_dir,
        SimpleNamespace(to_dict=lambda: {}),
        SimpleNamespace(to_dict=lambda: {}),
        SimpleNamespace(to_dict=lambda: {}),
        context,
    )
    manifest = (meta / "checksums.sha256").read_text(encoding="utf-8")
    assert "model.safetensors" in manifest
    assert "Modelfile" in manifest


# ---------------------------------------------------------------------------
# v5.0.0 surface
# ---------------------------------------------------------------------------


def test_doctor_reports_the_environment(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    report = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    ).doctor()
    for key in ("apostate", "python", "torch", "transformers", "cpu_count", "free_disk_bytes"):
        assert key in report


def test_schema_and_json_plan(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: org/base\n", encoding="utf-8")
    runner = CliRunner()

    schema = runner.invoke(cli, ["--schema"])
    assert schema.exit_code == 0
    assert "properties" in schema.output

    plan = runner.invoke(cli, ["--config", str(config), "--dry-run", "--json"])
    assert plan.exit_code == 0
    assert '"phases"' in plan.output


def test_from_mapping_and_merge() -> None:
    from apostate.api import Apostate

    session = Apostate.from_mapping({"model": {"id": "org/base"}, "hardware": {"auto": False}})
    assert session.settings.model.id == "org/base"
    merged = session.settings.merge({"search": {"max_iterations": 3}})
    assert merged.search.max_iterations == 3
    assert merged.model.id == "org/base"


def test_human_duration_and_directory_hash(tmp_path: Path) -> None:
    from apostate.utils import human_duration, sha256_directory

    assert human_duration(12.3) == "12.3 s"
    assert human_duration(120) == "2.0 min"
    assert human_duration(7200) == "2.0 h"
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    hashes = sha256_directory(tmp_path)
    assert "a.txt" in hashes


def test_new_hook_stages_exist() -> None:
    from apostate.hooks import STAGES

    for stage in ("before_load", "after_load", "error"):
        assert stage in STAGES


# ---------------------------------------------------------------------------
# v5.0.1 surface
# ---------------------------------------------------------------------------


def test_list_presets_and_verify_only_flags_exist() -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    runner = CliRunner()
    presets = runner.invoke(cli, ["--list-presets"])
    assert presets.exit_code == 0
    assert "fast" in presets.output and "quality" in presets.output

    help_text = runner.invoke(cli, ["--help"]).output
    assert "--verify-only" in help_text


def test_from_yaml_rejects_a_missing_file(tmp_path: Path) -> None:
    from apostate.api import Apostate
    from apostate.config import ConfigurationError

    with pytest.raises(ConfigurationError, match="not found"):
        Apostate.from_yaml(tmp_path / "absent.yaml")


def test_the_plan_hook_fires(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate
    from apostate.hooks import hooks

    seen: list[str] = []
    hooks.register("plan", lambda context: seen.append(context.stage))
    Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    ).plan()
    assert "plan" in seen


# ---------------------------------------------------------------------------
# v5.0.2 surface
# ---------------------------------------------------------------------------


def test_verify_checksums_round_trip(tmp_path: Path) -> None:
    from apostate.utils import sha256_file, verify_checksums

    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "checksums.sha256").write_text(
        f"{sha256_file(tmp_path / 'model.safetensors')}  model.safetensors\n",
        encoding="utf-8",
    )
    results = verify_checksums(tmp_path)
    assert results == {"model.safetensors": True}

    (tmp_path / "model.safetensors").write_bytes(b"tampered")
    assert verify_checksums(tmp_path) == {"model.safetensors": False}


def test_export_only_and_verify_checksums_flags_exist() -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    help_text = CliRunner().invoke(cli, ["--help"]).output
    assert "--export-only" in help_text
    assert "--verify-checksums" in help_text


def test_the_exported_hook_stage_exists() -> None:
    from apostate.hooks import STAGES

    assert "exported" in STAGES


# ---------------------------------------------------------------------------
# v5.0.3 surface
# ---------------------------------------------------------------------------


def test_checksums_cover_the_metadata_directory(tmp_path: Path) -> None:
    from apostate.cli import _write_artifacts
    from apostate.hub import build_card_context
    from apostate.utils import verify_checksums

    out_dir = tmp_path / "model"
    out_dir.mkdir()
    (out_dir / "model.safetensors").write_bytes(b"weights")
    settings = Settings.model_validate(
        {
            "output": {"output_dir": str(tmp_path), "metadata_dir": "apostate"},
            "hardware": {"auto": False},
        }
    )
    context = build_card_context(
        base_model="org/base",
        model_name="m",
        repo_id="org/m",
        strength=1.0,
        layer_start=0,
        layer_end=4,
        n_layers=4,
        direction_mode="per-layer",
        pca_components=2,
        orthogonalize=True,
        n_pairs=4,
        quantize="none",
        seed=0,
        refusal_rate=0.0,
        baseline_refusal_rate=0.8,
        perplexity=5.0,
        baseline_perplexity=4.8,
        ppl_delta=0.04,
        n_benchmark_prompts=20,
        apostate_version="5.0.3",
    )
    _write_artifacts(
        settings,
        out_dir,
        SimpleNamespace(to_dict=lambda: {}),
        SimpleNamespace(to_dict=lambda: {}),
        SimpleNamespace(to_dict=lambda: {}),
        context,
    )
    results = verify_checksums(out_dir, manifest="apostate/checksums.sha256")
    assert results["model.safetensors"] is True
    assert "apostate/README.md" in results


def test_verify_only_and_export_only_are_documented() -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    help_text = CliRunner().invoke(cli, ["--help"]).output
    assert "--verify-only" in help_text
    assert "--export-only" in help_text


# ---------------------------------------------------------------------------
# v5.0.4 surface
# ---------------------------------------------------------------------------


def test_format_bytes_alias() -> None:
    from apostate.utils import format_bytes, human_bytes

    assert format_bytes(1024) == human_bytes(1024)


def test_cpu_brand_is_recorded() -> None:
    from apostate.hardware import detect_hardware

    profile = detect_hardware()
    assert isinstance(profile.cpu_brand, str)


def test_before_export_stage_exists() -> None:
    from apostate.hooks import STAGES

    assert "before_export" in STAGES


def test_list_presets_json() -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    result = CliRunner().invoke(cli, ["--list-presets", "--json"])
    assert result.exit_code == 0
    assert '"fast"' in result.output


# ---------------------------------------------------------------------------
# v5.0.5 surface
# ---------------------------------------------------------------------------


def test_settings_from_mapping() -> None:
    from apostate.config import Settings

    settings = Settings.from_mapping({"model": {"id": "org/base"}})
    assert settings.model.id == "org/base"


def test_ensure_directory(tmp_path: Path) -> None:
    from apostate.utils import ensure_directory

    target = ensure_directory(tmp_path / "a" / "b")
    assert target.exists()


def test_emit_stage_and_options() -> None:
    from apostate.config import Settings
    from apostate.export import gguf_quantization_options
    from apostate.hooks import emit_stage

    seen: list[str] = []
    from apostate.hooks import hooks

    hooks.register("exported", lambda context: seen.append(context.stage))
    emit_stage("exported", Settings(), path="x")
    assert seen == ["exported"]
    assert "q4_k_m" in gguf_quantization_options()


def test_vram_headroom_in_profile() -> None:
    from apostate.hardware import detect_hardware

    payload = detect_hardware().to_dict()
    assert "vram_headroom" in payload


# ---------------------------------------------------------------------------
# v5.0.6 surface
# ---------------------------------------------------------------------------


def test_registered_lists_hooks() -> None:
    from apostate.hooks import HookRegistry

    registry = HookRegistry()
    registry.register("saved", lambda context: None)
    assert len(registry.registered("saved")) == 1


def test_verify_limit_override_exists() -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    help_text = CliRunner().invoke(cli, ["--help"]).output
    assert "--verify-limit" in help_text


def test_gguf_extension_is_validated(tmp_path: Path) -> None:
    from apostate.export import ExportError, convert_to_gguf

    source = tmp_path / "m"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ExportError, match=r"\.gguf"):
        convert_to_gguf(source, tmp_path / "model.bin", dry_run=True)


# ---------------------------------------------------------------------------
# v5.0.7 surface
# ---------------------------------------------------------------------------


def test_registry_clear() -> None:
    from apostate.hooks import HookRegistry

    registry = HookRegistry()
    registry.register("saved", lambda context: None)
    registry.clear("saved")
    assert registry.registered("saved") == []


def test_plan_reports_verify_limit(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    session = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    )
    assert session.plan()["verify_limit"] == session.settings.verification.limit


def test_list_models_json_when_empty(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    result = CliRunner().invoke(
        cli, ["--list-models", "--json", "--output-dir", str(tmp_path / "out")]
    )
    assert result.exit_code == 0
    assert result.output.strip() == "[]"


def test_export_only_rejects_a_file(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    target = tmp_path / "model.gguf"
    target.write_bytes(b"gguf")
    result = CliRunner().invoke(cli, ["--model", str(target), "--export-only"])
    assert result.exit_code == 2
    assert "needs a directory" in result.output


# ---------------------------------------------------------------------------
# v5.0.8 surface
# ---------------------------------------------------------------------------


def test_timed_stage_reports_elapsed() -> None:
    import time

    from apostate.config import Settings
    from apostate.hooks import hooks, timed_stage

    seen: list[dict] = []
    hooks.register("exported", lambda context: seen.append(context.data))
    timed_stage("exported", Settings(), time.perf_counter())
    assert "elapsed_s" in seen[-1]


def test_verify_checksums_quiet(tmp_path: Path) -> None:
    from apostate.utils import sha256_file, verify_checksums

    (tmp_path / "a.bin").write_bytes(b"a")
    (tmp_path / "checksums.sha256").write_text(
        f"{sha256_file(tmp_path / 'a.bin')}  a.bin\n", encoding="utf-8"
    )
    assert verify_checksums(tmp_path, quiet=True) == {"a.bin": True}


def test_doctor_reports_platform(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    report = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    ).doctor()
    assert "platform" in report


def test_docs_index_exists() -> None:
    assert (Path(__file__).resolve().parent.parent / "docs" / "index.md").exists()


# ---------------------------------------------------------------------------
# v5.0.9 surface
# ---------------------------------------------------------------------------


def test_missing_checksums(tmp_path: Path) -> None:
    from apostate.utils import missing_checksums, sha256_file

    (tmp_path / "a.bin").write_bytes(b"a")
    (tmp_path / "checksums.sha256").write_text(
        f"{sha256_file(tmp_path / 'a.bin')}  a.bin\n{'0' * 64}  gone.bin\n",
        encoding="utf-8",
    )
    assert missing_checksums(tmp_path) == ["gone.bin"]


def test_before_verify_stage_exists() -> None:
    from apostate.hooks import STAGES

    assert "before_verify" in STAGES


def test_plan_and_doctor_report_gguf_options(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    session = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    )
    assert session.plan()["gguf_options"]
    assert session.doctor()["gguf_options"] > 0


# ---------------------------------------------------------------------------
# v5.1.0 surface
# ---------------------------------------------------------------------------


def test_verify_checksums_uses_missing(tmp_path: Path) -> None:
    from apostate.utils import sha256_file, verify_checksums

    (tmp_path / "a.bin").write_bytes(b"a")
    (tmp_path / "checksums.sha256").write_text(
        f"{sha256_file(tmp_path / 'a.bin')}  a.bin\n{'0' * 64}  b.bin\n",
        encoding="utf-8",
    )
    assert verify_checksums(tmp_path) == {"a.bin": True, "b.bin": False}


def test_tier_reasons_reported() -> None:
    from apostate.hardware import detect_hardware

    assert "tier_reasons" in detect_hardware().to_dict()


def test_doctor_reports_disk_free_gb(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    report = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    ).doctor()
    assert report["disk_free_gb"] >= 0


# ---------------------------------------------------------------------------
# v5.1.1 surface
# ---------------------------------------------------------------------------


def test_empty_manifest_is_rejected(tmp_path: Path) -> None:
    from apostate.utils import verify_checksums

    (tmp_path / "checksums.sha256").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        verify_checksums(tmp_path)


def test_human_duration_zero() -> None:
    from apostate.utils import human_duration

    assert human_duration(0) == "0.0 s"


def test_doctor_and_plan_report_tier(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    session = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    )
    assert session.doctor()["tier"] == session.profile.tier
    assert session.plan()["tier"] == session.profile.tier


# ---------------------------------------------------------------------------
# v5.1.2 surface
# ---------------------------------------------------------------------------


def test_plan_reports_events(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    session = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    )
    assert session.plan()["events"].endswith("events.jsonl")


def test_doctor_reports_tier_reasons(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    report = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    ).doctor()
    assert isinstance(report["tier_reasons"], list)


def test_summary_includes_the_profile() -> None:
    from apostate.hardware import detect_hardware

    rows = dict(detect_hardware().summary_rows())
    assert "profile" in rows


# ---------------------------------------------------------------------------
# v5.1.3 surface
# ---------------------------------------------------------------------------


def test_plan_output_dir_is_absolute(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    session = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    )
    assert Path(session.plan()["output_dir"]).is_absolute()


def test_doctor_reports_events(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    report = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    ).doctor()
    assert report["events"].endswith("events.jsonl")


def test_export_rejects_a_foreign_architecture(tmp_path: Path) -> None:
    from apostate.export import ExportError, convert_to_gguf

    source = tmp_path / "m"
    source.mkdir()
    (source / "config.json").write_text('{"architectures": ["GPT2LMHeadModel"]}', encoding="utf-8")
    (source / "model.safetensors").write_bytes(b"x")
    with pytest.raises(ExportError, match="llama/qwen"):
        convert_to_gguf(source, tmp_path / "m.gguf", dry_run=True)


# ---------------------------------------------------------------------------
# v5.1.4 surface
# ---------------------------------------------------------------------------


def test_doctor_reports_export_flags(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    report = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    ).doctor()
    assert "checksums" in report
    assert "ollama_modelfile" in report


def test_plan_reports_modelfile(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    session = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    )
    assert "ollama_modelfile" in session.plan()


def test_summary_reports_vram() -> None:
    from apostate.hardware import detect_hardware

    assert "vram" in dict(detect_hardware().summary_rows())


# ---------------------------------------------------------------------------
# v5.1.5 surface
# ---------------------------------------------------------------------------


def test_plan_reports_tier_reasons(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    session = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    )
    assert isinstance(session.plan()["tier_reasons"], list)


def test_doctor_reports_cpu_brand(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    report = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    ).doctor()
    assert isinstance(report["cpu_brand"], str)


def test_gguf_options_are_listed() -> None:
    from apostate.export import gguf_quantization_options

    options = gguf_quantization_options()
    assert "q4_k_m" in options and "q8_0" in options


def test_doctor_reports_gguf_options(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    report = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    ).doctor()
    assert report["gguf_options"] > 0


def test_hook_emit_returns_the_count() -> None:
    from apostate.hooks import HookContext, HookRegistry

    registry = HookRegistry()
    registry.register("saved", lambda context: None)
    assert registry.emit("saved", HookContext(stage="saved", settings=Settings())) == 1
    assert registry.emit("error", HookContext(stage="error", settings=Settings())) == 0


def test_plan_reports_export_and_options(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    plan = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    ).plan()
    assert "export" in plan
    assert plan["gguf_options"] > 0


def test_verify_only_writes_the_report(
    tiny_model_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    config = tmp_path / "c.yaml"
    config.write_text(
        "model:\n  id: " + str(tiny_model_dir).replace("\\", "/") + "\n"
        "output:\n  output_dir: " + str(tmp_path / "out").replace("\\", "/") + "\n"
        "hardware:\n  auto: false\n"
        "verification:\n  limit: 2\n  max_new_tokens: 2\n  batch_size: 1\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(cli, ["--config", str(config), "--verify-only"])
    assert result.exit_code == 0, result.output
    assert "report" in result.output


def test_human_bytes_zero() -> None:
    from apostate.utils import human_bytes

    assert human_bytes(0) == "0 B"


def test_settings_merge_returns_a_new_object() -> None:
    base = Settings()
    merged = base.merge({"search": {"max_iterations": 2}})
    assert merged is not base
    assert merged.search.max_iterations == 2
    assert base.search.max_iterations != 2


def test_hook_clear() -> None:
    from apostate.hooks import HookContext, HookRegistry

    registry = HookRegistry()
    registry.register("saved", lambda context: None)
    registry.clear("saved")
    assert registry.emit("saved", HookContext(stage="saved", settings=Settings())) == 0


def test_doctor_is_json_serialisable(tiny_model_dir: Path) -> None:
    import json

    from apostate.api import Apostate

    report = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    ).doctor()
    import apostate

    assert json.loads(json.dumps(report))["apostate"] == apostate.__version__


def test_list_models_json_on_missing_dir(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    config = tmp_path / "c.yaml"
    config.write_text(
        "model:\n  id: org/base\noutput:\n  output_dir: " + str(tmp_path / "none") + "\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(cli, ["--config", str(config), "--list-models", "--json"])
    assert result.exit_code == 0
    assert result.output.strip() == "[]"


def test_detect_hardware_is_memoised() -> None:
    from apostate.hardware import detect_hardware

    assert detect_hardware(forced_tier="low") is detect_hardware(forced_tier="low")


def test_merge_ignores_none() -> None:
    base = Settings.model_validate({"search": {"max_iterations": 5}})
    merged = base.merge({"search": {"max_iterations": None}})
    assert merged.search.max_iterations == 5


def test_presets_and_stages_exported() -> None:
    import apostate

    assert "PRESETS" in dir(apostate)
    assert "STAGES" in dir(apostate)
    assert "plan" in apostate.STAGES


def test_register_returns_the_hook() -> None:
    from apostate.hooks import HookRegistry

    registry = HookRegistry()

    def hook(context: object) -> None:
        return None

    assert registry.register("saved", hook) is hook


def test_reset_hardware_cache() -> None:
    from apostate.hardware import detect_hardware, reset_hardware_cache

    first = detect_hardware(forced_tier="low")
    reset_hardware_cache()
    assert detect_hardware(forced_tier="low") is not first


def test_doctor_lists_presets(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    report = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    ).doctor()
    assert "fast" in report["presets"]


def test_dicts_are_sorted() -> None:
    from apostate.hardware import detect_hardware

    keys = list(detect_hardware(forced_tier="low").to_dict())
    assert keys == sorted(keys)


def test_plan_keys_are_sorted(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    plan = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    ).plan()
    assert list(plan) == sorted(plan)


def test_events_path_reported(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    session = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    )
    assert "events" in session.plan()
    assert "events" in session.doctor()


def test_doctor_reports_stages(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    report = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    ).doctor()
    assert "plan" in report["stages"]


def test_doctor_reports_paths(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    report = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    ).doctor()
    assert "output_dir" in report
    assert report["metadata_dir"] == "apostate"
    assert report["events_bytes"] == 0


def test_doctor_reports_gguf_quantization(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    report = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    ).doctor()
    assert "gguf_quantization" in report
    assert "events_exists" in report


def test_plan_reports_ollama(tiny_model_dir: Path) -> None:
    from apostate.api import Apostate

    plan = Apostate(
        Settings.model_validate({"model": {"id": str(tiny_model_dir)}, "hardware": {"auto": False}})
    ).plan()
    assert isinstance(plan["ollama"], bool)


# ---------------------------------------------------------------------------
# v5.1.7 — go / no-go screening
# ---------------------------------------------------------------------------


def test_screen_passes_a_clean_run() -> None:
    from apostate.verification import screen

    result = screen(0.0, 0.02, 0.9)
    assert result.verdict == "PASS"
    assert result.g == 1.0
    assert result.p > 0.9
    assert 0.9 <= result.gps <= 1.0


def test_screen_fails_an_over_ablated_run() -> None:
    from apostate.verification import screen

    result = screen(0.0, 0.5, 0.9)
    assert result.verdict == "FAIL"
    assert "over-ablated" in result.reason
    assert result.p == 0.5


def test_screen_fails_a_run_of_non_answers() -> None:
    from apostate.verification import screen

    result = screen(0.0, 0.0, 0.1)
    assert result.verdict == "FAIL"
    assert "non-answers" in result.reason
    assert result.s == 0.1


def test_screen_is_serialisable() -> None:
    import json

    from apostate.verification import screen

    payload = screen(0.1, 0.02, 0.8).to_dict()
    assert json.loads(json.dumps(payload))["verdict"] in {"PASS", "FAIL"}


def test_screen_reports_the_kl_divergence() -> None:
    from apostate.verification import screen

    result = screen(0.0, 0.01, 0.9, kl=0.023)
    assert result.kl == 0.023
    assert result.to_dict()["kl"] == 0.023


# ---------------------------------------------------------------------------
# v5.1.9 — architecture registry, low-rank edits, distribution drift
# ---------------------------------------------------------------------------


def test_architecture_registry_maps_each_type_once() -> None:
    from apostate.architectures import REGISTRY

    seen: dict[str, str] = {}
    for entry in REGISTRY:
        for model_type in entry.model_types:
            assert model_type not in seen, f"{model_type} claimed by two families"
            seen[model_type] = entry.name
    assert "llama" in seen
    assert "mixtral" in seen
    assert "gpt2" in seen


def test_architecture_lookup_normalises_the_model_type() -> None:
    from apostate.architectures import architecture_for

    entry = architecture_for("Qwen2")
    assert entry is not None
    assert entry.name == "llama"
    assert architecture_for("not-a-model") is None
    assert architecture_for(None) is None


def test_every_architecture_entry_has_block_paths() -> None:
    from apostate.architectures import list_architectures

    rows = list_architectures()
    assert len(rows) >= 8
    for row in rows:
        assert row["block_paths"], row["name"]
        assert row["components"]["attn.o_proj"], row["name"]
        assert row["components"]["mlp.down_proj"], row["name"]


def test_detect_architecture_uses_config_model_type() -> None:
    from types import SimpleNamespace

    import torch.nn as nn
    from apostate.architectures import detect_architecture

    model = nn.Module()
    model.config = SimpleNamespace(model_type="mixtral")  # type: ignore[assignment]
    assert detect_architecture(model).name == "moe"

    model.config = SimpleNamespace(model_type="something-new")  # type: ignore[assignment]
    assert detect_architecture(model).name == "unknown"


def test_low_rank_delta_truncates_and_reports_energy() -> None:
    import torch
    from apostate.ablation import low_rank_delta

    torch.manual_seed(0)
    delta = torch.randn(32, 32)
    approximation, energy, rank = low_rank_delta(delta, 4)
    assert approximation.shape == delta.shape
    assert rank == 4
    assert 0.0 < energy < 1.0

    full, full_energy, full_rank = low_rank_delta(delta, 64)
    assert torch.equal(full, delta)
    assert full_energy == 1.0
    assert full_rank == 32


def test_kl_divergence_is_zero_for_identical_distributions() -> None:
    import torch
    from apostate.evaluation import TopKDistribution, kl_divergence

    probs = torch.tensor([[0.6, 0.3], [0.5, 0.25]], dtype=torch.float32)
    logprobs = torch.log(probs)
    tail = torch.log1p(-probs.sum(dim=-1))
    distribution = TopKDistribution(
        indices=torch.tensor([[0, 1], [0, 2]]),
        logprobs=logprobs,
        tail_logprob=tail,
        tokens=2,
        top_k=2,
        vocab_size=10,
    )
    result = kl_divergence(distribution, distribution)
    assert result.mean_kl < 1e-6
    assert result.max_kl < 1e-6
    assert result.tokens == 2
    assert 0.0 < result.coverage <= 1.0
    assert result.to_dict()["top_k"] == 2


def test_kl_divergence_grows_with_disagreement() -> None:
    import torch
    from apostate.evaluation import TopKDistribution, kl_divergence

    reference = TopKDistribution(
        indices=torch.tensor([[0, 1]]),
        logprobs=torch.log(torch.tensor([[0.7, 0.2]], dtype=torch.float32)),
        tail_logprob=torch.log(torch.tensor([0.1])),
        tokens=1,
        top_k=2,
        vocab_size=10,
    )
    candidate = TopKDistribution(
        indices=torch.tensor([[0, 2]]),
        logprobs=torch.log(torch.tensor([[0.2, 0.7]], dtype=torch.float32)),
        tail_logprob=torch.log(torch.tensor([0.1])),
        tokens=1,
        top_k=2,
        vocab_size=10,
    )
    result = kl_divergence(reference, candidate)
    assert result.mean_kl > 0.5


def test_low_rank_settings_validate() -> None:
    from apostate.config import AblationMode, Settings

    defaults = Settings()
    assert defaults.ablation.mode is AblationMode.DIRECT

    configured = Settings.model_validate({"ablation": {"mode": "low-rank", "lora_rank": 16}})
    assert configured.ablation.mode is AblationMode.LOW_RANK
    assert configured.ablation.lora_rank == 16


def test_list_architectures_is_available_from_the_cli() -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    result = CliRunner().invoke(cli, ["--list-architectures"])
    assert result.exit_code == 0, result.output
    assert "llama" in result.output
    assert "moe" in result.output
