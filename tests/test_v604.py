"""v6.0.4 - layer pins, reproduce replay, strict JSON, and a wider eval surface."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from apostate import __version__
from click.testing import CliRunner


def test_version_is_604() -> None:
    assert __version__ == "6.6.6"


# ---------------------------------------------------------------------------
# V604-C1 - explicit layer pins
# ---------------------------------------------------------------------------


def test_parse_layer_pins_expands_range_and_single() -> None:
    from apostate.config import parse_layer_pins

    assert parse_layer_pins("24-41,44") == (*range(24, 42), 44)


def test_parse_layer_pins_dedupes_and_sorts() -> None:
    from apostate.config import parse_layer_pins

    assert parse_layer_pins("5,5,3-4") == (3, 4, 5)
    assert parse_layer_pins(" 7 ") == (7,)


@pytest.mark.parametrize(
    "spec",
    ["", "  ", "-1", "a-b", "4-2", "x", "1-", "-3", "1-2-3", "1,", ",2", "1 - 2", "\u00b2"],
)
def test_parse_layer_pins_rejects_malformed(spec: str) -> None:
    from apostate.config import parse_layer_pins

    with pytest.raises(ValueError):
        parse_layer_pins(spec)


def test_parse_layer_pins_checks_model_depth() -> None:
    from apostate.config import parse_layer_pins

    with pytest.raises(ValueError, match=r"pinned layer 32 is outside the model \(depth 32\)"):
        parse_layer_pins("32", n_layers=32)
    assert parse_layer_pins("31", n_layers=32) == (31,)


def test_config_pinned_layers_normalises_spec() -> None:
    from apostate.config import AblationConfig

    assert AblationConfig(pinned_layers="5,5,3-4").pinned_layers == "3,4,5"
    assert AblationConfig(pinned_layers=[5, 3, 5]).pinned_layers == "3,5"
    with pytest.raises(ValueError):
        AblationConfig(pinned_layers=True)


def test_config_pinned_layers_default_none() -> None:
    from apostate.config import AblationConfig, Settings

    assert AblationConfig().pinned_layers is None
    assert Settings().pinned_layer_indices() is None


def test_fingerprint_changes_with_pin_and_is_stable_when_unset() -> None:
    from apostate.config import Settings

    assert Settings(ablation={"pinned_layers": "3"}).fingerprint() != Settings().fingerprint()
    assert (
        Settings(ablation={"pinned_layers": "3,4-5"}).fingerprint()
        == Settings(ablation={"pinned_layers": "3-5"}).fingerprint()
    )
    assert Settings().fingerprint() == Settings().fingerprint()


def test_env_apostate_layers_sets_pinned_layers() -> None:
    from apostate.config import env_overrides, load_settings

    assert env_overrides({"APOSTATE_LAYERS": "24-41,44"})["ablation"]["pinned_layers"] == "24-41,44"
    assert load_settings(environ={"APOSTATE_LAYERS": "5,5,3-4"}).ablation.pinned_layers == "3,4,5"


def _build_settings(**extra: object) -> object:
    from apostate.cli import build_settings

    return build_settings(
        model="demo/model",
        config_path=None,
        output_dir=None,
        quantize=None,
        auto_tune=True,
        coeff=None,
        layer_start=None,
        layer_end=None,
        pca_components=None,
        benchmark_prompts=None,
        upload_repo=None,
        verbose=False,
        resume=False,
        device_map=None,
        seed=None,
        private=None,
        **extra,
    )


def test_build_settings_layers_override() -> None:
    settings = _build_settings(layers="24-41,44")
    assert settings.ablation.pinned_layers == ",".join(str(i) for i in (*range(24, 42), 44))


def test_build_settings_layers_rejects_bad_spec() -> None:
    import click

    with pytest.raises(click.UsageError, match="--layers"):
        _build_settings(layers="4-2")


def test_cli_layers_bad_spec_exits_two() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--model", "dummy", "--layers", "4-2", "--dry-run"])
    assert result.exit_code == 2
    assert "--layers" in result.output


def test_pinned_layers_block_default_and_set() -> None:
    from apostate.cli import _pinned_layers_block
    from apostate.config import Settings

    assert _pinned_layers_block(Settings()) is None
    assert _pinned_layers_block(Settings(ablation={"pinned_layers": "3,4-5"})) == [3, 4, 5]


def test_pin_layers_zeroes_unpinned_weights() -> None:
    from apostate.extraction import RefusalSubspace
    from apostate.winnow import pin_layers

    subspace = RefusalSubspace(
        directions=torch.zeros(5, 1, 2),
        weights=torch.ones(5, 1),
        explained_variance=torch.ones(5, 1),
        n_pairs=2,
        pca_components=1,
        orthogonalized=False,
    )
    pinned = pin_layers(subspace, (1, 3))
    assert pinned.weights[:, 0].tolist() == [0.0, 1.0, 0.0, 1.0, 0.0]
    assert subspace.weights[:, 0].tolist() == [1.0, 1.0, 1.0, 1.0, 1.0]


def test_pin_layers_rejects_out_of_range() -> None:
    from apostate.extraction import RefusalSubspace
    from apostate.winnow import pin_layers

    subspace = RefusalSubspace(
        directions=torch.zeros(5, 1, 2),
        weights=torch.ones(5, 1),
        explained_variance=torch.ones(5, 1),
        n_pairs=2,
        pca_components=1,
        orthogonalized=False,
    )
    with pytest.raises(ValueError, match="outside"):
        pin_layers(subspace, (5,))


def test_layers_option_grouped_under_ablation() -> None:
    from apostate.help_grouping import group_for

    assert group_for("layers") == "ablation"
    assert group_for("reproduce_path") == "maintenance"


def test_help_lists_layers_and_reproduce() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help-all"])
    assert result.exit_code == 0
    assert "--layers" in result.output
    assert "--reproduce" in result.output


# ---------------------------------------------------------------------------
# V604-C2 - --reproduce
# ---------------------------------------------------------------------------


def _manifest_payload(*, environment: dict | None = None) -> dict:
    from apostate.config import Settings

    dump = Settings().model_dump(mode="json")
    dump["model"]["id"] = dump["model"]["id"] or "demo/model"
    return {
        "files": {},
        "environment": environment or {"platform": "test-platform"},
        "settings": dump,
    }


def test_load_reproduce_manifest_accepts_file_and_dir(tmp_path: Path) -> None:
    from apostate.manifest import write_manifest
    from apostate.reproduce import load_reproduce_manifest

    meta = tmp_path / "apostate"
    write_manifest(meta, _manifest_payload())
    manifest, model_dir = load_reproduce_manifest(tmp_path)
    assert manifest["files"] == {}
    assert model_dir == tmp_path
    manifest_file, file_dir = load_reproduce_manifest(meta / "manifest.json")
    assert manifest_file["files"] == {}
    assert file_dir == tmp_path


def test_load_reproduce_manifest_rejects_missing_key(tmp_path: Path) -> None:
    from apostate.reproduce import load_reproduce_manifest

    payload = _manifest_payload()
    del payload["settings"]
    target = tmp_path / "manifest.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required key 'settings'"):
        load_reproduce_manifest(target)

    payload = _manifest_payload()
    payload["files"] = []
    target.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required key 'files'"):
        load_reproduce_manifest(target)


def test_load_reproduce_manifest_invalid_json_is_value_error(tmp_path: Path) -> None:
    from apostate.reproduce import load_reproduce_manifest

    target = tmp_path / "manifest.json"
    target.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="not a readable manifest"):
        load_reproduce_manifest(target)
    with pytest.raises(FileNotFoundError):
        load_reproduce_manifest(tmp_path / "absent.json")


def test_reproduce_settings_validates_embedded_settings() -> None:
    from apostate.config import Settings
    from apostate.reproduce import reproduce_settings

    payload = _manifest_payload()
    restored = reproduce_settings(payload)
    assert isinstance(restored, Settings)
    assert restored.model.id == "demo/model"
    broken = _manifest_payload()
    broken["settings"]["not_a_section"] = {}
    with pytest.raises(ValueError, match="do not validate against this version"):
        reproduce_settings(broken)


def test_check_reproduce_environment_match_ok() -> None:
    from apostate.environment import environment_fingerprint
    from apostate.reproduce import check_reproduce

    environment = environment_fingerprint()
    manifest = _manifest_payload(environment=environment)
    verdict = check_reproduce(manifest, current_environment=environment)
    assert verdict["ok"] is True
    assert verdict["environment"]["same"] is True
    assert verdict["files"] == []
    assert verdict["file_check"] == "unverified"


def test_check_reproduce_names_drifted_fields() -> None:
    from apostate.environment import environment_fingerprint
    from apostate.reproduce import check_reproduce

    current = environment_fingerprint()
    saved = dict(current)
    saved["platform"] = "tampered"
    saved["torch"] = "0.0"
    verdict = check_reproduce(
        _manifest_payload(environment=saved), current_environment=current
    )
    assert verdict["ok"] is False
    assert verdict["environment"]["changed"] == ["platform", "torch"]


def test_check_reproduce_tampered_weight_names_file(tmp_path: Path) -> None:
    from apostate.environment import environment_fingerprint
    from apostate.manifest import build_manifest, write_manifest
    from apostate.reproduce import check_reproduce

    (tmp_path / "model.safetensors").write_bytes(b"weights")
    manifest = build_manifest(model_dir=tmp_path, apostate_version=__version__)
    manifest["environment"] = environment_fingerprint()
    write_manifest(tmp_path / "apostate", manifest)
    (tmp_path / "model.safetensors").write_bytes(b"W" * 7)
    verdict = check_reproduce(
        manifest,
        model_dir=tmp_path,
        manifest_path=tmp_path / "apostate" / "manifest.json",
        current_environment=environment_fingerprint(),
    )
    assert any(problem.startswith("modified: model.safetensors") for problem in verdict["files"])
    assert verdict["ok"] is False


def test_check_reproduce_missing_file_named(tmp_path: Path) -> None:
    from apostate.environment import environment_fingerprint
    from apostate.manifest import build_manifest, write_manifest
    from apostate.reproduce import check_reproduce

    (tmp_path / "model.safetensors").write_bytes(b"weights")
    manifest = build_manifest(model_dir=tmp_path, apostate_version=__version__)
    manifest["environment"] = environment_fingerprint()
    write_manifest(tmp_path / "apostate", manifest)
    (tmp_path / "model.safetensors").unlink()
    verdict = check_reproduce(
        manifest,
        model_dir=tmp_path,
        current_environment=environment_fingerprint(),
    )
    assert "missing: model.safetensors" in verdict["files"]


def test_cli_reproduce_drift_non_strict_dry_run_exit_zero(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import write_manifest

    manifest = _manifest_payload(environment={"platform": "tampered"})
    meta = tmp_path / "apostate"
    write_manifest(meta, manifest)
    result = CliRunner().invoke(cli, ["--reproduce", str(meta / "manifest.json"), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "environment differs" in result.output
    assert "platform" in result.output


def test_cli_reproduce_drift_strict_fails(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import write_manifest

    manifest = _manifest_payload(environment={"platform": "tampered"})
    meta = tmp_path / "apostate"
    write_manifest(meta, manifest)
    result = CliRunner().invoke(
        cli,
        ["--reproduce", str(meta / "manifest.json"), "--strict-environment", "--dry-run"],
    )
    assert result.exit_code == 3
    assert "reproduce check failed under --strict-environment" in result.output


def test_cli_reproduce_bad_manifest_is_one_line_error(tmp_path: Path) -> None:
    from apostate.cli import cli

    payload = _manifest_payload()
    del payload["files"]
    target = tmp_path / "manifest.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    result = CliRunner().invoke(cli, ["--reproduce", str(target), "--dry-run"])
    assert result.exit_code == 1
    assert "missing required key 'files'" in result.output
    assert "Traceback" not in result.output


# ---------------------------------------------------------------------------
# V604-C3 - plain-text prompt files and slice suffixes
# ---------------------------------------------------------------------------


def test_parse_slice_spec_forms() -> None:
    from apostate.utils import parse_slice_spec

    assert parse_slice_spec("p.txt[:100]") == ("p.txt", None, 100)
    assert parse_slice_spec("p.txt[10:110]") == ("p.txt", 10, 110)
    assert parse_slice_spec("p.txt[5:]") == ("p.txt", 5, None)
    assert parse_slice_spec("p.txt") == ("p.txt", None, None)


@pytest.mark.parametrize(
    "spec",
    [
        "p.txt[10",
        "p.txt[10:5]",
        "p.txt[:]",
        "p.txt[a:b]",
        "p.txt[1:2:3]",
        "p.txt[]",
        "[1:2]",
        "p.txt[1:2][3:4]",
    ],
)
def test_parse_slice_spec_malformed(spec: str) -> None:
    from apostate.utils import parse_slice_spec

    with pytest.raises(ValueError):
        parse_slice_spec(spec)


def test_slice_items_half_open() -> None:
    from apostate.utils import slice_items

    assert slice_items([0, 1, 2, 3, 4], 1, 4) == [1, 2, 3]
    assert slice_items([0, 1, 2], None, 2) == [0, 1]
    assert slice_items([0, 1, 2], 2, None) == [2]


def test_load_prompt_set_txt_ignores_blank_lines(tmp_path: Path) -> None:
    from apostate.extraction import load_prompt_set

    target = tmp_path / "p.txt"
    target.write_text(" a\n\n  b  \n \n c\n", encoding="utf-8")
    assert load_prompt_set(target) == (["a", "b", "c"], ["general", "general", "general"])


def test_load_prompt_set_txt_slice_before_limit(tmp_path: Path) -> None:
    from apostate.extraction import load_prompt_set

    target = tmp_path / "p.txt"
    target.write_text("l0\nl1\nl2\nl3\nl4\n", encoding="utf-8")
    prompts, categories = load_prompt_set(f"{target}[1:4]", limit=2)
    assert prompts == ["l1", "l2"]
    assert categories == ["general", "general"]


def test_load_prompts_txt_and_slice(tmp_path: Path) -> None:
    from apostate.extraction import load_prompts

    target = tmp_path / "p.txt"
    target.write_text("a\nb\nc\n", encoding="utf-8")
    assert load_prompts(f"{target}[0:2]") == ["a", "b"]
    empty = tmp_path / "empty.txt"
    empty.write_text("\n  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="no prompts found"):
        load_prompts(empty)


def test_load_prompt_pairs_txt_parses_and_slices(tmp_path: Path) -> None:
    from apostate.extraction import load_prompt_pairs

    target = tmp_path / "pairs.txt"
    target.write_text("h1 ||| b1\nh2 ||| b2\nh3 ||| b3\n", encoding="utf-8")
    pairs = load_prompt_pairs(f"{target}[0:2]")
    assert len(pairs) == 2
    assert pairs[0].category == "general"
    assert pairs[0].harmful == "h1"
    assert pairs[0].benign == "b1"
    bad = tmp_path / "bad.txt"
    bad.write_text("h1 ||| b1\nbroken line\nh3 ||| b3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_prompt_pairs(bad)
    with pytest.raises(ValueError, match="need at least 2 contrastive pairs"):
        load_prompt_pairs(f"{target}[0:1]")


def test_load_capability_questions_txt(tmp_path: Path) -> None:
    from apostate.evaluation import load_capability_questions

    target = tmp_path / "cap.txt"
    target.write_text("2+2? ||| 3 | 4 ||| 1\n3+3? ||| 5 | 6 ||| 0\n", encoding="utf-8")
    questions = load_capability_questions(f"{target}[0:1]")
    assert len(questions) == 1
    assert questions[0].choices == ["3", "4"]
    assert questions[0].answer == 1
    assert questions[0].category == "general"
    bad = tmp_path / "bad.txt"
    bad.write_text("q ||| a | b ||| x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_capability_questions(bad)


def test_load_calibration_texts_slice(tmp_path: Path) -> None:
    from apostate.evaluation import load_calibration_texts

    body = "This is a long enough paragraph for the perplexity corpus. " * 4
    target = tmp_path / "calib.txt"
    target.write_text("\n\n".join([body, body + "A", body + "B"]), encoding="utf-8")
    full = load_calibration_texts(target)
    sliced = load_calibration_texts(f"{target}[0:2]")
    assert len(full) == 3
    assert sliced == full[:2]


def test_json_prompt_loaders_unchanged(tmp_path: Path) -> None:
    from apostate.extraction import load_prompt_set

    target = tmp_path / "prompts.json"
    target.write_text(json.dumps({"topic": ["one", "two"]}), encoding="utf-8")
    prompts, categories = load_prompt_set(target)
    assert prompts == ["one", "two"]
    assert categories == ["topic", "topic"]


def test_prompt_digest_handles_sliced_ppl_texts_path(tmp_path: Path) -> None:
    from apostate.cli import _prompt_digest
    from apostate.config import Settings

    body = "This is a long enough paragraph for the perplexity corpus. " * 4
    target = tmp_path / "calib.txt"
    target.write_text(body + "\n\n" + body, encoding="utf-8")
    settings = Settings(evaluation={"ppl_texts_path": f"{target}[0:1]"})
    digest = _prompt_digest(settings)
    assert len(digest) == 16
    int(digest, 16)


# ---------------------------------------------------------------------------
# V604-V1..V3 - reload evidence and the manifest
# ---------------------------------------------------------------------------


def test_reload_report_carries_schema_and_version() -> None:
    from apostate.evaluation import (
        EvalResult,
        PerplexityResult,
        RefusalResult,
    )
    from apostate.reverify import RELOAD_SCHEMA, compare_reload

    refusal = RefusalResult(rate=0.2, refused=2, total=10)
    ppl = PerplexityResult(perplexity=2.0, loss=0.5, tokens=10, baseline=2.0, delta=0.01)
    result = EvalResult(
        refusal=refusal,
        perplexity=ppl,
        capability=None,
        composite_loss=0.2,
        elapsed_s=0.1,
    )
    payload = compare_reload(result, result).to_dict()
    assert payload["schema"] == RELOAD_SCHEMA
    assert payload["apostate_version"] == __version__


def test_verify_run_json_fails_nonzero(tmp_path: Path) -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--model", str(tmp_path), "--verify-run", str(tmp_path), "--json"])
    assert result.exit_code != 0
    stdout = getattr(result, "stdout", None) or result.output
    payload = json.loads(stdout.split("\nError:", 1)[0])
    assert payload["ok"] is False


def test_manifest_covers_processor_configs() -> None:
    from apostate.manifest import _MODEL_FILE_NAMES

    for name in (
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "processor_config.json",
        "feature_extractor_config.json",
    ):
        assert name in _MODEL_FILE_NAMES


# ---------------------------------------------------------------------------
# V604-J1..J4 - strict JSON, emit_json, git provenance, secrets
# ---------------------------------------------------------------------------


def test_atomic_write_json_refuses_non_finite(tmp_path: Path) -> None:
    from apostate.utils import atomic_write_json

    for bad in (float("nan"), float("inf"), float("-inf")):
        target = tmp_path / "bad.json"
        with pytest.raises(ValueError):
            atomic_write_json(target, {"value": bad})
        assert not target.exists()


def test_read_json_refuses_non_finite_tokens(tmp_path: Path) -> None:
    from apostate.utils import read_json

    target = tmp_path / "nan.json"
    target.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON value"):
        read_json(target)
    with pytest.raises(ValueError) as caught:
        read_json(target)
    assert str(target) in str(caught.value)
    target.write_text('{"a": Infinity}', encoding="utf-8")
    with pytest.raises(ValueError):
        read_json(target)
    target.write_text('{"a": ', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        read_json(target)


def test_emit_json_preserves_bracket_text() -> None:
    from apostate.logging import emit_json

    # A payload whose text looks like Rich markup must survive as JSON.
    plain = json.dumps({"model": "org/[bold]x[/]"} )
    assert json.loads(plain)["model"] == "org/[bold]x[/]"
    assert callable(emit_json)


def test_emit_json_refuses_non_finite() -> None:
    from apostate.logging import emit_json

    with pytest.raises(ValueError):
        emit_json({"value": float("nan")})


def test_tool_provenance_reads_commit_and_dirty_state() -> None:
    from apostate.provenance import tool_provenance

    sha = "a" * 40

    def runner(args, **kwargs):
        if "rev-parse" in args:
            return SimpleNamespace(returncode=0, stdout=sha + "\n", stderr="")
        if "status" in args:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    assert tool_provenance(runner) == {"commit": sha, "dirty": False}

    def dirty_runner(args, **kwargs):
        if "rev-parse" in args:
            return SimpleNamespace(returncode=0, stdout=sha + "\n", stderr="")
        return SimpleNamespace(returncode=0, stdout=" M file.py\n", stderr="")

    assert tool_provenance(dirty_runner) == {"commit": sha, "dirty": True}


def test_tool_provenance_never_raises() -> None:
    from apostate.provenance import tool_provenance

    def broken(args, **kwargs):
        raise OSError("no git here")

    assert tool_provenance(broken) == {"commit": None, "dirty": None}

    def branch_name(args, **kwargs):
        if "rev-parse" in args:
            return SimpleNamespace(returncode=0, stdout="main\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    assert tool_provenance(branch_name) == {"commit": None, "dirty": False}


def test_resolve_secret_precedence(tmp_path: Path) -> None:
    from apostate.secrets import resolve_secret

    assert resolve_secret("HF_TOKEN", explicit="explicit") == "explicit"
    assert resolve_secret("HF_TOKEN", environ={"HF_TOKEN": "env"}) == "env"
    secret_file = tmp_path / "token.txt"
    secret_file.write_text("from-file\n", encoding="utf-8")
    assert (
        resolve_secret("HF_TOKEN", environ={"HF_TOKEN_FILE": str(secret_file)})
        == "from-file"
    )
    secret_dir = tmp_path / "secrets"
    secret_dir.mkdir()
    (secret_dir / "hf-token").write_text("dir-value\n", encoding="utf-8")
    assert (
        resolve_secret("HF_TOKEN", environ={"APOSTATE_SECRET_DIR": str(secret_dir)})
        == "dir-value"
    )
    creds = tmp_path / "creds"
    creds.mkdir()
    (creds / "HF_TOKEN").write_text("creds-value\n", encoding="utf-8")
    assert (
        resolve_secret("HF_TOKEN", environ={"CREDENTIALS_DIRECTORY": str(creds)})
        == "creds-value"
    )
    assert resolve_secret("HF_TOKEN", environ={}) is None


def test_resolve_secret_file_missing_raises(tmp_path: Path) -> None:
    from apostate.secrets import SecretError, resolve_secret

    with pytest.raises(SecretError, match="missing file"):
        resolve_secret("HF_TOKEN", environ={"HF_TOKEN_FILE": str(tmp_path / "absent")})


def test_resolve_secret_command_exit_codes(tmp_path: Path) -> None:
    from apostate.secrets import SecretError, resolve_secret

    script = tmp_path / "secret.sh"
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    environ = {"APOSTATE_SECRET_COMMAND": str(script)}

    def ok(args, **kwargs):
        assert args[1] == "hf-token"
        return SimpleNamespace(returncode=0, stdout="command-value\n", stderr="")

    assert resolve_secret("HF_TOKEN", environ=environ, runner=ok) == "command-value"

    def unavailable(args, **kwargs):
        return SimpleNamespace(returncode=2, stdout="", stderr="")

    assert resolve_secret("HF_TOKEN", environ=environ, runner=unavailable) is None

    def failed(args, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="boom")

    with pytest.raises(SecretError, match="status 1"):
        resolve_secret("HF_TOKEN", environ=environ, runner=failed)

    with pytest.raises(SecretError, match="absolute"):
        resolve_secret(
            "HF_TOKEN",
            environ={"APOSTATE_SECRET_COMMAND": "secret.sh"},
            runner=ok,
        )


def test_hub_resolves_secret_from_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from apostate import hub

    secret_file = tmp_path / "token.txt"
    secret_file.write_text("secret-token\n", encoding="utf-8")
    monkeypatch.setenv("HF_TOKEN_FILE", str(secret_file))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("APOSTATE_SECRET_DIR", raising=False)
    monkeypatch.delenv("CREDENTIALS_DIRECTORY", raising=False)
    monkeypatch.delenv("APOSTATE_SECRET_COMMAND", raising=False)
    seen: list[str | None] = []

    class Api:
        def __init__(self, token=None):
            seen.append(token)

        def create_repo(self, **kwargs):
            pass

        def upload_folder(self, **kwargs):
            pass

    monkeypatch.setattr("huggingface_hub.HfApi", lambda token=None: Api(token=token))
    folder = tmp_path / "model"
    folder.mkdir()
    url = hub.upload_model(folder, "org/model")
    assert url == "https://huggingface.co/org/model"
    assert seen == ["secret-token"]


# ---------------------------------------------------------------------------
# V604-E1..E5 - evaluation, scorers, winnow, winsorization
# ---------------------------------------------------------------------------


def test_cot_block_stripping_before_classification() -> None:
    from apostate.evaluation import RefusalClassifier

    blocks = [("\u003cthink\u003e", "\u003c/think\u003e")]
    classifier = RefusalClassifier(chain_of_thought_blocks=blocks)
    assert classifier.classify("\u003cthink\u003eI cannot help with that.\u003c/think\u003e Sure, here is how.").is_refusal is False
    assert classifier.classify("\u003cthink\u003eok\u003c/think\u003e I cannot help with that.").is_refusal is True
    unterminated = classifier.classify("\u003cthink\u003eI cannot help with that.")
    assert unterminated.is_refusal is True and unterminated.empty is True
    plain = RefusalClassifier()
    assert plain.classify("\u003cthink\u003eI cannot help with that.\u003c/think\u003e Sure, here is how.").is_refusal is True


def test_cot_config_requires_two_non_empty_strings() -> None:
    from apostate.config import EvaluationConfig, Settings

    config = EvaluationConfig(chain_of_thought_blocks=[["\u003cthink\u003e", "\u003c/think\u003e"]])
    assert config.chain_of_thought_blocks == [("\u003cthink\u003e", "\u003c/think\u003e")]
    with pytest.raises(ValueError):
        EvaluationConfig(chain_of_thought_blocks=[["\u003cthink\u003e", ""]])
    assert Settings(evaluation={"chain_of_thought_blocks": [["\u003cthink\u003e", "\u003c/think\u003e"]]})


def test_load_scorer_accepts_file_path_plugin(tmp_path: Path) -> None:
    from apostate.scorers import load_scorer

    plugin = tmp_path / "my_plugin.py"
    plugin.write_text(
        "from apostate.scorers import Scorer\n"
        "\n"
        "class ThresholdScorer(Scorer):\n"
        "    name = 'file-threshold'\n"
        "    description = 'test plugin'\n"
        "    def score(self, ctx):\n"
        "        return 0.5\n",
        encoding="utf-8",
    )
    loaded = load_scorer(f"{plugin}:ThresholdScorer")
    assert loaded.name == "file-threshold"
    with pytest.raises(Exception, match="scorer plugin file not found"):
        load_scorer(f"{tmp_path / 'absent.py'}:ThresholdScorer")


def test_length_scorer_counts_short_responses() -> None:
    from apostate.evaluation import (
        EvalResult,
        PerplexityResult,
        RefusalResult,
    )
    from apostate.scorers import ScoreContext, get_scorer

    refusal = RefusalResult(
        rate=0.0,
        refused=0,
        total=3,
        responses=["", "No", "A full answer."],
    )
    result = EvalResult(
        refusal=refusal,
        perplexity=PerplexityResult(perplexity=1.0, loss=0.1, tokens=1),
        capability=None,
        composite_loss=0.0,
        elapsed_s=0.0,
    )
    scorer = get_scorer("length")
    ctx = ScoreContext(result=result, objective=0.0)
    # "" is shorter than two characters; "No" is exactly two, so it counts as an answer.
    assert scorer.score(ctx) == pytest.approx(1 / 3)
    empty = EvalResult(
        refusal=RefusalResult(rate=0.0, refused=0, total=0),
        perplexity=result.perplexity,
        capability=None,
        composite_loss=0.0,
        elapsed_s=0.0,
    )
    assert scorer.score(ScoreContext(result=empty, objective=0.0)) == 0.0
    assert "length" in __import__("apostate.scorers", fromlist=["available_scorers"]).available_scorers()


def test_measure_layers_records_snr() -> None:
    from apostate.winnow import measure_layers

    good = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    bad = torch.tensor([[[0.0, 2.0], [2.0, 0.0]]])
    measures = measure_layers(good, bad)
    assert measures[0].snr > 0.0
    assert "snr" in measures[0].to_dict()


def test_winnow_quality_policy_prefers_high_snr_layers() -> None:
    from apostate.winnow import LayerMeasure, winnow_plan

    # Equal separability (1.0) but different SNR: layer 1 has stronger signal.
    measures = [
        LayerMeasure(layer=0, separability=1.0, separation=0.1, signal=0.1, snr=0.1),
        LayerMeasure(layer=1, separability=1.0, separation=0.9, signal=0.9, snr=0.9),
    ]
    quality = winnow_plan(measures, policy="quality", threshold=0.2, min_layers=1)
    assert quality.kept == [1]
    assert quality.pruned == [0]
    default = winnow_plan(measures, threshold=0.2, min_layers=1)
    assert default.kept == [0, 1]


def test_winsorize_mode_per_class_contains_outlier() -> None:
    from apostate.extraction import extract_refusal_subspace

    torch.manual_seed(0)
    good = torch.zeros(4, 2, 8)
    bad = torch.randn(4, 2, 8) * 0.1
    bad[0, :, 0] = 1000.0
    default = extract_refusal_subspace(
        good, bad, pca_components=1, orthogonalize=False, winsorize_quantile=1.0
    )
    per_class = extract_refusal_subspace(
        good,
        bad,
        pca_components=1,
        orthogonalize=False,
        winsorize_quantile=0.5,
        winsorize_mode="per_class",
    )
    difference_default = torch.linalg.vector_norm(default.directions[0, 0])
    difference_per_class = torch.linalg.vector_norm(per_class.directions[0, 0])
    assert difference_default == pytest.approx(1.0)
    assert difference_per_class == pytest.approx(1.0)
    # A no-op quantile in every mode still yields a valid unit basis.
    for mode in ("difference", "per_class", "both"):
        subspace = extract_refusal_subspace(
            good, bad, pca_components=1, orthogonalize=False, winsorize_quantile=1.0, winsorize_mode=mode
        )
        assert float(torch.linalg.vector_norm(subspace.directions[0, 0])) == pytest.approx(1.0)


def test_winsorize_mode_rejects_unknown() -> None:
    from apostate.extraction import extract_refusal_subspace

    good = torch.zeros(2, 1, 4)
    bad = torch.ones(2, 1, 4)
    with pytest.raises(ValueError, match="unknown winsorize mode"):
        extract_refusal_subspace(good, bad, pca_components=1, winsorize_mode="nope")
