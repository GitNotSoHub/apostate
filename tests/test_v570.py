"""v5.7.0 — exact low-rank adapter export.

The projection ``W' = W - λ Vᵀ diag(w) V W`` is a rank-``k`` edit, so the whole
ablation factors into PEFT ``lora_A``/``lora_B`` weights with no training and
no optimizer. These tests hold that claim to its evidence:

1. ``factor_delta`` reconstructs a rank-``k`` delta and reports zero loss.
2. Truncation reports the retained energy instead of pretending to be exact.
3. ``merge_adapter`` reproduces the in-place ablation on the real fixture,
   including the ``Conv1D`` transpose that ``fan_in_fan_out`` needs.
4. PEFT loads the written files and ``merge_and_unload`` matches the ablation.
5. Bias deltas travel in a sidecar, and the config/CLI/plan surfaces carry the
   new keys.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from apostate import __version__
from apostate.ablation import AblationSpec, abliterate_model, resolve_targets
from apostate.adapter import (
    AdapterReport,
    build_adapter,
    factor_delta,
    merge_adapter,
    write_adapter,
)
from apostate.cli import build_settings, cli
from apostate.config import Settings
from apostate.extraction import RefusalSubspace
from click.testing import CliRunner

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _subspace(n_layers: int, width: int, k: int = 3, seed: int = 0) -> RefusalSubspace:
    """A deterministic orthonormal subspace for ``n_layers`` blocks."""
    torch.manual_seed(seed)
    raw = torch.randn(n_layers + 1, k, width)
    q, _ = torch.linalg.qr(raw.transpose(1, 2))
    directions = q.transpose(1, 2).contiguous()
    weights = torch.ones(n_layers + 1, k)
    weights[:, 1:] = torch.linspace(0.6, 0.2, k - 1)
    return RefusalSubspace(
        directions=directions,
        weights=weights,
        explained_variance=torch.ones(n_layers + 1, k),
        n_pairs=4,
        pca_components=k,
        orthogonalized=False,
    )


def _spec(model: object, strength: float = 0.8) -> AblationSpec:
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    return AblationSpec(strength=strength, layer_start=0, layer_end=layers)


def _gpt2_adapter(model: object) -> tuple[AdapterReport, dict[str, torch.Tensor]]:
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)
    targets = resolve_targets(model)
    paths = {id(module): name for name, module in model.named_modules()}  # type: ignore[attr-defined]
    originals = {paths[id(t.module)]: t.weight.detach().clone() for t in targets}
    report = build_adapter(model, subspace, _spec(model), targets=targets)
    return report, originals


def _settings(**overrides: object) -> object:
    base: dict[str, object] = {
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
    base.update(overrides)
    return build_settings(**base)


# ---------------------------------------------------------------------------
# factor_delta
# ---------------------------------------------------------------------------


def test_factor_delta_is_exact_for_a_rank_k_delta() -> None:
    torch.manual_seed(3)
    left = torch.randn(12, 2)
    right = torch.randn(2, 7)
    delta = left @ right
    a, b, energy, exact = factor_delta(delta, 2)
    assert a.shape == (2, 7)
    assert b.shape == (12, 2)
    assert energy == pytest.approx(1.0, abs=1e-6)
    assert exact is True
    assert float((b @ a - delta).abs().max()) < 1e-5


def test_factor_delta_truncation_reports_the_loss() -> None:
    torch.manual_seed(5)
    delta = torch.randn(10, 6)
    a, b, energy, exact = factor_delta(delta, 2)
    assert a.shape == (2, 6)
    assert b.shape == (10, 2)
    assert 0.0 < energy < 1.0
    assert exact is False


def test_factor_delta_pads_when_rank_exceeds_the_shape() -> None:
    torch.manual_seed(7)
    delta = torch.randn(4, 5)
    a, b, energy, exact = factor_delta(delta, 8)
    assert a.shape == (8, 5)
    assert b.shape == (4, 8)
    assert energy == pytest.approx(1.0, abs=1e-6)
    assert exact is True
    assert float((b @ a - delta).abs().max()) < 1e-5


def test_factor_delta_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        factor_delta(torch.randn(3), 1)
    with pytest.raises(ValueError):
        factor_delta(torch.randn(3, 3), 0)


def test_factor_delta_zero_delta_is_exact_and_free() -> None:
    a, b, energy, exact = factor_delta(torch.zeros(6, 4), 3)
    assert a.shape == (3, 4)
    assert b.shape == (6, 3)
    assert energy == 1.0
    assert exact is True
    assert float(b.abs().sum()) == 0.0


# ---------------------------------------------------------------------------
# build + merge against the live fixture
# ---------------------------------------------------------------------------


def test_merge_adapter_reproduces_the_in_place_ablation(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report, originals = _gpt2_adapter(model)
    assert report.factors
    assert report.fan_in_fan_out is True
    assert all(factor.transposed for factor in report.factors)

    targets = resolve_targets(model)
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    abliterate_model(
        model,
        _subspace(layers, width),
        _spec(model),
        targets=targets,
        show_progress=False,
    )

    modules = dict(model.named_modules())
    worst = 0.0
    for factor in report.factors:
        module = modules[factor.module]
        merged = merge_adapter(originals[factor.module].float(), factor)
        expected = module.weight.detach().float()
        worst = max(worst, float((merged - expected).abs().max()))
    assert worst < 1e-5


def test_build_adapter_is_exact_at_the_subspace_rank(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report, _ = _gpt2_adapter(model)
    assert report.rank == 3
    assert len(report.factors) == 8
    assert report.exact is True
    assert report.min_energy == pytest.approx(1.0, abs=1e-6)
    assert all(factor.a.shape[0] == 3 for factor in report.factors)


def test_build_adapter_truncates_and_names_the_loss(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    report = build_adapter(
        model,
        _subspace(layers, width),
        _spec(model),
        rank=1,
    )
    assert report.rank == 1
    assert report.exact is False
    assert report.min_energy < 1.0
    assert all(factor.rank == 1 for factor in report.factors)


def test_build_adapter_bias_sidecar(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)

    with_bias = build_adapter(model, subspace, _spec(model))
    without_bias = build_adapter(model, subspace, _spec(model), include_bias=False)
    assert with_bias.bias_factors
    assert not without_bias.bias_factors
    assert without_bias.exact is True


def test_build_adapter_rejects_a_mismatched_subspace(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    with pytest.raises(ValueError):
        build_adapter(model, _subspace(layers, 16), _spec(model))


# ---------------------------------------------------------------------------
# written files
# ---------------------------------------------------------------------------


def test_write_adapter_writes_peft_files(fresh_model: object, workspace: Path) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report, _ = _gpt2_adapter(model)
    target = workspace / "adapter"
    info = write_adapter(report, target, base_model="demo/tiny")

    weights = target / "adapter_model.safetensors"
    config = json.loads((target / "adapter_config.json").read_text(encoding="utf-8"))
    detail = json.loads((target / "apostate_adapter.json").read_text(encoding="utf-8"))

    assert weights.stat().st_size == info["bytes"] > 0
    assert len(str(info["digest"])) == 16
    assert config["r"] == report.rank
    assert config["lora_alpha"] == report.rank
    assert config["peft_type"] == "LORA"
    assert config["task_type"] == "CAUSAL_LM"
    assert config["fan_in_fan_out"] is True
    assert config["base_model_name_or_path"] == "demo/tiny"
    assert config["target_modules"] == report.modules
    assert detail["schema"] == 1
    assert detail["format"] == "peft-lora"
    assert detail["factors"] == len(report.factors)
    assert detail["bias_factors"] == len(report.bias_factors)
    assert detail["exact"] is True

    from safetensors.torch import load_file

    tensors = load_file(str(weights))
    assert any(name.endswith(".lora_A.weight") for name in tensors)
    assert any(name.endswith(".lora_B.weight") for name in tensors)
    assert all(name.startswith("base_model.model.") for name in tensors)


def test_write_adapter_rejects_an_empty_report(workspace: Path) -> None:
    with pytest.raises(ValueError):
        write_adapter(AdapterReport(), workspace / "empty")


def test_peft_loads_and_merges_the_adapter(
    fresh_model: object, tiny_model_dir: Path, workspace: Path
) -> None:
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    model, _ = fresh_model  # type: ignore[misc]
    report, originals = _gpt2_adapter(model)
    target = workspace / "peft_adapter"
    write_adapter(report, target, base_model=str(tiny_model_dir))

    base = transformers.AutoModelForCausalLM.from_pretrained(str(tiny_model_dir))
    loaded = peft.PeftModel.from_pretrained(base, str(target))
    merged = loaded.merge_and_unload()

    modules = dict(merged.named_modules())
    worst = 0.0
    for factor in report.factors:
        module = modules[factor.module]
        expected = originals[factor.module].float() + factor.delta().transpose(0, 1)
        worst = max(worst, float((module.weight.detach().float() - expected).abs().max()))
    assert worst < 1e-5


# ---------------------------------------------------------------------------
# config, CLI and plan surfaces
# ---------------------------------------------------------------------------


def test_output_config_defaults() -> None:
    output = Settings().output
    assert output.adapter is False
    assert output.adapter_rank == 0
    assert output.adapter_bias is True


def test_flags_reach_the_settings() -> None:
    settings = _settings(export_adapter=True, adapter_rank=8, adapter_bias=False)
    assert settings.output.adapter is True
    assert settings.output.adapter_rank == 8
    assert settings.output.adapter_bias is False

    untouched = _settings()
    assert untouched.output.adapter is False
    assert untouched.output.adapter_rank == 0


def test_help_carries_the_adapter_flags() -> None:
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in ("--export-adapter", "--adapter-rank", "--adapter-bias"):
        assert flag in result.output


def test_version_is_the_release() -> None:
    assert __version__ == "6.6.6"
