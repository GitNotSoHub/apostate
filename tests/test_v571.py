"""v5.7.1 — adapter lifecycle: read, verify, merge, scale, combine, lineage.

The v5.7.0 adapter could only be written. This suite holds the reverse
direction to the same standard:

1. A full-rank factorization uses the exact SVD, not a sampled one.
2. ``read_adapter`` reconstructs the factors, config and bias sidecar.
3. ``verify_adapter`` finds structural faults and checks shapes against a model.
4. ``merge_adapter_into_model`` reproduces the in-place ablation and scales
   linearly with λ.
5. ``combine_adapters`` adds ranks exactly and subtracts to zero.
6. Module filters, component energies, the manifest block, the detail index and
   the history lineage all carry what they claim.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from apostate import __version__
from apostate.ablation import AblationSpec, abliterate_model, resolve_targets
from apostate.adapter import (
    build_adapter,
    combine_adapters,
    factor_delta,
    merge_adapter_into_model,
    read_adapter,
    scale_adapter,
    verify_adapter,
    write_adapter,
)
from apostate.cli import build_settings, cli
from apostate.config import Settings
from apostate.extraction import RefusalSubspace
from apostate.manifest import build_manifest
from click.testing import CliRunner

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _subspace(n_layers: int, width: int, k: int = 3, seed: int = 0) -> RefusalSubspace:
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


def _adapter(model: object, **kwargs: object) -> tuple[object, dict[str, torch.Tensor]]:
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    targets = resolve_targets(model)
    # Factors are named with the module path the adapter writes, which is the
    # resolved model path rather than the architecture-relative target name.
    paths = {id(module): name for name, module in model.named_modules()}
    originals = {
        paths.get(id(target.module), target.name): target.weight.detach().clone()
        for target in targets
    }
    report = build_adapter(
        model,
        _subspace(layers, width),
        _spec(model),
        targets=targets,
        **kwargs,
    )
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


def _write(report: object, directory: Path) -> dict[str, object]:
    return write_adapter(
        report,  # type: ignore[arg-type]
        directory,
        base_model="demo/tiny",
        spec={"strength": 0.8, "layer_start": 0, "layer_end": 4},
    )


# ---------------------------------------------------------------------------
# exact factorization and read-back
# ---------------------------------------------------------------------------


def test_full_rank_factorization_uses_the_exact_svd() -> None:
    torch.manual_seed(3)
    delta = torch.randn(6, 4)
    a, b, energy, exact = factor_delta(delta, 8)
    # Float32 SVD reconstruction error is ~1e-6; a sampled path would land far
    # worse. The residual has to sit at numerical noise, not at approximation.
    assert energy > 1.0 - 1e-5
    assert exact is True
    assert float((b @ a - delta).abs().max()) < 1e-5
    # A request above the matrix rank pads with zero rows instead of failing.
    assert tuple(a.shape) == (8, 4)
    assert tuple(b.shape) == (6, 8)
    assert float(a[4:].abs().sum()) == 0.0


def test_read_adapter_round_trips(fresh_model: object, workspace: Path) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report, _ = _adapter(model)
    target = workspace / "roundtrip"
    _write(report, target)

    bundle = read_adapter(target)
    assert bundle.rank == report.rank
    assert bundle.modules == report.modules
    assert len(bundle.factors) == len(report.factors)
    assert bundle.fan_in_fan_out is True
    assert bundle.config["r"] == report.rank
    assert len(bundle.bias_tensors) == len(report.bias_factors)
    assert len(bundle.detail["factor_index"]) == len(report.factors)

    by_module = {factor.module: factor for factor in report.factors}
    for factor in bundle.factors:
        source = by_module[factor.module]
        assert torch.allclose(factor.delta(), source.delta(), atol=1e-6)
        assert factor.layer == source.layer
        assert factor.component == source.component


def test_verify_adapter_finds_structural_faults(fresh_model: object, workspace: Path) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report, _ = _adapter(model)
    target = workspace / "verify"
    _write(report, target)

    clean = verify_adapter(target)
    assert clean.ok is True
    assert clean.faults == []
    assert clean.rank == report.rank
    assert clean.modules == len(report.modules)
    assert clean.bias_factors == len(report.bias_factors)

    with_model = verify_adapter(target, model=model)
    assert with_model.ok is True
    assert with_model.faults == []

    empty = verify_adapter(workspace / "missing")
    assert empty.ok is False
    assert empty.faults

    from safetensors.torch import load_file, save_file

    tensors = load_file(str(target / "adapter_model.safetensors"))
    key = next(name for name in tensors if name.endswith(".lora_A.weight"))
    tensors[key] = tensors[key][:, :-1].contiguous()
    save_file(tensors, str(target / "adapter_model.safetensors"))
    tampered = verify_adapter(target, model=model)
    assert tampered.ok is False
    assert any("lora_A" in fault for fault in tampered.faults)


# ---------------------------------------------------------------------------
# merge and scale
# ---------------------------------------------------------------------------


def test_merge_reproduces_the_in_place_ablation(
    fresh_model: object, tiny_model_dir: Path, workspace: Path
) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report, originals = _adapter(model)
    target = workspace / "merge"
    _write(report, target)

    from transformers import AutoModelForCausalLM

    merged_model = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir))
    result = merge_adapter_into_model(merged_model, target)
    assert result.modules == len(report.factors)
    assert result.skipped == []

    abliterated = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir))
    abliterate_model(
        abliterated,
        _subspace(int(model.config.n_layer), int(model.config.n_embd)),
        _spec(model),
        targets=resolve_targets(abliterated),
        show_progress=False,
    )
    modules = dict(merged_model.named_modules())
    expected_modules = dict(abliterated.named_modules())
    worst = 0.0
    for name in originals:
        got = modules[name].weight.detach().float()
        want = expected_modules[name].weight.detach().float()
        worst = max(worst, float((got - want).abs().max()))
    assert worst < 1e-5


def test_merge_scale_is_linear(fresh_model: object, tiny_model_dir: Path, workspace: Path) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report, originals = _adapter(model)
    target = workspace / "scaled"
    _write(report, target)

    from transformers import AutoModelForCausalLM

    scaled = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir))
    before = {
        name: module.weight.detach().clone()
        for name, module in scaled.named_modules()
        if hasattr(module, "weight")
    }
    merge_adapter_into_model(scaled, target, scale=0.5)
    modules = dict(scaled.named_modules())
    for factor in report.factors:
        expected = originals[factor.module].float() + factor.delta().transpose(0, 1) * 0.5
        got = modules[factor.module].weight.detach().float()
        assert float((got - expected).abs().max()) < 1e-5
        assert (
            float((before[factor.module].float() - originals[factor.module].float()).abs().max())
            == 0.0
        )


def test_scale_adapter_scales_the_delta(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report, _ = _adapter(model)
    half = scale_adapter(report, 0.5)
    assert half.total_delta_norm == pytest.approx(report.total_delta_norm * 0.5, rel=1e-6)
    by_module = {factor.module: factor for factor in report.factors}
    for factor in half.factors:
        assert torch.allclose(factor.delta(), by_module[factor.module].delta() * 0.5, atol=1e-6)


# ---------------------------------------------------------------------------
# combine
# ---------------------------------------------------------------------------


def test_combine_adds_ranks_exactly(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report, _ = _adapter(model)
    combined = combine_adapters([report, report])
    assert combined.rank == report.rank * 2
    assert combined.exact is True
    by_module = {factor.module: factor for factor in report.factors}
    for factor in combined.factors:
        expected = by_module[factor.module].delta() * 2.0
        assert float((factor.delta() - expected).abs().max()) < 1e-5


def test_combine_subtracts_to_zero(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report, _ = _adapter(model)
    combined = combine_adapters([report, report], weights=[1.0, -1.0])
    assert combined.total_delta_norm < 1e-6
    for factor in combined.factors:
        assert float(factor.delta().abs().max()) < 1e-6


def test_combine_truncates_and_reports_the_loss(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report, _ = _adapter(model)
    combined = combine_adapters([report, report], max_rank=2)
    assert combined.rank == 2
    assert combined.exact is False
    assert combined.min_energy < 1.0


# ---------------------------------------------------------------------------
# filters, energies, lineage
# ---------------------------------------------------------------------------


def test_include_and_exclude_filters(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    mlp = build_adapter(
        model,
        _subspace(int(model.config.n_layer), int(model.config.n_embd)),
        _spec(model),
        include=["*.mlp.*"],
    )
    assert mlp.factors
    assert all(factor.component.startswith("mlp") for factor in mlp.factors)
    assert any("not selected" in entry["reason"] for entry in mlp.skipped)

    attn = build_adapter(
        model,
        _subspace(int(model.config.n_layer), int(model.config.n_embd)),
        _spec(model),
        exclude=["*.mlp.*"],
    )
    assert attn.factors
    assert all(factor.component.startswith("attn") for factor in attn.factors)


def test_component_energy_and_delta_norm(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report, _ = _adapter(model)
    energies = report.component_energy()
    assert set(energies) == {"attn", "mlp"}
    assert all(value == pytest.approx(1.0, abs=1e-5) for value in energies.values())
    assert report.total_delta_norm > 0.0
    payload = report.to_dict()
    assert payload["component_energy"] == energies
    assert payload["total_delta_norm"] == pytest.approx(report.total_delta_norm, abs=1e-6)


def test_detail_index_and_history_lineage(fresh_model: object, workspace: Path) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report, _ = _adapter(model)
    target = workspace / "lineage"
    _write(report, target)
    second = _write(report, target)

    detail = json.loads((target / "apostate_adapter.json").read_text(encoding="utf-8"))
    history = json.loads((target / "history.json").read_text(encoding="utf-8"))
    assert len(detail["factor_index"]) == len(report.factors)
    assert detail["spec"]["strength"] == 0.8
    assert len(history) == 2
    assert history[-1]["digest"].startswith(str(second["digest"]))
    assert history[-1]["spec"]["strength"] == 0.8


def test_manifest_carries_the_adapter_block() -> None:
    root = Path(__file__).resolve().parent.parent / "apostate"
    manifest = build_manifest(
        model_dir=root,
        apostate_version=__version__,
        adapter={"rank": 3, "modules": 8},
    )
    assert manifest["adapter"] == {"rank": 3, "modules": 8}
    plain = build_manifest(model_dir=root, apostate_version=__version__)
    assert "adapter" not in plain


# ---------------------------------------------------------------------------
# config, CLI and version surfaces
# ---------------------------------------------------------------------------


def test_output_config_defaults() -> None:
    output = Settings().output
    assert output.adapter_include == []
    assert output.adapter_exclude == []


def test_flags_reach_the_settings() -> None:
    settings = _settings(adapter_include=("*.mlp.*",), adapter_exclude=("*.attn.*",))
    assert settings.output.adapter_include == ["*.mlp.*"]
    assert settings.output.adapter_exclude == ["*.attn.*"]


def test_plan_reports_the_adapter_filters() -> None:
    from apostate.api import Apostate

    plan = Apostate(_settings(export_adapter=True, adapter_include=("*.mlp.*",))).plan()
    assert plan["export_adapter"] is True
    assert plan["adapter_include"] == ["*.mlp.*"]
    assert plan["adapter_exclude"] == []


def test_help_carries_the_lifecycle_flags() -> None:
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--verify-adapter",
        "--merge-adapter",
        "--adapter-scale",
        "--adapter-include",
        "--adapter-exclude",
    ):
        assert flag in result.output


def test_cli_verifies_an_adapter(fresh_model: object, workspace: Path) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report, _ = _adapter(model)
    target = workspace / "cli_verify"
    _write(report, target)
    result = CliRunner().invoke(cli, ["--verify-adapter", str(target)])
    assert result.exit_code == 0
    assert "valid" in result.output

    bad = workspace / "cli_bad"
    bad.mkdir()
    failed = CliRunner().invoke(cli, ["--verify-adapter", str(bad)])
    assert failed.exit_code != 0
    assert "invalid" in failed.output


def test_version_is_the_release() -> None:
    assert __version__ == "6.6.6"
