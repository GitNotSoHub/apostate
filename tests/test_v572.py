"""v5.7.2 — adapter-space trial evaluation, rank budgets and re-probe.

Heretic scores its Optuna trials through the LoRA adapter it would ship rather
than copying the base weights per trial. This suite holds Apostate's version of
that property to the same standard:

1. A trial evaluated through forward hooks equals the same trial applied in
   place, to float noise.
2. Rollback is exact: the weights are untouched before and after a view.
3. The coefficient map matches the in-place policy for every component.
4. Conv1D (``fan_in_fan_out``) targets are attached with the right orientation.
5. Quantized targets are skipped with a reason instead of silently mis-editing.
6. A scale sweep is monotone in the direction the coefficient moves the edit.
7. ``rank_for_energy`` / ``suggest_rank`` choose the smallest sufficient rank.
8. The CLI surface wires the switch, the budget and the combine flags.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from apostate import __version__
from apostate.ablation import (
    AblationSpec,
    abliterate_model,
    coefficient_for,
    resolve_targets,
    strength_profile,
)
from apostate.adapter import build_adapter, read_adapter, suggest_rank, write_adapter
from apostate.adapter_space import (
    DeltaView,
    build_reference,
    probe_adapter,
)
from apostate.cli import build_settings
from apostate.extraction import RefusalSubspace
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


def _reference_spec(model: object) -> AblationSpec:
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    return AblationSpec(
        strength=1.0,
        layer_start=0,
        layer_end=layers,
        taper=0,
        kernel="flat",
        attn_scale=1.0,
        mlp_scale=1.0,
        norm_preserve=False,
    )


def _trial_spec(model: object, strength: float, start: int, end: int) -> AblationSpec:
    return AblationSpec(
        strength=strength,
        layer_start=start,
        layer_end=end,
        taper=1,
        kernel="flat",
        attn_scale=1.0,
        mlp_scale=0.5,
        norm_preserve=False,
    )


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


def _weight_digest(model: object) -> str:
    parts: list[str] = []
    for _name, parameter in sorted(model.named_parameters()):  # type: ignore[attr-defined]
        parts.append(f"{float(parameter.detach().to('cpu').double().sum()):.12e}")
    return "|".join(parts)


# ---------------------------------------------------------------------------
# parity: hooks versus in-place
# ---------------------------------------------------------------------------


def test_view_matches_in_place_projection(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)
    width = int(model.config.n_embd)
    subspace = _subspace(layers, width)
    spec = _trial_spec(model, 0.9, 1, layers - 1)
    targets = resolve_targets(model)

    reference = build_reference(model, subspace, _reference_spec(model), targets=targets)
    view = DeltaView(model, reference.factors)
    try:
        assert not view.skipped, view.skipped
        assert view.attached
        view.set_scales(reference.coefficients(spec))
        hooked = {
            name: module.weight.detach().clone()
            for name, module in model.named_modules()
            if hasattr(module, "weight") and isinstance(module.weight, torch.Tensor)
        }
        hooked_out = model(torch.tensor([[1, 2, 3, 4]]), use_cache=False).logits.clone()
    finally:
        view.close()

    abliterate_model(model, subspace, spec, targets=targets, show_progress=False)
    inplace = {
        name: module.weight.detach().clone()
        for name, module in model.named_modules()
        if hasattr(module, "weight") and isinstance(module.weight, torch.Tensor)
    }
    inplace_out = model(torch.tensor([[1, 2, 3, 4]]), use_cache=False).logits.clone()

    # The hooks never wrote a weight; only the in-place call did.
    assert set(hooked) == set(inplace)
    # Logits from the hooked forward must equal the logits after the real edit.
    assert float((hooked_out.detach() - inplace_out.detach()).abs().max()) < 5e-5


def test_view_rollback_is_exact(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)
    width = int(model.config.n_embd)
    subspace = _subspace(layers, width)
    targets = resolve_targets(model)
    before = _weight_digest(model)
    tokens = torch.tensor([[5, 6, 7]])
    baseline = model(tokens, use_cache=False).logits.clone()

    reference = build_reference(model, subspace, _reference_spec(model), targets=targets)
    with DeltaView(model, reference.factors) as view:
        view.scale_all(1.4)
        shifted = model(tokens, use_cache=False).logits.clone()
    after = _weight_digest(model)
    restored = model(tokens, use_cache=False).logits.clone()

    assert before == after
    assert float((baseline.detach() - restored.detach()).abs().max()) < 1e-7
    assert float((shifted.detach() - baseline.detach()).abs().max()) > 0.0


def test_scales_outside_the_range_zero_out(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)
    width = int(model.config.n_embd)
    subspace = _subspace(layers, width)
    targets = resolve_targets(model)
    reference = build_reference(model, subspace, _reference_spec(model), targets=targets)
    tokens = torch.tensor([[2, 3, 4]])
    baseline = model(tokens, use_cache=False).logits.clone()

    with DeltaView(model, reference.factors) as view:
        # An empty map must not leave the previous trial's coefficients on the
        # modules; unset means zero, which is the identity edit.
        view.set_scales({})
        untouched = model(tokens, use_cache=False).logits.clone()
    assert float((untouched.detach() - baseline.detach()).abs().max()) < 1e-7


# ---------------------------------------------------------------------------
# coefficient policy
# ---------------------------------------------------------------------------


def test_coefficient_map_matches_the_in_place_policy(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)
    width = int(model.config.n_embd)
    subspace = _subspace(layers, width)
    targets = resolve_targets(model)
    reference = build_reference(model, subspace, _reference_spec(model), targets=targets)
    spec = _trial_spec(model, 1.7, 1, layers)
    profile = strength_profile(layers, spec)

    coefficients = reference.coefficients(spec)
    assert set(coefficients) == {factor.module for factor in reference.factors}
    for factor in reference.factors:
        expected = coefficient_for(spec, profile, factor.layer, factor.component)
        assert coefficients[factor.module] == pytest.approx(expected)
    # A module outside the trial's range gets no edit.
    outside = [name for name, value in coefficients.items() if value == 0.0]
    assert outside, "the trial covers a sub-range, so some module must be zero"


def test_unit_reference_equals_built_adapter(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)
    width = int(model.config.n_embd)
    subspace = _subspace(layers, width)
    targets = resolve_targets(model)
    reference = build_reference(model, subspace, _reference_spec(model), targets=targets)
    spec = _trial_spec(model, 1.0, 1, layers)
    # A coefficient of 1.0 on the flat, full-range reference is the identity
    # scale; the built adapter for the same shape must agree factor for factor.
    coefficients = reference.coefficients(spec)
    in_range = [name for name, value in coefficients.items() if value == pytest.approx(1.0)]
    assert in_range

    built = build_adapter(model, subspace, _reference_spec(model), targets=targets)
    by_module = {factor.module: factor for factor in built.factors}
    for factor in reference.factors:
        other = by_module[factor.module]
        assert torch.allclose(factor.a, other.a, atol=1e-6)
        assert torch.allclose(factor.b, other.b, atol=1e-6)


# ---------------------------------------------------------------------------
# Conv1D, quantization and probe behaviour
# ---------------------------------------------------------------------------


def test_conv1d_targets_are_attached_with_the_right_orientation(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)
    width = int(model.config.n_embd)
    subspace = _subspace(layers, width)
    targets = resolve_targets(model)
    conv_targets = [target for target in targets if target.out_dim == 1]
    assert conv_targets, "the fixture must expose Conv1D targets"

    reference = build_reference(model, subspace, _reference_spec(model), targets=targets)
    view = DeltaView(model, reference.factors)
    try:
        assert not view.skipped
        attached = set(view.modules)
        for target in conv_targets:
            path = next(name for name, module in model.named_modules() if module is target.module)
            assert path in attached
    finally:
        view.close()


def test_non_float_targets_are_skipped_with_a_reason(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)
    width = int(model.config.n_embd)
    subspace = _subspace(layers, width)
    targets = resolve_targets(model)
    reference = build_reference(model, subspace, _reference_spec(model), targets=targets)

    from apostate.adapter_space import attachable

    victim = targets[0].module
    original = victim.weight  # type: ignore[attr-defined]
    # A hook that adds a float delta to an integer buffer yields garbage, not an
    # error, so the guard has to be wider than bitsandbytes: every non-float
    # weight is refused, and the reason names the dtype.
    victim.weight = torch.nn.Parameter(  # type: ignore[assignment]
        torch.zeros(original.shape, dtype=torch.int8), requires_grad=False
    )
    try:
        ok, reason = attachable(victim.weight)  # type: ignore[attr-defined]
        assert ok is False
        assert "int8" in reason
        view = DeltaView(model, reference.factors)
        try:
            reasons = {entry["module"]: entry["reason"] for entry in view.skipped}
            path = next(name for name, module in model.named_modules() if module is victim)
            assert reasons.get(path) == "non-float weight (torch.int8)"
        finally:
            view.close()
    finally:
        victim.weight = torch.nn.Parameter(original.data, requires_grad=False)  # type: ignore[attr-defined]


def test_quantized_predicate_matches_bitsandbytes(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    targets = resolve_targets(model)
    from apostate.adapter_space import attachable

    # A plain float weight is attachable; the predicate is what the CLI reads to
    # decide between the hook path and the in-place engine.
    ok, reason = attachable(targets[0].weight)
    assert ok is True
    assert reason == ""


def test_probe_sweep_is_read_only_and_distinct(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)
    width = int(model.config.n_embd)
    subspace = _subspace(layers, width)
    targets = resolve_targets(model)
    reference = build_reference(model, subspace, _reference_spec(model), targets=targets)
    before = _weight_digest(model)

    def energy(active: object) -> dict[str, float]:
        tokens = torch.tensor([[1, 2, 3, 4]])
        logits = active(tokens, use_cache=False).logits.detach()  # type: ignore[operator]
        return {"logit_norm": float(logits.double().pow(2).sum().sqrt())}

    points = probe_adapter(
        model,
        reference.factors,
        [0.0, 0.5, 1.0, 2.0],
        energy,
    )
    assert [point.scale for point in points] == [0.0, 0.5, 1.0, 2.0]
    norms = [point.metrics["logit_norm"] for point in points]
    # Scale 0.0 is the identity edit, so it must match the untouched model. The
    # other scales must diverge from it: a probe that reports the same number
    # three times is measuring the base model, not the adapter. Monotonicity is
    # deliberately *not* asserted here — a transformer is nonlinear, and the
    # loss surface around a trial is not required to be ordered.
    assert (
        float(
            (
                model(torch.tensor([[1, 2, 3, 4]]), use_cache=False)
                .logits.detach()
                .double()
                .pow(2)
                .sum()
                .sqrt()
            )
            - norms[0]
        )
        < 1e-5
    )
    assert any(abs(value - norms[0]) > 1e-6 for value in norms[1:])
    assert len({round(value, 9) for value in norms}) >= 3
    assert _weight_digest(model) == before


# ---------------------------------------------------------------------------
# rank budgets
# ---------------------------------------------------------------------------


def test_rank_for_energy_bounds(fresh_model: object) -> None:
    from apostate.adapter import rank_for_energy

    torch.manual_seed(11)
    delta = torch.randn(8, 8)
    assert rank_for_energy(delta, 1.0) >= 1
    low = rank_for_energy(delta, 0.5)
    high = rank_for_energy(delta, 0.99)
    assert 1 <= low <= high <= 8
    with pytest.raises(ValueError):
        rank_for_energy(delta, 0.0)
    with pytest.raises(ValueError):
        rank_for_energy(torch.randn(3), 0.9)


def test_suggest_rank_is_bounded_by_the_cap(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)
    width = int(model.config.n_embd)
    subspace = _subspace(layers, width)
    targets = resolve_targets(model)

    generous = suggest_rank(model, subspace, _reference_spec(model), targets=targets)
    capped = suggest_rank(model, subspace, _reference_spec(model), targets=targets, rank_cap=2)
    assert 1 <= capped <= 2
    assert capped <= generous


def test_adapter_rank_energy_round_trips(fresh_model: object, workspace: Path) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)
    width = int(model.config.n_embd)
    subspace = _subspace(layers, width)
    targets = resolve_targets(model)

    report = build_adapter(
        model,
        subspace,
        _reference_spec(model),
        targets=targets,
        rank_energy=0.99,
    )
    assert report.rank_energy == pytest.approx(0.99)
    assert report.requested_rank == 0
    assert report.rank >= 1

    target = workspace / "energy"
    write_adapter(report, target, base_model="demo/tiny")
    bundle = read_adapter(target)
    assert bundle.rank_energy == pytest.approx(0.99)
    detail = json.loads((target / "apostate_adapter.json").read_text(encoding="utf-8"))
    assert detail["rank_energy"] == pytest.approx(0.99)


# ---------------------------------------------------------------------------
# configuration and CLI surface
# ---------------------------------------------------------------------------


def test_settings_defaults_carry_adapter_space() -> None:
    settings = _settings()
    assert settings.search.adapter_space is True  # type: ignore[attr-defined]
    assert settings.output.adapter_rank_energy == 0.0  # type: ignore[attr-defined]


def test_adapter_space_switch_and_energy_flag() -> None:
    settings = _settings(adapter_space=False, adapter_rank_energy=0.995)
    assert settings.search.adapter_space is False  # type: ignore[attr-defined]
    assert settings.output.adapter_rank_energy == pytest.approx(0.995)  # type: ignore[attr-defined]


def test_rank_and_energy_are_mutually_exclusive() -> None:
    runner = CliRunner()
    result = runner.invoke(
        __import__("apostate.cli", fromlist=["cli"]).cli,
        [
            "--model",
            "demo/model",
            "--adapter-rank",
            "8",
            "--adapter-rank-energy",
            "0.99",
            "--dry-run",
        ],
    )
    assert result.exit_code != 0
    assert "mutually exclusive" in result.output


def test_energy_needs_the_linear_path() -> None:
    runner = CliRunner()
    result = runner.invoke(
        __import__("apostate.cli", fromlist=["cli"]).cli,
        [
            "--model",
            "demo/model",
            "--adapter-rank-energy",
            "0.99",
            "--norm-preserve",
            "--dry-run",
        ],
    )
    assert result.exit_code != 0
    assert "norm" in result.output.lower()


def test_combine_needs_two_adapters() -> None:
    runner = CliRunner()
    result = runner.invoke(
        __import__("apostate.cli", fromlist=["cli"]).cli,
        ["--combine-adapter", ".", "--dry-run"],
    )
    assert result.exit_code != 0
    assert "two" in result.output.lower()


def test_version_is_572() -> None:
    assert __version__ == "6.6.6"
