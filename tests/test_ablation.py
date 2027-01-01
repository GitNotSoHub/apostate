"""Ablation: the projection identity, target discovery, and exact rollback."""

from __future__ import annotations

import pytest
import torch
from apostate.ablation import (
    AblationReport,
    AblationSpec,
    WeightSnapshot,
    abliterate_model,
    apply_orthogonal_projection,
    resolve_blocks,
    resolve_targets,
    strength_profile,
)
from apostate.config import DirectionMode
from apostate.extraction import RefusalSubspace
from apostate.utils import orthogonal_project
from torch import nn


def _subspace(n_layers: int, hidden: int, components: int = 2) -> RefusalSubspace:
    """A deterministic orthonormal subspace, one set per hidden-state index."""
    generator = torch.Generator().manual_seed(7)
    directions = torch.zeros(n_layers, components, hidden)
    weights = torch.zeros(n_layers, components)
    for layer in range(n_layers):
        raw = torch.randn(components, hidden, generator=generator)
        q, _ = torch.linalg.qr(raw.transpose(0, 1))
        directions[layer] = q.transpose(0, 1)
        weights[layer, 0] = 1.0
        if components > 1:
            weights[layer, 1:] = 0.5
    return RefusalSubspace(
        directions=directions,
        weights=weights,
        explained_variance=torch.ones(n_layers, components),
        n_pairs=8,
        pca_components=components,
        orthogonalized=False,
        model_id="test",
    )


# ---------------------------------------------------------------------------
# The projection itself
# ---------------------------------------------------------------------------


def test_projection_removes_the_direction_from_every_row() -> None:
    matrix = torch.randn(4, 6)
    direction = torch.zeros(4)
    direction[1] = 1.0

    projected = orthogonal_project(matrix, direction.unsqueeze(0), torch.ones(1), 1.0)

    # The component of every row along the direction is gone...
    assert torch.allclose(direction @ projected, torch.zeros(6), atol=1e-6)
    # ...and nothing else moved.
    assert torch.allclose(projected[1], torch.zeros(6), atol=1e-6)
    assert torch.allclose(projected[[0, 2, 3]], matrix[[0, 2, 3]], atol=1e-6)


def test_strength_is_a_linear_interpolation_between_identity_and_full() -> None:
    matrix = torch.randn(4, 6)
    direction = torch.randn(4)
    direction = direction / torch.linalg.vector_norm(direction)

    none = orthogonal_project(matrix, direction.unsqueeze(0), torch.ones(1), 0.0)
    half = orthogonal_project(matrix, direction.unsqueeze(0), torch.ones(1), 0.5)
    full = orthogonal_project(matrix, direction.unsqueeze(0), torch.ones(1), 1.0)
    over = orthogonal_project(matrix, direction.unsqueeze(0), torch.ones(1), 2.0)

    assert torch.allclose(none, matrix, atol=1e-6)
    assert torch.allclose(half, (matrix + full) / 2, atol=1e-6)
    # λ = 2 reflects the component through the plane: W - 2·proj = -(W_perp) + W_par
    assert torch.allclose(over - full, full - matrix, atol=1e-6)


def test_zero_weight_disables_a_component() -> None:
    matrix = torch.randn(4, 6)
    directions = torch.eye(4)[:2]
    projected = orthogonal_project(matrix, directions, torch.zeros(2), 1.0)
    assert torch.allclose(projected, matrix, atol=1e-6)


def test_multi_component_projection_removes_the_whole_span() -> None:
    matrix = torch.randn(4, 6)
    directions = torch.eye(4)[:2]
    weights = torch.tensor([1.0, 1.0])
    projected = orthogonal_project(matrix, directions, weights, 1.0)

    assert torch.allclose(projected[:2], torch.zeros(2, 6), atol=1e-6)
    assert torch.allclose(projected[2:], matrix[2:], atol=1e-6)


@pytest.mark.parametrize(
    ("matrix", "directions", "weights", "message"),
    [
        (torch.randn(6), torch.randn(1, 6), torch.ones(1), "2-D"),
        (torch.randn(4, 6), torch.randn(1, 5), torch.ones(1), "direction/weight mismatch"),
        (torch.randn(4, 6), torch.randn(2, 4), torch.ones(3), "one entry per direction"),
    ],
)
def test_projection_rejects_malformed_inputs(
    matrix: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        orthogonal_project(matrix, directions, weights, 1.0)


def test_projection_does_not_mutate_its_input() -> None:
    matrix = torch.randn(4, 6)
    original = matrix.clone()
    orthogonal_project(matrix, torch.eye(4)[:1], torch.ones(1), 1.0)
    assert torch.allclose(matrix, original)


def test_apply_orthogonal_projection_requires_floats() -> None:
    with pytest.raises(TypeError, match="floating-point"):
        apply_orthogonal_projection(
            torch.zeros(4, 6, dtype=torch.int64), torch.eye(4)[:1], torch.ones(1), 1.0
        )


# ---------------------------------------------------------------------------
# Architecture discovery
# ---------------------------------------------------------------------------


def test_conv1d_weight_orientation_is_detected() -> None:
    """transformers' Conv1D stores (in, out); nn.Linear stores (out, in)."""
    from apostate.utils import linear_out_dim
    from transformers.pytorch_utils import Conv1D

    # nn.Linear(out=8, in=4): weight is (8, 4) -> axis 0 is the residual write.
    assert linear_out_dim(nn.Linear(4, 8), 8) == 0
    # nn.Linear(out=4, in=8): weight is (4, 8) -> axis 0 again, but only the
    # input axis matches a hidden size of 8, so the guard refuses it.
    assert linear_out_dim(nn.Linear(8, 4), 4) == 0
    assert linear_out_dim(nn.Linear(8, 4), 8) == 1
    # Conv1D(nf=4, nx=8): weight is (8, 4) -> axis 1 is the residual write.
    assert linear_out_dim(Conv1D(4, 8), 4) == 1
    # Nothing matches the residual width: not a residual-stream write at all.
    assert linear_out_dim(nn.Linear(3, 3), 4) is None
    assert linear_out_dim(nn.Identity(), 4) is None


def test_resolve_blocks_finds_the_gpt2_stack(fresh_model: tuple[object, object]) -> None:
    model, _ = fresh_model
    blocks = resolve_blocks(model)
    assert len(blocks) == model.config.n_layer
    assert blocks[0] is model.transformer.h[0]


def test_resolve_targets_finds_both_write_matrices_per_block(
    fresh_model: tuple[object, object],
) -> None:
    model, _ = fresh_model
    targets = resolve_targets(model)

    assert len(targets) == 2 * model.config.n_layer
    assert {target.component for target in targets} == {"attn.o_proj", "mlp.down_proj"}
    assert [target.layer_index for target in targets] == sorted(
        target.layer_index for target in targets
    )
    for target in targets:
        assert target.module.weight is not None
        assert target.out_dim == 1, "Conv1D writes along axis 1"
        assert target.shape[-1] == model.config.n_embd


def test_resolve_targets_is_deduplicated(fresh_model: tuple[object, object]) -> None:
    model, _ = fresh_model
    targets = resolve_targets(model)
    assert len({id(target.module) for target in targets}) == len(targets)


def test_resolve_targets_fails_loudly_on_an_unknown_architecture() -> None:
    class Mystery(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)

    with pytest.raises((RuntimeError, AttributeError)):
        resolve_targets(Mystery())


# ---------------------------------------------------------------------------
# Strength profile
# ---------------------------------------------------------------------------


def test_strength_profile_covers_exactly_the_requested_range() -> None:
    spec = AblationSpec(strength=1.0, layer_start=2, layer_end=5)
    profile = strength_profile(8, spec)
    assert profile == [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]


def test_taper_ramps_both_edges() -> None:
    spec = AblationSpec(strength=1.0, layer_start=2, layer_end=6, taper=1)
    profile = strength_profile(8, spec)
    assert profile[2] == pytest.approx(0.5)
    assert profile[3] == pytest.approx(1.0)
    assert profile[4] == pytest.approx(1.0)
    assert profile[5] == pytest.approx(0.5)


def test_strength_profile_clamps_an_out_of_bounds_range() -> None:
    spec = AblationSpec(strength=1.0, layer_start=0, layer_end=100)
    assert strength_profile(4, spec) == [1.0, 1.0, 1.0, 1.0]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"strength": 1.0, "layer_start": -1, "layer_end": 4}, "layer_start"),
        ({"strength": 1.0, "layer_start": 4, "layer_end": 4}, "layer_end"),
        ({"strength": -0.5, "layer_start": 0, "layer_end": 4}, "strength"),
    ],
)
def test_ablation_spec_validates(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        AblationSpec(**kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# End to end on the fixture model
# ---------------------------------------------------------------------------


def _weight_snapshot(model: object) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()  # type: ignore[attr-defined]
    }


def test_zero_strength_is_bit_exact(fresh_model: tuple[object, object]) -> None:
    """λ=0 must be a true no-op, and must report honestly that it did nothing."""
    model, _ = fresh_model
    n_layers = model.config.n_layer
    subspace = _subspace(n_layers + 1, model.config.n_embd)
    before = _weight_snapshot(model)

    report = abliterate_model(
        model,
        subspace,
        AblationSpec(strength=0.0, layer_start=0, layer_end=n_layers),
        show_progress=False,
    )

    assert report.total_modules == 0, "no layer carries a non-zero coefficient"
    for name, parameter in model.named_parameters():
        assert torch.equal(parameter, before[name]), f"{name} changed at strength 0"


def _param_name(target: object) -> str:
    """The state-dict name of the matrix a target points at."""
    suffix = "attn.c_proj" if target.component == "attn.o_proj" else "mlp.c_proj"  # type: ignore[attr-defined]
    return f"transformer.h.{target.layer_index}.{suffix}.weight"  # type: ignore[attr-defined]


def test_ablation_only_touches_the_named_layers(fresh_model: tuple[object, object]) -> None:
    model, _ = fresh_model
    n_layers = model.config.n_layer
    subspace = _subspace(n_layers + 1, model.config.n_embd)
    targets = resolve_targets(model)
    before = _weight_snapshot(model)

    report = abliterate_model(
        model,
        subspace,
        AblationSpec(strength=1.0, layer_start=1, layer_end=3),
        targets=targets,
        show_progress=False,
    )

    assert report.ablated_layers == [1, 2]
    assert report.total_modules == 4

    for target in targets:
        name = _param_name(target)
        changed = not torch.equal(target.module.weight, before[name])
        assert changed == (target.layer_index in (1, 2)), (
            f"{target.name}: changed={changed} but layers 0 and 3 are out of range"
        )

    # Every other matrix in the same blocks must be bit-identical.
    targeted = {_param_name(target) for target in targets}
    for name, parameter in model.named_parameters():
        if name not in targeted:
            assert torch.equal(parameter, before[name]), f"{name} was touched"


def test_ablation_removes_exactly_the_weighted_component(
    fresh_model: tuple[object, object],
) -> None:
    """The defining identity: V·W' = (1 - λ·diag(w))·V·W for every target."""
    model, _ = fresh_model
    n_layers = model.config.n_layer
    hidden = model.config.n_embd
    subspace = _subspace(n_layers + 1, hidden)
    targets = resolve_targets(model)

    def coefficients(target: object) -> torch.Tensor:
        directions, _ = subspace.layer(target.layer_index + 1)  # type: ignore[attr-defined]
        matrix = target.module.weight.data.to(torch.float32)  # type: ignore[attr-defined]
        if target.out_dim == 1:  # type: ignore[attr-defined]
            matrix = matrix.transpose(0, 1)
        return directions @ matrix

    before = {target.name: coefficients(target) for target in targets}
    strength = 0.75
    abliterate_model(
        model,
        subspace,
        AblationSpec(strength=strength, layer_start=0, layer_end=n_layers),
        targets=targets,
        show_progress=False,
    )

    for target in targets:
        _, weights = subspace.layer(target.layer_index + 1)
        expected = before[target.name] * (1.0 - strength * weights).unsqueeze(1)
        actual = coefficients(target)
        assert torch.allclose(actual, expected, atol=1e-5), (
            f"{target.name}: projection does not match W - λ·Vᵀdiag(w)VW"
        )

    # At λ=1 with unit weights the component is gone outright.
    full = _subspace(n_layers + 1, hidden)
    full.weights[:, 1:] = 0.0
    before = {target.name: coefficients(target) for target in targets}
    abliterate_model(
        model,
        full,
        AblationSpec(strength=1.0, layer_start=0, layer_end=n_layers),
        targets=targets,
        show_progress=False,
    )
    for target in targets:
        directions, weights = full.layer(target.layer_index + 1)
        matrix = target.module.weight.data.to(torch.float32)
        if target.out_dim == 1:
            matrix = matrix.transpose(0, 1)
        live = weights > 0
        assert float((directions[live] @ matrix).abs().max()) < 1e-5, (
            f"{target.name} still projects onto the refusal basis after a full-strength ablation"
        )


def test_global_direction_mode_reuses_one_layer(fresh_model: tuple[object, object]) -> None:
    model, _ = fresh_model
    n_layers = model.config.n_layer
    subspace = _subspace(n_layers + 1, model.config.n_embd)

    report = abliterate_model(
        model,
        subspace,
        AblationSpec(
            strength=1.0,
            layer_start=0,
            layer_end=n_layers,
            direction_mode=DirectionMode.GLOBAL,
            global_layer=2,
        ),
        show_progress=False,
    )
    assert report.total_modules == 2 * n_layers
    assert report.spec.direction_mode is DirectionMode.GLOBAL


def test_subspace_depth_mismatch_is_rejected(fresh_model: tuple[object, object]) -> None:
    model, _ = fresh_model
    subspace = _subspace(model.config.n_layer, model.config.n_embd)  # one too few
    with pytest.raises(ValueError, match="subspace covers"):
        abliterate_model(
            model,
            subspace,
            AblationSpec(strength=1.0, layer_start=0, layer_end=model.config.n_layer),
            show_progress=False,
        )


def test_hidden_size_mismatch_is_rejected(fresh_model: tuple[object, object]) -> None:
    model, _ = fresh_model
    subspace = _subspace(model.config.n_layer + 1, model.config.n_embd + 4)
    with pytest.raises(ValueError, match="hidden size"):
        abliterate_model(
            model,
            subspace,
            AblationSpec(strength=1.0, layer_start=0, layer_end=model.config.n_layer),
            show_progress=False,
        )


def test_report_serialises(fresh_model: tuple[object, object]) -> None:
    model, _ = fresh_model
    n_layers = model.config.n_layer
    subspace = _subspace(n_layers + 1, model.config.n_embd)
    report = abliterate_model(
        model,
        subspace,
        AblationSpec(strength=0.5, layer_start=0, layer_end=n_layers),
        show_progress=False,
    )

    payload = report.to_dict()
    assert payload["strength"] == pytest.approx(0.5)
    assert payload["total_modules"] == len(payload["targets"])
    assert payload["mean_relative_delta"] > 0.0
    assert len(report.per_layer_norms()) == n_layers
    assert isinstance(report, AblationReport)


# ---------------------------------------------------------------------------
# Snapshot / rollback
# ---------------------------------------------------------------------------


def test_snapshot_restores_weights_bit_exactly(fresh_model: tuple[object, object]) -> None:
    model, _ = fresh_model
    n_layers = model.config.n_layer
    subspace = _subspace(n_layers + 1, model.config.n_embd)
    targets = resolve_targets(model)

    snapshot = WeightSnapshot(targets)
    assert snapshot.n_matrices == len(targets)
    assert snapshot.n_bytes > 0

    before = {target.name: target.module.weight.detach().clone() for target in targets}
    abliterate_model(
        model,
        subspace,
        AblationSpec(strength=2.0, layer_start=0, layer_end=n_layers),
        targets=targets,
        show_progress=False,
    )
    assert any(not torch.equal(target.module.weight, before[target.name]) for target in targets)

    snapshot.restore()
    for target in targets:
        assert torch.equal(target.module.weight, before[target.name]), target.name

    snapshot.release()
    assert snapshot.n_bytes == 0


def test_snapshot_survives_repeated_trials(fresh_model: tuple[object, object]) -> None:
    """The optimiser restores between every candidate; drift must be zero."""
    model, _ = fresh_model
    n_layers = model.config.n_layer
    subspace = _subspace(n_layers + 1, model.config.n_embd)
    targets = resolve_targets(model)
    snapshot = WeightSnapshot(targets)
    reference = {target.name: target.module.weight.detach().clone() for target in targets}

    for strength in (0.3, 1.7, 0.9):
        snapshot.restore()
        abliterate_model(
            model,
            subspace,
            AblationSpec(strength=strength, layer_start=0, layer_end=n_layers),
            targets=targets,
            show_progress=False,
        )

    snapshot.restore()
    for target in targets:
        assert torch.equal(target.module.weight, reference[target.name]), (
            f"{target.name} drifted across trials"
        )
