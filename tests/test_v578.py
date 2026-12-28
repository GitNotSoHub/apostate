"""v5.7.8 — the fast path is the complete path.

The carried gaps were all seams where a run silently changed shape:

1. norm preservation fell back to the in-place engine because the rescale is
   not linear in the coefficient;
2. the probe's winning scale reached the basis only through a file the operator
   had to remember to pass;
3. a block-indexed schedule was applied to subspace rows, landing one layer
   early;
4. the kernel family had no signal-proportional shape.

This suite pins the fixes: the hook reproduces the in-place norm-preserving edit
to float noise, the quadratic gain is the matrix gain, the energy kernel is
proportional, the schedule translation is explicit, and the benchmark can gate
its own default.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from apostate import __version__, bench
from apostate.ablation import (
    AblationSpec,
    abliterate_model,
    layer_energy,
    resolve_targets,
    strength_profile,
)
from apostate.adapter_space import DeltaView, build_reference
from apostate.cli import cli
from apostate.config import AblationMode
from apostate.extraction import RefusalSubspace
from apostate.kernels import KERNELS, kernel_profile, kernel_weight
from apostate.pruning import PrunePolicy
from apostate.subspace import read_schedule, schedule_rows
from apostate.surgery import (
    preserve_row_norms,
    row_norm_gain,
    row_norm_gain_from_projection,
)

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


def _spec(layers: int, **overrides: object) -> AblationSpec:
    values: dict[str, object] = {
        "strength": 0.7,
        "layer_start": 0,
        "layer_end": layers,
        "taper": 0,
        "kernel": "flat",
        "attn_scale": 1.0,
        "mlp_scale": 1.0,
        "norm_preserve": False,
    }
    values.update(overrides)
    return AblationSpec(**values)  # type: ignore[arg-type]


def _logits(model: object) -> torch.Tensor:
    return model(torch.tensor([[1, 2, 3, 4]]), use_cache=False).logits.clone()  # type: ignore[operator]


# ---------------------------------------------------------------------------
# version
# ---------------------------------------------------------------------------


def test_version_is_578() -> None:
    assert __version__ == "6.6.6"


# ---------------------------------------------------------------------------
# the gain rule
# ---------------------------------------------------------------------------


def test_row_norm_gain_matches_the_in_place_rule() -> None:
    original = torch.tensor([[1.0, 0.0], [0.0, 0.0], [2.0, 0.0]])
    projected = torch.tensor([[0.5, 0.0], [0.0, 0.0], [4.0, 0.0]])
    before = torch.linalg.vector_norm(original, dim=-1, keepdim=True)
    after = torch.linalg.vector_norm(projected, dim=-1, keepdim=True)
    gain = row_norm_gain(before, after, 1.5)
    # A row the projection shrank is restored, but never past the cap.
    assert gain[0, 0].item() == pytest.approx(1.5)
    # A row that grew keeps its scale: the gain only ever restores.
    assert gain[2, 0].item() == pytest.approx(1.0)
    # A fully removed row is not amplified from the numerical floor.
    assert gain[1, 0].item() == pytest.approx(1.0)
    assert torch.allclose(preserve_row_norms(original, projected, 1.5), projected * gain)


def test_quadratic_gain_matches_the_matrix_gain() -> None:
    torch.manual_seed(3)
    weight = torch.randn(6, 10)
    delta = torch.randn(6, 10)
    before_sq = (weight * weight).sum(dim=1)
    dot = (weight * delta).sum(dim=1)
    projected_sq = (delta * delta).sum(dim=1)
    for scale in (0.0, 0.25, 0.8, 1.5):
        # The factors carry the signed change, so the edited row is W + λd.
        expected = row_norm_gain(
            torch.linalg.vector_norm(weight, dim=1),
            torch.linalg.vector_norm(weight + scale * delta, dim=1),
            1.5,
        )
        measured = row_norm_gain_from_projection(before_sq, dot, projected_sq, scale, 1.5)
        assert torch.allclose(measured, expected, atol=1e-6), scale


def test_norm_preserving_view_matches_in_place(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)
    spec = _spec(layers, norm_preserve=True, norm_max_gain=1.5)
    targets = resolve_targets(model)

    reference = build_reference(model, subspace, spec, targets=targets)
    assert reference.norm
    view = DeltaView(model, reference.factors, norm=reference.norm)
    try:
        view.set_scales(reference.coefficients(spec))
        hooked = _logits(model)
    finally:
        view.close()

    abliterate_model(model, subspace, spec, targets=targets, show_progress=False)
    in_place = _logits(model)
    assert torch.allclose(hooked, in_place, atol=2e-5)


def test_norm_view_rolls_back_exactly(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)
    spec = _spec(layers, norm_preserve=True)
    reference = build_reference(model, subspace, spec, targets=resolve_targets(model))
    before = _logits(model)
    with DeltaView(model, reference.factors, norm=reference.norm) as view:
        view.scale_all(1.0)
        _ = _logits(model)
    after = _logits(model)
    assert torch.equal(before, after)


def test_reference_without_norm_has_no_profiles(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)
    reference = build_reference(model, subspace, _spec(layers))
    assert reference.norm is None


# ---------------------------------------------------------------------------
# low-rank reference parity
# ---------------------------------------------------------------------------


def test_low_rank_reference_matches_the_truncated_in_place_edit(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)
    spec = _spec(layers, mode=AblationMode.LOW_RANK, rank=2)
    targets = resolve_targets(model)

    reference = build_reference(model, subspace, spec, targets=targets)
    view = DeltaView(model, reference.factors)
    try:
        view.set_scales(reference.coefficients(spec))
        hooked = _logits(model)
    finally:
        view.close()

    abliterate_model(model, subspace, spec, targets=targets, show_progress=False)
    in_place = _logits(model)
    assert torch.allclose(hooked, in_place, atol=1e-3)


# ---------------------------------------------------------------------------
# energy kernel
# ---------------------------------------------------------------------------


def test_kernel_family_names_the_energy_shape() -> None:
    assert "energy" in KERNELS


def test_kernel_weight_rejects_the_energy_shape() -> None:
    with pytest.raises(ValueError, match="subspace weights"):
        kernel_weight(0.5, kernel="energy")


def test_energy_profile_is_proportional_and_zero_outside_the_range() -> None:
    spec = _spec(4, kernel="energy", layer_start=1, layer_end=4, strength=1.0)
    profile = strength_profile(4, spec, energy=[9.0, 0.5, 2.0, 1.0])
    assert profile[0] == 0.0
    assert profile[1] == pytest.approx(0.5 / 2.0)
    assert profile[2] == pytest.approx(1.0)
    assert profile[3] == pytest.approx(0.5)


def test_energy_profile_requires_weights() -> None:
    with pytest.raises(ValueError, match="energy"):
        strength_profile(3, _spec(3, kernel="energy"))


def test_layer_energy_uses_the_embedding_offset() -> None:
    subspace = _subspace(3, 8)
    with torch.no_grad():
        subspace.weights.zero_()
        subspace.weights[:, 0] = torch.tensor([0.0, 1.0, 2.0, 3.0])
    energy = layer_energy(subspace, 3)
    assert energy == pytest.approx([1.0, 2.0, 3.0])


def test_kernel_profile_energy_shape() -> None:
    profile = kernel_profile(
        4,
        start=0,
        end=4,
        kernel="energy",
        energy=[1.0, 2.0, 4.0, 0.0],
    )
    assert profile == pytest.approx([0.25, 0.5, 1.0, 0.0])


def test_ablation_spec_accepts_energy() -> None:
    spec = _spec(3, kernel="energy")
    assert spec.kernel == "energy"


def test_reference_coefficients_carry_the_energy_shape(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)
    with torch.no_grad():
        subspace.weights[:, 0] = torch.linspace(0.1, 1.0, layers + 1)
    reference = build_reference(model, subspace, _spec(layers))
    assert reference.energy is not None
    flat = reference.coefficients(_spec(layers))
    energy = reference.coefficients(_spec(layers, kernel="energy"))
    assert flat != energy
    assert max(energy.values()) <= max(flat.values()) + 1e-9


# ---------------------------------------------------------------------------
# schedule translation
# ---------------------------------------------------------------------------


def test_schedule_rows_offsets_block_layers() -> None:
    rows = schedule_rows({0: 1.0, 3: 0.5}, n_rows=5, n_blocks=4)
    assert rows == {1: 1.0, 4: 0.5}


def test_schedule_rows_leaves_a_row_aligned_subspace_alone() -> None:
    assert schedule_rows({0: 1.0}, n_rows=4, n_blocks=4) == {0: 1.0}


def test_schedule_rows_rejects_a_layer_outside_the_model() -> None:
    with pytest.raises(ValueError, match="outside the model"):
        schedule_rows({4: 1.0}, n_rows=5, n_blocks=4)


def test_schedule_rows_rejects_a_non_finite_coefficient() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        schedule_rows({0: float("nan")}, n_rows=5, n_blocks=4)


# ---------------------------------------------------------------------------
# schedule reader
# ---------------------------------------------------------------------------


def test_read_schedule_rejects_a_negative_coefficient(tmp_path: Path) -> None:
    path = tmp_path / "schedule.json"
    path.write_text('{"0": -1.0}', encoding="utf-8")
    with pytest.raises(ValueError, match="negative"):
        read_schedule(path)


def test_read_schedule_rejects_a_non_finite_coefficient(tmp_path: Path) -> None:
    path = tmp_path / "schedule.json"
    path.write_text('{"0": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="not finite"):
        read_schedule(path)


def test_read_schedule_rejects_a_non_numeric_coefficient(tmp_path: Path) -> None:
    path = tmp_path / "schedule.json"
    path.write_text('{"0": "hard"}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-numeric"):
        read_schedule(path)


def test_read_schedule_rejects_a_non_numeric_key(tmp_path: Path) -> None:
    path = tmp_path / "schedule.json"
    path.write_text('{"middle": 1.0}', encoding="utf-8")
    with pytest.raises(ValueError, match="layer index"):
        read_schedule(path)


# ---------------------------------------------------------------------------
# prune policy
# ---------------------------------------------------------------------------


def test_prune_policy_from_search_reads_the_config() -> None:
    search = SimpleNamespace(
        target_refusal=0.1,
        max_ppl_delta=0.04,
        prune_margin=0.03,
        prune_min_prompts=6,
        prune=True,
    )
    policy = PrunePolicy.from_search(search)
    assert policy.target_refusal == 0.1
    assert policy.max_ppl_delta == 0.04
    assert policy.margin == 0.03
    assert policy.min_prompts == 6
    assert policy.enabled is True


def test_prune_policy_from_mapping_defaults_to_enabled() -> None:
    policy = PrunePolicy.from_search({"target_refusal": 0.2})
    assert policy.target_refusal == 0.2
    assert policy.margin == 0.02
    assert policy.min_prompts == 8


# ---------------------------------------------------------------------------
# benchmark gate
# ---------------------------------------------------------------------------


def _bench_payload(good: float, bad: float) -> dict[str, object]:
    return {
        "surface": "fixture",
        "dimension": 2,
        "budget": 4,
        "seeds": 2,
        "note": "fixture",
        "proposers": {
            "tpe": {"median": bad},
            "tpe-multivariate": {"median": good},
        },
    }


def test_check_improvement_passes_when_the_candidate_wins() -> None:
    assert bench.check_improvement([_bench_payload(0.1, 0.2)]) == []


def test_check_improvement_flags_a_tie() -> None:
    failures = bench.check_improvement([_bench_payload(0.2, 0.2)])
    assert len(failures) == 1
    assert "did not beat" in failures[0]


def test_check_improvement_flags_a_missing_proposer() -> None:
    failures = bench.check_improvement([{"surface": "x", "proposers": {}}])
    assert "missing" in failures[0]


def test_bench_cli_writes_the_document(tmp_path: Path) -> None:
    destination = tmp_path / "bench.json"
    code = bench.main(
        [
            "--surface",
            "paraboloid",
            "--dimension",
            "2",
            "--budget",
            "4",
            "--seeds",
            "2",
            "--output",
            str(destination),
        ]
    )
    assert code == 0
    document = json.loads(destination.read_text(encoding="utf-8"))
    assert document["apostate_version"] == __version__
    assert document["payloads"][0]["surface"] == "paraboloid"


def test_bench_gate_exits_nonzero_on_a_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        bench,
        "run_benchmark",
        lambda *args, **kwargs: _bench_payload(0.3, 0.2),
    )
    code = bench.main(
        ["--surface", "paraboloid", "--seeds", "2", "--json", "--require-improvement"]
    )
    assert code == 1


# ---------------------------------------------------------------------------
# CLI surface
# ---------------------------------------------------------------------------


def test_cli_exposes_probe_apply() -> None:
    names = {parameter.name for parameter in cli.params}
    assert "probe_apply" in names


def test_cli_kernel_choice_includes_energy() -> None:
    choices = {
        parameter.name: parameter.type.choices  # type: ignore[attr-defined]
        for parameter in cli.params
        if parameter.name == "kernel"
    }
    assert "energy" in choices["kernel"]
