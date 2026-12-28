"""v5.8.5 - refusal objective, live composition, named exclusions."""

from __future__ import annotations

import copy

import pytest
import torch
from apostate import __version__, bench
from apostate.ablation import AblationSpec, abliterate_model
from apostate.adapter import distill_adapter, train_adapter
from apostate.cli import cli
from apostate.extraction import RefusalSubspace
from apostate.live import AdapterMeasurer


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


def _parts(fresh_model: object) -> tuple[object, object, torch.Tensor]:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)
    spec = AblationSpec(strength=0.7, layer_start=0, layer_end=layers)
    teacher = copy.deepcopy(model)
    abliterate_model(teacher, subspace, spec, show_progress=False)
    return model, teacher, torch.tensor([[1, 2, 3, 4]])


def test_version_is_585() -> None:
    assert __version__ == "6.6.6"


def test_refusal_objective_uses_the_teacher_and_benign_batches(fresh_model: object) -> None:
    model, teacher, batch = _parts(fresh_model)
    report = train_adapter(
        model,
        [batch],
        teacher_model=teacher,
        benign_inputs=[batch],
        steps=1,
        rank=2,
        seed=3,
    )
    training = report.training
    assert training["mode"] == "refusal"
    assert training["seed"] == 3
    assert training["harmful_batches"] == 1
    assert training["benign_batches"] == 1
    assert training["parameters"] > 0
    assert training["loss_first"] is not None
    assert training["loss_last"] is not None
    assert report.factors


def test_plain_training_still_reports_lm(fresh_model: object) -> None:
    model, _, batch = _parts(fresh_model)
    report = train_adapter(model, [batch], steps=1, rank=2)
    assert report.training["mode"] == "lm"
    assert report.training["benign_batches"] == 0


def test_distillation_records_the_seed(fresh_model: object) -> None:
    model, teacher, batch = _parts(fresh_model)
    report = distill_adapter(model, teacher, [batch], steps=1, rank=2, seed=7)
    assert report.training["seed"] == 7


def test_live_refusal_surface_composes_refusal_and_damage() -> None:
    class Fake:
        def measure(self, scale: float) -> dict[str, float]:
            return {"refusal_rate": 0.2, "ppl_delta": 0.15}

    surface = bench.live_refusal_surface(Fake(), budget=0.05)
    assert surface.value([0.5]) == pytest.approx(0.2 + 10.0 * (0.15 - 0.05))


def test_measurer_objective_matches_the_surface() -> None:
    measurer = AdapterMeasurer.__new__(AdapterMeasurer)
    measurer.measure = lambda scale: {"refusal_rate": 0.2, "ppl_delta": 0.1}  # type: ignore[method-assign]
    assert measurer.objective(1.0, budget=0.05) == pytest.approx(0.2 + 10.0 * 0.05)


def test_cli_exposes_probe_exclude() -> None:
    names = {parameter.name for parameter in cli.params}
    assert "probe_exclude" in names
