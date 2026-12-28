"""v5.4.1 — measure before cutting: separability-guided layer selection.

The tests exercise the mechanisms: separability is ordered correctly, the plan
respects its floor and cap, pruning zeroes weights without losing directions,
the journal replays the winnow operation to the saved digest, and the flag
surface is reachable from the config, the CLI and the plan.
"""

from __future__ import annotations

import pytest
import torch
from apostate.extraction import RefusalSubspace
from apostate.journal import BasisJournal, bind, replay_journal
from apostate.subspace import subspace_digest_of
from apostate.winnow import (
    LayerMeasure,
    apply_winnow,
    measure_layers,
    summarise_winnow,
    verify_winnow,
    winnow_plan,
)


def _basis(n_layers: int = 3, hidden: int = 4, k: int = 2) -> RefusalSubspace:
    directions = torch.zeros(n_layers, k, hidden)
    for layer in range(n_layers):
        directions[layer, 0, 0] = 1.0
        directions[layer, 1, 1] = 1.0
    return RefusalSubspace(
        directions=directions,
        weights=torch.ones(n_layers, k),
        explained_variance=torch.full((n_layers, k), 0.5),
        n_pairs=4,
        pca_components=k,
        orthogonalized=True,
        model_id="m",
    )


def _measures(separabilities: list[float]) -> list[LayerMeasure]:
    return [
        LayerMeasure(layer=index, separability=value, separation=value, signal=value)
        for index, value in enumerate(separabilities)
    ]


def test_separable_layers_score_above_parallel_ones() -> None:
    good = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    bad = torch.tensor([[[0.0, 1.0], [2.0, 0.0]]])

    measures = measure_layers(good, bad)

    assert measures[0].separability > 0.99  # orthogonal means: fully separable
    assert measures[1].separability < 1e-6  # parallel means: nothing to remove


def test_measure_layers_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        measure_layers(torch.zeros(2, 3, 4), torch.zeros(2, 3, 5))


def test_the_threshold_prunes_low_separability_layers() -> None:
    plan = winnow_plan(_measures([0.9, 0.01, 0.4]), threshold=0.1)

    assert plan.kept == [0, 2]
    assert plan.pruned == [1]


def test_the_minimum_floors_the_kept_set() -> None:
    plan = winnow_plan(_measures([0.2, 0.1, 0.05]), threshold=0.5, min_layers=2)

    assert plan.kept == [0, 1]
    assert plan.pruned == [2]


def test_the_cap_takes_the_best_layers() -> None:
    plan = winnow_plan(_measures([0.2, 0.5, 0.4, 0.3]), threshold=0.0, max_layers=2)

    assert plan.kept == [1, 2]
    assert plan.pruned == [0, 3]


def test_pruning_zeroes_weight_and_keeps_directions() -> None:
    basis = _basis()
    plan = winnow_plan(_measures([0.9, 0.01, 0.9]), threshold=0.1)

    pruned = apply_winnow(basis, plan)

    assert float(pruned.weights[1].abs().sum()) == 0.0
    assert float(pruned.weights[0].abs().sum()) > 0.0
    assert torch.equal(pruned.directions, basis.directions)
    assert subspace_digest_of(pruned) != subspace_digest_of(basis)


def test_verify_winnow_catches_a_tampered_weight() -> None:
    basis = _basis()
    plan = winnow_plan(_measures([0.9, 0.01, 0.9]), threshold=0.1)
    pruned = apply_winnow(basis, plan)
    assert verify_winnow(pruned, plan) == []

    tampered = RefusalSubspace(
        directions=pruned.directions,
        weights=pruned.weights.clone(),
        explained_variance=pruned.explained_variance,
        n_pairs=pruned.n_pairs,
        pca_components=pruned.pca_components,
        orthogonalized=pruned.orthogonalized,
        model_id=pruned.model_id,
    )
    tampered.weights[1, 0] = 1.0

    problems = verify_winnow(tampered, plan)
    assert any("still carries weight" in problem for problem in problems)


def test_the_journal_replays_the_winnow_operation() -> None:
    basis = _basis()
    plan = winnow_plan(_measures([0.9, 0.01, 0.9]), threshold=0.1)
    pruned = apply_winnow(basis, plan)

    journal = BasisJournal(model_id="m")
    bind(journal, "extract", before=basis, after=basis)
    bind(journal, "winnow", before=basis, after=pruned, parameters=plan.to_dict())

    replayed = replay_journal(basis, journal)
    assert replayed["ok"] is True
    assert replayed["digest"] == subspace_digest_of(pruned)


def test_the_config_exposes_the_winnow_keys() -> None:
    from apostate.config import Settings

    defaults = Settings().ablation
    assert defaults.winnow is False
    assert defaults.winnow_threshold == 0.0
    assert defaults.winnow_min_layers == 1
    assert defaults.winnow_max_layers is None

    configured = Settings.model_validate(
        {
            "ablation": {
                "winnow": True,
                "winnow_threshold": 0.05,
                "winnow_min_layers": 2,
                "winnow_max_layers": 8,
            }
        }
    )
    assert configured.ablation.winnow_threshold == 0.05


def test_the_config_rejects_an_inverted_layer_cap() -> None:
    from apostate.config import Settings

    with pytest.raises(ValueError, match="winnow_max_layers"):
        Settings.model_validate({"ablation": {"winnow_min_layers": 6, "winnow_max_layers": 2}})


def test_the_cli_exposes_the_winnow_flags() -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--winnow",
        "--winnow-threshold",
        "--winnow-min-layers",
        "--winnow-max-layers",
    ):
        assert flag in result.output


def test_the_plan_reports_the_winnow_settings() -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    plan = Apostate(
        Settings.model_validate(
            {"model": {"id": "x"}, "ablation": {"winnow": True, "winnow_threshold": 0.05}}
        )
    ).plan()

    assert plan["winnow"] is True
    assert plan["winnow_threshold"] == 0.05
    assert plan["winnow_min_layers"] == 1
    assert plan["winnow_max_layers"] is None


def test_the_summary_names_the_ratio() -> None:
    plan = winnow_plan(_measures([0.9, 0.01, 0.9]), threshold=0.1)
    summary = summarise_winnow(plan)

    assert summary["kept"] == [0, 2]
    assert summary["pruned"] == [1]
    assert summary["kept_ratio"] == pytest.approx(2 / 3, abs=1e-4)
