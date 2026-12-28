"""v5.4.2 — coefficient refinement: deterministic band sweeps after the search.

Heretic tunes a per-layer ablation kernel with a TPE optimizer; OBLITERATUS
optimizes a parametric bell curve over depth. Apostate keeps its no-optimizer
posture and refines by coordinate descent: contiguous depth bands, a fixed
multiplier grid, a hard evaluation budget, and a prompt-improvement rule. The
tests exercise the mechanics: band construction, the sweep's acceptance rule,
budget accounting, determinism, the journal operation, and the flag surface.
"""

from __future__ import annotations

import pytest
import torch
from apostate.extraction import RefusalSubspace
from apostate.journal import BasisJournal, bind, replay_journal
from apostate.refine import (
    RefineResult,
    band_layers,
    refine_schedule,
    summarise_refine,
)
from apostate.subspace import apply_schedule, subspace_digest_of


def _basis(n_layers: int = 4, hidden: int = 4, k: int = 2) -> RefusalSubspace:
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


def _rising_evaluator(trial: dict[int, float]) -> float:
    """Higher multipliers score better (lower is better)."""
    return -0.01 * sum(trial.values())


def test_bands_are_contiguous_balanced_and_ordered() -> None:
    bands = band_layers([3, 0, 1, 2], bands=2)

    assert [band.layers for band in bands] == [(0, 1), (2, 3)]
    assert [band.name for band in bands] == ["early", "mid"]
    assert sum(band.size for band in bands) == 4


def test_bands_collapse_to_layers_when_the_set_is_small() -> None:
    bands = band_layers([0, 1], bands=8)

    assert [band.layers for band in bands] == [(0,), (1,)]
    assert len(bands) == 2


def test_band_layers_rejects_an_empty_set_or_zero_bands() -> None:
    with pytest.raises(ValueError, match="no layers"):
        band_layers([], bands=4)
    with pytest.raises(ValueError, match="bands must be"):
        band_layers([0, 1], bands=0)


def test_the_sweep_keeps_strictly_improving_multipliers() -> None:
    result = refine_schedule(
        [0, 1, 2, 3],
        _rising_evaluator,
        baseline_score=0.0,
        bands=2,
        grid=(0.5, 1.5),
        budget=8,
    )

    assert result.improved is True
    assert result.schedule == {0: 1.5, 1: 1.5, 2: 1.5, 3: 1.5}
    assert result.evaluations == 4
    assert result.best_score < result.baseline_score


def test_tolerance_rejects_improvements_below_the_threshold() -> None:
    result = refine_schedule(
        [0, 1, 2, 3],
        _rising_evaluator,
        baseline_score=0.0,
        bands=2,
        grid=(0.5, 1.5),
        tolerance=10.0,
        budget=8,
    )

    assert result.improved is False
    assert result.schedule == {}
    assert result.best_score == result.baseline_score


def test_the_budget_is_a_hard_evaluation_cap() -> None:
    calls = 0

    def counting(trial: dict[int, float]) -> float:
        nonlocal calls
        calls += 1
        return -0.01 * sum(trial.values())

    result = refine_schedule(
        [0, 1, 2, 3],
        counting,
        baseline_score=0.0,
        bands=4,
        grid=(0.5, 0.75, 1.25, 1.5),
        budget=3,
    )

    assert result.evaluations == 3
    assert calls == 3
    assert len(result.trace) == 3


def test_the_sweep_is_deterministic_for_a_fixed_scorer() -> None:
    first = refine_schedule(
        [0, 1, 2, 3, 4, 5], _rising_evaluator, baseline_score=0.0, bands=3, budget=12
    )
    second = refine_schedule(
        [5, 4, 3, 2, 1, 0], _rising_evaluator, baseline_score=0.0, bands=3, budget=12
    )

    assert first.schedule == second.schedule
    assert first.to_dict() == second.to_dict()


def test_the_grid_must_be_positive_and_non_empty() -> None:
    with pytest.raises(ValueError, match="grid must not be empty"):
        refine_schedule([0, 1], _rising_evaluator, baseline_score=0.0, grid=())
    with pytest.raises(ValueError, match="grid values must be positive"):
        refine_schedule([0, 1], _rising_evaluator, baseline_score=0.0, grid=(0.0, 1.5))


def test_the_summary_reports_one_multiplier_per_band() -> None:
    result = refine_schedule(
        [0, 1, 2, 3],
        _rising_evaluator,
        baseline_score=0.0,
        bands=2,
        grid=(0.5, 1.5),
        budget=8,
    )
    summary = summarise_refine(result)

    assert [band["multiplier"] for band in summary["bands"]] == [1.5, 1.5]
    assert summary["schedule"] == {"0": 1.5, "1": 1.5, "2": 1.5, "3": 1.5}


def test_the_result_serialises_its_trace() -> None:
    result = refine_schedule(
        [0, 1], _rising_evaluator, baseline_score=0.0, bands=1, grid=(0.5,), budget=1
    )
    payload = result.to_dict()

    assert isinstance(result, RefineResult)
    assert payload["evaluations"] == 1
    assert payload["trace"][0]["multiplier"] == 0.5
    assert set(payload["trace"][0]) == {"band", "multiplier", "score", "improved"}


def test_the_journal_replays_the_refine_operation() -> None:
    basis = _basis()
    schedule = {1: 1.5, 2: 0.5}
    refined = apply_schedule(basis, schedule)

    journal = BasisJournal(model_id="m")
    bind(journal, "extract", before=basis, after=basis)
    bind(
        journal,
        "refine",
        before=basis,
        after=refined,
        parameters={"schedule": {str(layer): value for layer, value in schedule.items()}},
    )

    replayed = replay_journal(basis, journal)
    assert replayed["ok"] is True
    assert replayed["digest"] == subspace_digest_of(refined)


def test_the_config_exposes_the_refine_keys() -> None:
    from apostate.config import Settings

    defaults = Settings().search
    assert defaults.refine is False
    assert defaults.refine_bands == 4
    assert defaults.refine_budget == 8
    assert defaults.refine_tolerance == pytest.approx(0.01)

    configured = Settings.model_validate(
        {
            "search": {
                "refine": True,
                "refine_bands": 6,
                "refine_budget": 24,
                "refine_tolerance": 0.002,
            }
        }
    )
    assert configured.search.refine is True
    assert configured.search.refine_bands == 6
    assert configured.search.refine_budget == 24


def test_the_config_rejects_out_of_range_refine_values() -> None:
    from apostate.config import Settings

    with pytest.raises(ValueError):
        Settings.model_validate({"search": {"refine_bands": 0}})
    with pytest.raises(ValueError):
        Settings.model_validate({"search": {"refine_budget": -1}})


def test_the_cli_exposes_the_refine_flags() -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--refine",
        "--refine-bands",
        "--refine-budget",
        "--refine-tolerance",
    ):
        assert flag in result.output


def test_the_plan_reports_the_refine_settings() -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    plan = Apostate(
        Settings.model_validate({"model": {"id": "x"}, "search": {"refine": True}})
    ).plan()

    assert plan["refine"] is True
    assert plan["refine_bands"] == 4
    assert plan["refine_budget"] == 8
    assert plan["refine_tolerance"] == pytest.approx(0.01)
