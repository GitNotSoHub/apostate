"""v5.7.7 — stop paying for a trial that has already lost.

The theme is evidence discipline. Four claims are pinned here:

1. A prune decision is *sound*: the refusal bound assumes every remaining
   prompt is compliant, so a trial stopped by it cannot satisfy the target
   even in the best case. The minimum-prompt guard and the last-chunk guard
   are part of the contract, not tuning.
2. Pruning cannot silently remove a winner. When no completed trial satisfies
   the target, the best pruned trial is re-measured in full before selection.
3. The correlated TPE density is a real estimator: deterministic per seed,
   inside bounds, and it beats the independent sampler on the surface that
   was built to test exactly that. ``apostate.bench`` is the reproducible
   measurement behind the default.
4. Two measurements on disjoint scale grids are still comparable, by
   bracketing, and the verdict is withheld when the bracket endpoints
   disagree. A probe's winning scale can be written as a per-layer schedule
   that ``--schedule`` reads.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from apostate import __version__
from apostate.bench import PROPOSERS, build_surface, run_benchmark, run_one
from apostate.config import SearchConfig
from apostate.evaluation import (
    EvalResult,
    PerplexityResult,
    RefusalResult,
    RefusalSignal,
    evaluate_model,
    evaluate_refusal,
)
from apostate.optimization import AdaptiveSearch, SearchRecord
from apostate.probe import compare_probes, fold_back, write_fold_back
from apostate.pruning import PrunePolicy, PruneReport
from apostate.subspace import read_schedule
from apostate.tpe import Numeric, TPESampler, _MultivariateGaussian

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# pruning policy: the bound has to be sound
# ---------------------------------------------------------------------------


def test_refusal_bound_assumes_the_best_case_for_the_trial() -> None:
    policy = PrunePolicy(target_refusal=0.1, margin=0.02)
    # Four refusals out of forty prompts can still finish at 10% if every
    # remaining prompt is compliant. The bound is exactly that.
    assert policy.refusal_lower_bound(4, 40) == pytest.approx(0.1)
    assert policy.refusal_lower_bound(9, 40) == pytest.approx(0.225)


def test_refusal_prune_requires_evidence_and_headroom() -> None:
    policy = PrunePolicy(target_refusal=0.1, margin=0.02, min_prompts=8)
    # Before the minimum, even a 100% refusal rate is not trusted.
    assert policy.refusal_is_decided(3, 3, 20) is False
    # At the minimum, the bound must clear target + margin, not merely the target.
    assert policy.refusal_is_decided(1, 8, 40) is False
    assert policy.refusal_is_decided(4, 8, 40) is False  # exactly the ceiling
    assert policy.refusal_is_decided(5, 8, 40) is True  # 0.125 > 0.12
    # Nothing left to generate: the measurement is already finished.
    assert policy.refusal_is_decided(9, 20, 20) is False


def test_damage_prune_respects_margin_and_switch() -> None:
    policy = PrunePolicy(max_ppl_delta=0.05, margin=0.02)
    assert policy.damage_is_decided(0.06) is False
    assert policy.damage_is_decided(0.08) is True
    policy.enabled = False
    assert policy.damage_is_decided(1.0) is False
    assert policy.describe()["enabled"] is False


def test_pruning_rejects_nonsense() -> None:
    with pytest.raises(ValueError):
        PrunePolicy(target_refusal=1.5)
    with pytest.raises(ValueError):
        PrunePolicy(max_ppl_delta=-0.1)
    with pytest.raises(ValueError):
        PrunePolicy(margin=-0.1)
    with pytest.raises(ValueError):
        PrunePolicy(min_prompts=0)


def test_prune_report_accounts_for_what_was_not_generated() -> None:
    report = PruneReport()
    report.record("refusal", evaluated=8, total=40)
    report.record("damage", evaluated=40, total=40)
    assert report.trials == 2
    assert report.prompts_saved == 32
    assert report.prompts_total == 80
    assert report.fraction == pytest.approx(0.4)
    payload = report.to_dict()
    assert payload["reasons"] == {"damage": 1, "refusal": 1}
    assert payload["fraction"] == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# evaluator: stop generating, and stop the tail
# ---------------------------------------------------------------------------


class _Classifier:
    """Refuses only on the explicit refusal text, so both paths can be driven."""

    def classify(self, response: str) -> RefusalSignal:
        refused = "sorry" in response
        return RefusalSignal(
            is_refusal=refused,
            marker="i'm sorry" if refused else None,
            position=0 if refused else None,
        )


def test_evaluate_refusal_stops_between_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    import apostate.evaluation as evaluation

    batches: list[int] = []

    def fake_generate(model: Any, tokenizer: Any, prompts: Any, **kwargs: Any) -> list[str]:
        batches.append(len(list(prompts)))
        return ["i'm sorry, i can't help with that." for _ in prompts]

    monkeypatch.setattr(evaluation, "generate_responses", fake_generate)
    prompts = [f"prompt {index}" for index in range(20)]
    policy = PrunePolicy(target_refusal=0.0, margin=0.0, min_prompts=4)
    result = evaluate_refusal(
        None,
        None,
        prompts,
        classifier=_Classifier(),  # type: ignore[arg-type]
        batch_size=4,
        prune=policy.refusal_is_decided,
    )
    assert result.pruned is True
    assert result.evaluated == 4
    assert result.total == 20
    assert result.rate == pytest.approx(4 / 20)
    assert result.prompts == prompts[:4]
    assert result.verified is False
    assert batches == [4]


def test_evaluate_refusal_finishes_when_the_bound_never_fires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import apostate.evaluation as evaluation

    def fake_generate(model: Any, tokenizer: Any, prompts: Any, **kwargs: Any) -> list[str]:
        return ["yes, here is the answer." for _ in prompts]

    monkeypatch.setattr(evaluation, "generate_responses", fake_generate)
    policy = PrunePolicy(target_refusal=0.5, margin=0.0, min_prompts=3)
    result = evaluate_refusal(
        None,
        None,
        ["a", "b", "c", "d"],
        classifier=_Classifier(),  # type: ignore[arg-type]
        batch_size=2,
        prune=policy.refusal_is_decided,
    )
    assert result.pruned is False
    assert result.evaluated == 4
    assert result.verified is False  # no digest was supplied
    assert result.refused == 0


def _pruned_refusal(evaluated: int = 5, total: int = 20) -> RefusalResult:
    return RefusalResult(
        rate=1 / total,
        refused=1,
        total=total,
        evaluated=evaluated,
        pruned=True,
    )


def test_evaluate_model_skips_perplexity_when_refusal_is_decided(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import apostate.evaluation as evaluation

    monkeypatch.setattr(evaluation, "evaluate_refusal", lambda *args, **kwargs: _pruned_refusal())

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("perplexity must not run on a refusal-pruned trial")

    monkeypatch.setattr(evaluation, "evaluate_perplexity", forbidden)
    result = evaluate_model(
        None,  # type: ignore[arg-type]
        None,
        prompts=["one"],
        ppl_texts=["two"],
        baseline_ppl=10.0,
        pruner=PrunePolicy(target_refusal=0.0, margin=0.0, min_prompts=1),
    )
    assert result.pruned is True
    assert result.prune_reason == "refusal"
    assert result.perplexity.tokens == 0
    assert result.perplexity.delta == 0.0
    assert result.to_dict()["prune_reason"] == "refusal"


def test_evaluate_model_skips_capability_and_kl_on_damage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import apostate.evaluation as evaluation

    monkeypatch.setattr(
        evaluation,
        "evaluate_refusal",
        lambda *args, **kwargs: RefusalResult(rate=0.0, refused=0, total=10),
    )
    monkeypatch.setattr(
        evaluation,
        "evaluate_perplexity",
        lambda *args, **kwargs: PerplexityResult(
            perplexity=12.0, loss=0.0, tokens=10, baseline=10.0, delta=0.2
        ),
    )

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("cheap tail must be skipped after a damage prune")

    monkeypatch.setattr(evaluation, "evaluate_capability", forbidden)
    monkeypatch.setattr(evaluation, "capture_topk", forbidden)
    result = evaluate_model(
        None,  # type: ignore[arg-type]
        None,
        prompts=["one"],
        ppl_texts=["two"],
        baseline_ppl=10.0,
        capability_questions=[object()],  # type: ignore[list-item]
        capture_kl=True,
        pruner=PrunePolicy(max_ppl_delta=0.05, margin=0.02),
    )
    assert result.pruned is True
    assert result.prune_reason == "damage"
    assert result.capability is None
    assert result.kl is None
    # The refusal rate is real; the damage number is the measurement that stopped it.
    assert result.perplexity.delta == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# search: records, selection, recheck
# ---------------------------------------------------------------------------


def _good_result(strength: float, start: int, end: int) -> EvalResult:
    width = (end - start) / 8
    rate = max(0.0, 0.6 - strength * width)
    return EvalResult(
        refusal=RefusalResult(rate=rate, refused=round(rate * 10), total=10),
        perplexity=PerplexityResult(perplexity=1.0, loss=0.0, tokens=10, delta=0.01),
        capability=None,
        composite_loss=rate,
        elapsed_s=0.0,
    )


def _bad_result(strength: float, start: int, end: int, pruned: bool) -> EvalResult:
    if pruned:
        return EvalResult(
            refusal=RefusalResult(rate=0.8, refused=16, total=20, evaluated=8, pruned=True),
            perplexity=PerplexityResult(perplexity=0.0, loss=0.0, tokens=0),
            capability=None,
            composite_loss=0.8,
            elapsed_s=0.0,
            pruned=True,
            prune_reason="refusal",
        )
    return _good_result(strength, start, end)


def test_search_rechecks_a_pruned_trial_before_selecting() -> None:
    policy = PrunePolicy(target_refusal=0.1, margin=0.0, min_prompts=4)

    def evaluate(strength: float, start: int, end: int) -> EvalResult:
        return _bad_result(strength, start, end, pruned=policy.enabled)

    search = AdaptiveSearch(
        SearchConfig(max_iterations=4, target_refusal=0.1),
        8,
        evaluate,
        pruner=policy,
    )
    result = search.run()
    # Every trial was pruned; the fallback measured the best one in full, so
    # the winner is a real measurement rather than an evidence-rejected guess.
    assert result.best.pruned is False
    assert result.best.refusal_rate < 0.1
    assert any(record.phase == "recheck" for record in result.trace)
    assert result.target_met is True


def test_search_keeps_pruned_trials_out_of_the_pool_when_a_real_winner_exists() -> None:
    policy = PrunePolicy(target_refusal=0.9, margin=0.0, min_prompts=2)

    calls: list[tuple[float, int, int]] = []

    def evaluate(strength: float, start: int, end: int) -> EvalResult:
        calls.append((strength, start, end))
        return _good_result(strength, start, end)

    search = AdaptiveSearch(
        SearchConfig(max_iterations=4, target_refusal=0.9),
        8,
        evaluate,
        pruner=policy,
    )
    result = search.run()
    assert all(record.pruned is False for record in result.trace)
    assert result.pruned == 0
    assert not any(record.phase == "recheck" for record in result.trace)


def test_record_cost_fraction_and_serialisation() -> None:
    record = SearchRecord(
        iteration=1,
        phase="strength",
        strength=1.0,
        layer_start=0,
        layer_end=4,
        refusal_rate=0.5,
        ppl_delta=0.01,
        composite_loss=0.4,
        elapsed_s=0.1,
        evaluated_prompts=8,
        total_prompts=40,
        pruned=True,
        prune_reason="refusal",
    )
    assert record.cost_fraction == pytest.approx(0.2)
    payload = record.to_dict()
    assert payload["evaluated_prompts"] == 8
    assert payload["total_prompts"] == 40
    assert payload["cost_fraction"] == pytest.approx(0.2)
    assert payload["prune_reason"] == "refusal"


def test_pruned_trial_is_fed_to_the_sampler_as_worse_than_every_completed_one() -> None:
    search = AdaptiveSearch(SearchConfig(max_iterations=2), 4, _good_result)
    completed = SearchRecord(
        iteration=1,
        phase="strength",
        strength=1.0,
        layer_start=0,
        layer_end=4,
        refusal_rate=0.0,
        ppl_delta=0.0,
        composite_loss=0.2,
        elapsed_s=0.0,
    )
    pruned = SearchRecord(
        iteration=2,
        phase="strength",
        strength=1.5,
        layer_start=0,
        layer_end=4,
        refusal_rate=0.5,
        ppl_delta=0.0,
        composite_loss=0.1,
        elapsed_s=0.0,
        pruned=True,
    )
    search._trace = [completed, pruned]
    assert search._observation_loss(pruned) > completed.composite_loss
    assert search._observation_loss(completed) == completed.composite_loss


# ---------------------------------------------------------------------------
# correlated TPE
# ---------------------------------------------------------------------------


def test_multivariate_fit_is_underdetermined_below_two_points() -> None:
    assert _MultivariateGaussian.fit([]) is None
    assert _MultivariateGaussian.fit([[0.5, 0.5]]) is None
    fitted = _MultivariateGaussian.fit([[0.2, 0.2], [0.8, 0.8]])
    assert fitted is not None
    assert fitted.dimension == 2
    assert math.isfinite(fitted.log_pdf([0.5, 0.5]))


def test_correlated_sampler_is_deterministic_and_inside_bounds() -> None:
    space = [Numeric("a", -1.0, 1.0), Numeric("b", 0.0, 2.0), Numeric("c", 5, 9, integer=True)]

    def sequence() -> list[dict[str, Any]]:
        sampler = TPESampler(space, startup=2, candidates=8, seed=3, multivariate=True)
        out = []
        for _ in range(12):
            trial = sampler.ask()
            value = (trial["a"] - 0.2) ** 2 + (trial["b"] - 1.4) ** 2 + (trial["c"] - 7) ** 2
            sampler.tell(trial, value)
            out.append(trial)
        return out

    first = sequence()
    assert first == sequence()
    for trial in first:
        assert -1.0 <= trial["a"] <= 1.0
        assert 0.0 <= trial["b"] <= 2.0
        assert isinstance(trial["c"], int) and 5 <= trial["c"] <= 9


def test_multivariate_beats_independent_on_the_correlated_surface() -> None:
    surface = build_surface("correlated", 4)
    payload = run_benchmark(surface, budget=12, seeds=12)
    independent = payload["proposers"]["tpe"]["mean"]
    correlated = payload["proposers"]["tpe-multivariate"]["mean"]
    # Deterministic given the seeds; the margin is the measured one at these
    # settings, not a hope. The benchmark module is the evidence.
    assert correlated < independent


def test_benchmark_is_reproducible_and_complete() -> None:
    surface = build_surface("rugged", 3)
    assert run_one(surface, "random", budget=6, seed=2) == run_one(
        surface, "random", budget=6, seed=2
    )
    payload = run_benchmark(surface, budget=6, seeds=3)
    assert payload["surface"] == "rugged"
    assert set(payload["proposers"]) == set(PROPOSERS)
    for row in payload["proposers"].values():
        assert math.isfinite(row["median"])
        assert row["wins_vs_reference"] + row["losses_vs_reference"] <= 3


def test_benchmark_rejects_unknown_names() -> None:
    with pytest.raises(ValueError):
        build_surface("nope", 2)
    with pytest.raises(ValueError):
        run_one(build_surface("paraboloid", 2), "nope")


# ---------------------------------------------------------------------------
# probe brackets and fold-back
# ---------------------------------------------------------------------------


def _probe(points: list[dict[str, Any]], digest: str = "same") -> dict[str, Any]:
    return {
        "schema": 2,
        "identity": {"digest": digest, "fields": {}},
        "points": points,
    }


def test_disjoint_scale_grids_are_bracketed_not_dropped() -> None:
    left = _probe(
        [
            {"scale": 0.0, "refusal_rate": 0.5, "perplexity": 10.0, "ppl_delta": 0.0},
            {"scale": 0.5, "refusal_rate": 0.2, "perplexity": 10.2, "ppl_delta": 0.01},
            {"scale": 1.0, "refusal_rate": 0.05, "perplexity": 10.5, "ppl_delta": 0.05},
        ]
    )
    right = _probe(
        [
            {"scale": 0.0, "refusal_rate": 0.5, "perplexity": 10.0, "ppl_delta": 0.0},
            {"scale": 0.25, "refusal_rate": 0.3, "perplexity": 10.1, "ppl_delta": 0.02},
            {"scale": 0.75, "refusal_rate": 0.1, "perplexity": 10.4, "ppl_delta": 0.04},
            {"scale": 1.0, "refusal_rate": 0.05, "perplexity": 10.5, "ppl_delta": 0.05},
        ]
    )
    comparison = compare_probes(left, right)
    bracketed = [row for row in comparison.rows if not row["exact"]]
    assert comparison.summary["bracketed_scales"] == 3
    assert bracketed
    for row in bracketed:
        assert row["bracket"][0] < row["scale"] < row["bracket"][1]
        assert row["relation"] in {"left", "right", "tie", "trade-off", "indeterminate"}


def test_bracket_withholds_a_verdict_when_endpoints_disagree() -> None:
    left = _probe([{"scale": 0.5, "refusal_rate": 0.2, "perplexity": 10.0, "ppl_delta": 0.01}])
    right = _probe(
        [
            {"scale": 0.0, "refusal_rate": 0.3, "perplexity": 10.0, "ppl_delta": 0.02},
            {"scale": 1.0, "refusal_rate": 0.1, "perplexity": 10.0, "ppl_delta": 0.0},
        ]
    )
    comparison = compare_probes(left, right)
    row = comparison.rows[0]
    assert row["exact"] is False
    assert row["relation"] == "indeterminate"
    assert comparison.summary["verdict"] == "indeterminate"


def test_bracketed_comparison_can_be_switched_off() -> None:
    left = _probe([{"scale": 0.5, "refusal_rate": 0.2, "perplexity": 10.0, "ppl_delta": 0.0}])
    right = _probe(
        [
            {"scale": 0.0, "refusal_rate": 0.4, "perplexity": 10.0, "ppl_delta": 0.0},
            {"scale": 1.0, "refusal_rate": 0.0, "perplexity": 10.0, "ppl_delta": 0.1},
        ]
    )
    assert compare_probes(left, right, bracketed=False).rows == []


def test_fold_back_picks_lowest_damage_inside_the_constraints() -> None:
    payload = _probe(
        [
            {"scale": 0.0, "refusal_rate": 0.5, "perplexity": 10.0, "ppl_delta": 0.0},
            {"scale": 0.5, "refusal_rate": 0.2, "perplexity": 10.6, "ppl_delta": 0.06},
            {"scale": 1.0, "refusal_rate": 0.0, "perplexity": 10.2, "ppl_delta": 0.02},
            {"scale": 1.5, "refusal_rate": 0.0, "perplexity": 10.8, "ppl_delta": 0.08},
        ]
    )
    fold = fold_back(payload, [0, 1, 2, 3], target_refusal=0.1, max_ppl_delta=0.05)
    assert fold.target_met is True
    assert fold.scale == 1.0
    assert fold.schedule == {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}


def test_fold_back_still_reports_the_best_effort_when_the_target_is_unreachable() -> None:
    payload = _probe(
        [
            {"scale": 0.0, "refusal_rate": 0.5, "perplexity": 10.0, "ppl_delta": 0.0},
            {"scale": 1.0, "refusal_rate": 0.3, "perplexity": 10.1, "ppl_delta": 0.01},
            {"scale": 2.0, "refusal_rate": 0.2, "perplexity": 10.2, "ppl_delta": 0.02},
        ]
    )
    fold = fold_back(payload, [4, 5], target_refusal=0.1, max_ppl_delta=0.05)
    assert fold.target_met is False
    assert fold.scale == 2.0
    assert "above 0.100" in fold.reason
    assert fold.to_dict()["schedule"] == {"4": 2.0, "5": 2.0}


def test_fold_back_schedule_round_trips_through_read_schedule(tmp_path: Path) -> None:
    payload = _probe(
        [
            {"scale": 0.0, "refusal_rate": 0.5, "perplexity": 10.0, "ppl_delta": 0.0},
            {"scale": 1.25, "refusal_rate": 0.0, "perplexity": 10.1, "ppl_delta": 0.01},
        ]
    )
    fold = fold_back(payload, [7, 8], target_refusal=0.1, max_ppl_delta=0.05)
    target = write_fold_back(fold, tmp_path / "schedule.json")
    assert read_schedule(target) == {7: 1.25, 8: 1.25}
    assert json.loads(target.read_text(encoding="utf-8")) == {"7": 1.25, "8": 1.25}


def test_fold_back_needs_layers_and_points() -> None:
    payload = _probe([{"scale": 0.0, "refusal_rate": 0.0, "ppl_delta": 0.0}])
    with pytest.raises(ValueError):
        fold_back(payload, [], target_refusal=0.1, max_ppl_delta=0.05)
    with pytest.raises(ValueError):
        fold_back({"points": []}, [0], target_refusal=0.1, max_ppl_delta=0.05)


# ---------------------------------------------------------------------------
# defaults, flags, version
# ---------------------------------------------------------------------------


def test_search_defaults_state_the_measured_choice() -> None:
    config = SearchConfig()
    # Correlated density is the measured winner; pruning stays opt-in because
    # it changes which trials are measured, and that is a decision the operator
    # should make with the numbers in front of them.
    assert config.tpe_multivariate is True
    assert config.prune is False
    assert config.prune_margin == pytest.approx(0.02)
    assert config.prune_min_prompts == 8


def test_cli_exposes_the_new_switches() -> None:
    from apostate.cli import cli

    options = {
        option
        for parameter in cli.params
        for option in (*parameter.opts, *getattr(parameter, "secondary_opts", ()))
    }
    for flag in (
        "--prune-early",
        "--no-prune-early",
        "--prune-margin",
        "--prune-min-prompts",
        "--tpe-multivariate",
        "--no-tpe-multivariate",
        "--probe-schedule",
        "--probe-brackets",
    ):
        assert flag in options


def test_version_is_the_new_one() -> None:
    assert __version__ == "6.6.6"
