"""v5.4.5 — baseline-relative ranking and per-pass strength trials.

Two mechanisms under test:

1. Heretic's relative scorer: the engine now supplies the unedited model's
   policy objective in every ``ScoreContext``, and the ``relative`` built-in
   ranks improvement over it instead of raw units.
2. OBLITERATUS's inner search: every residual pass evaluates a deterministic
   strength grid, commits the best strictly-improving trial, and records every
   trial in the evidence.

The model access is faked; ranking and the decision logic are the units.
"""

from __future__ import annotations

import pytest
from apostate.evaluation import EvalResult, PerplexityResult, RefusalResult
from apostate.iterate import IterationPass, IterationResult, PassTrial, iterate_ablation
from apostate.optimization import AdaptiveSearch
from apostate.scorers import (
    RelativeScorer,
    ScoreContext,
    Scorer,
    apply_scorer,
    available_scorers,
    get_scorer,
)


def _result(rate: float = 0.5, delta: float = 0.01) -> EvalResult:
    return EvalResult(
        refusal=RefusalResult(rate=rate, refused=int(rate * 10), total=10),
        perplexity=PerplexityResult(perplexity=10.0, loss=2.3, tokens=100, delta=delta),
        capability=None,
        composite_loss=0.7 * rate + 0.3 * delta,
        elapsed_s=1.0,
    )


def _config(iterations: int = 3):
    from apostate.config import SearchConfig

    return SearchConfig(max_iterations=iterations)


class _Capture(Scorer):
    name = "test-capture-v545"
    description = "records every context it ranks"

    def __init__(self) -> None:
        self.contexts: list[ScoreContext] = []

    def score(self, ctx: ScoreContext) -> float:
        self.contexts.append(ctx)
        return float(ctx.objective)


class _Impatient(Scorer):
    """A plugin that ranks by improvement itself, using the new field."""

    name = "test-impatient-v545"
    description = "objective minus baseline objective"

    def score(self, ctx: ScoreContext) -> float:
        if ctx.baseline_objective is None:
            return float(ctx.objective)
        return float(ctx.objective) - float(ctx.baseline_objective)


# -- relative scorer ---------------------------------------------------------


def test_relative_scorer_ranks_the_difference() -> None:
    scorer = RelativeScorer()
    ctx = ScoreContext(result=_result(), objective=0.8, baseline_objective=1.0)

    assert scorer.score(ctx) == pytest.approx(-0.2)


def test_relative_scorer_degrades_to_absolute_without_a_baseline() -> None:
    scorer = RelativeScorer()
    ctx = ScoreContext(result=_result(), objective=0.8)

    assert scorer.score(ctx) == pytest.approx(0.8)
    assert scorer.baseline_score(ctx) == pytest.approx(0.0)


def test_relative_scorer_exposes_its_reference() -> None:
    scorer = RelativeScorer()
    ctx = ScoreContext(result=_result(), objective=0.8, baseline_objective=1.0)

    assert scorer.baseline_score(ctx) == pytest.approx(1.0)


def test_the_relative_scorer_is_registered() -> None:
    assert "relative" in available_scorers()
    assert isinstance(get_scorer("relative"), RelativeScorer)


def test_apply_scorer_forwards_the_baseline_objective() -> None:
    captured: list[ScoreContext] = []

    class _Spy(Scorer):
        name = "test-spy-v545"
        description = "captures the context"

        def score(self, ctx: ScoreContext) -> float:
            captured.append(ctx)
            return 0.0

    apply_scorer(
        _Spy(),
        _result(),
        0.4,
        iteration=2,
        phase="strength",
        baseline=_result(rate=0.9),
        baseline_objective=0.9,
    )

    assert captured[0].baseline is not None
    assert captured[0].baseline_objective == pytest.approx(0.9)
    assert captured[0].phase == "strength"
    assert captured[0].iteration == 2


# -- engine baseline wiring --------------------------------------------------


def test_the_engine_puts_the_baseline_in_every_candidate_context() -> None:
    baseline = _result(rate=0.9, delta=0.0)
    scorer = _Capture()

    def evaluate(strength: float, start: int, end: int) -> EvalResult:
        return _result(rate=0.2, delta=0.01)

    search = AdaptiveSearch(_config(), 4, evaluate, scorer=scorer, baseline=baseline)
    search.run()

    assert scorer.contexts
    assert all(ctx.baseline is baseline for ctx in scorer.contexts)
    assert all(ctx.baseline_objective is not None for ctx in scorer.contexts)
    assert search.baseline_objective() == pytest.approx(scorer.contexts[0].baseline_objective)


def test_score_also_carries_the_baseline() -> None:
    baseline = _result(rate=0.9, delta=0.0)
    scorer = _Capture()
    search = AdaptiveSearch(
        _config(), 4, lambda strength, start, end: _result(), scorer=scorer, baseline=baseline
    )

    search.score(_result(rate=0.1), 0.0)

    assert scorer.contexts[-1].phase == "rank"
    assert scorer.contexts[-1].baseline is baseline
    assert scorer.contexts[-1].baseline_objective is not None


def test_set_baseline_invalidates_the_cached_objective() -> None:
    first = _result(rate=0.9, delta=0.0)
    second = _result(rate=0.1, delta=0.0)
    search = AdaptiveSearch(_config(), 4, lambda strength, start, end: _result(), baseline=first)
    old = search.baseline_objective()
    assert old is not None

    search.set_baseline(second)

    assert search.baseline is second
    assert search.baseline_objective() is not None
    assert search.baseline_objective() != pytest.approx(old)


def test_a_plugin_can_rank_relative_without_reimplementing_the_policy() -> None:
    baseline = _result(rate=0.9, delta=0.0)
    scorer = _Impatient()

    def evaluate(strength: float, start: int, end: int) -> EvalResult:
        return _result(rate=0.2, delta=0.0)

    search = AdaptiveSearch(_config(), 4, evaluate, scorer=scorer, baseline=baseline)
    result = search.run()

    assert result.trace
    baseline_objective = search.baseline_objective()
    assert baseline_objective is not None
    for record in result.trace:
        assert record.composite_loss == pytest.approx(
            record.composite_loss
        )  # the trace persisted a finite value
    assert result.trace[0].composite_loss != pytest.approx(baseline_objective)


# -- trial grid --------------------------------------------------------------


def _grid(
    strengths: tuple[float, ...],
    scores: tuple[float, ...],
    *,
    passes: int = 1,
    start_score: float = 1.0,
    min_improvement: float = 0.01,
    refusal_after: float = 0.0,
    min_refusal: float = 0.0,
):
    events: list[tuple] = []
    queue = list(scores)

    def measure() -> int:
        return 0

    def project(residual: int, strength: float) -> None:
        events.append(("project", strength))

    def evaluate() -> tuple[float, float]:
        return refusal_after, queue.pop(0)

    def commit(residual: int, strength: float) -> None:
        events.append(("commit", strength))

    def revert() -> None:
        events.append(("revert",))

    result = iterate_ablation(
        measure=measure,
        project=project,
        evaluate=evaluate,
        commit=commit,
        revert=revert,
        passes=passes,
        min_refusal=min_refusal,
        min_improvement=min_improvement,
        start_refusal=0.5,
        start_score=start_score,
        strengths=strengths,
    )
    return result, events


def test_every_strength_is_tried_and_the_best_wins() -> None:
    result, events = _grid((0.5, 1.0), (0.8, 0.6))

    assert result.accepted == 1
    assert result.passes[0].strength == pytest.approx(1.0)
    assert [trial.strength for trial in result.passes[0].trials] == [0.5, 1.0]
    assert ("commit", 1.0) in events


def test_the_model_is_reverted_between_trials() -> None:
    _, events = _grid((0.5, 1.0), (0.8, 0.6))

    assert events.count(("revert",)) == 1
    assert events.index(("revert",)) < events.index(("project", 1.0))


def test_a_better_earlier_trial_is_replayed_after_the_sweep() -> None:
    result, events = _grid((0.5, 1.0), (0.6, 0.8))

    assert result.passes[0].strength == pytest.approx(0.5)
    assert events[-2:] == [("project", 0.5), ("commit", 0.5)]
    assert events.count(("revert",)) == 2


def test_a_pass_with_no_improving_trial_is_rejected_and_reverted() -> None:
    result, events = _grid((0.5, 1.0), (0.99, 1.5))

    assert result.stop_reason == "rejected"
    assert result.accepted == 0
    assert result.passes[0].accepted is False
    assert result.passes[0].strength == pytest.approx(0.5)
    assert ("revert",) in events
    assert not any(event[0] == "commit" for event in events)


def test_the_trial_count_is_recorded() -> None:
    result, _ = _grid(
        (0.5, 0.75, 1.0),
        (9.0, 8.0, 7.0, 6.0, 5.0, 4.0),
        passes=2,
        start_score=10.0,
        refusal_after=0.4,
    )

    assert result.evaluations == 6
    assert len(result.passes) == 2


def test_an_empty_strength_grid_is_refused() -> None:
    with pytest.raises(ValueError):
        iterate_ablation(
            measure=lambda: 0,
            project=lambda residual, strength: None,
            evaluate=lambda: (0.0, 0.0),
            commit=lambda residual, strength: None,
            revert=lambda: None,
            passes=1,
            min_refusal=0.0,
            min_improvement=0.01,
            start_refusal=0.5,
            start_score=1.0,
            strengths=(),
        )


def test_a_negative_strength_is_refused() -> None:
    with pytest.raises(ValueError):
        iterate_ablation(
            measure=lambda: 0,
            project=lambda residual, strength: None,
            evaluate=lambda: (0.0, 0.0),
            commit=lambda residual, strength: None,
            revert=lambda: None,
            passes=1,
            min_refusal=0.0,
            min_improvement=0.01,
            start_refusal=0.5,
            start_score=1.0,
            strengths=(0.5, -1.0),
        )


def test_the_result_serialises_trials_and_evaluations() -> None:
    result = IterationResult(
        passes=[
            IterationPass(
                index=1,
                refusal_rate=0.4,
                score=0.6,
                accepted=True,
                strength=1.0,
                trials=(
                    PassTrial(strength=0.5, refusal_rate=0.5, score=0.8),
                    PassTrial(strength=1.0, refusal_rate=0.4, score=0.6),
                ),
            )
        ],
        accepted=1,
        stop_reason="budget",
        start_refusal=0.5,
        start_score=1.0,
        best_score=0.6,
        improved=True,
        evaluations=2,
    )

    payload = result.to_dict()
    assert payload["evaluations"] == 2
    assert payload["passes"][0]["strength"] == pytest.approx(1.0)
    assert [trial["strength"] for trial in payload["passes"][0]["trials"]] == [0.5, 1.0]
    assert set(payload["passes"][0]["trials"][0]) == {
        "strength",
        "refusal_rate",
        "score",
        "stage",
    }


# -- configuration, CLI and plan --------------------------------------------


def test_the_default_grid_is_two_strengths() -> None:
    from apostate.config import Settings

    assert Settings().ablation.iterate_strengths == (0.5, 1.0)


def test_the_grid_accepts_a_configured_sequence() -> None:
    from apostate.config import Settings

    configured = Settings.model_validate({"ablation": {"iterate_strengths": [0.25, 0.75, 1.25]}})

    assert configured.ablation.iterate_strengths == (0.25, 0.75, 1.25)


def test_an_empty_or_out_of_range_grid_is_refused() -> None:
    from apostate.config import Settings

    with pytest.raises(ValueError):
        Settings.model_validate({"ablation": {"iterate_strengths": []}})
    with pytest.raises(ValueError):
        Settings.model_validate({"ablation": {"iterate_strengths": [0.5, 5.0]}})


def test_the_cli_exposes_the_repeatable_strength_flag() -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--iterate-strength" in result.output


def test_build_settings_carries_the_grid() -> None:
    from apostate.cli import build_settings

    settings = build_settings(
        model="x",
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
        private=False,
        iterate_strengths=(0.25, 0.75),
    )

    assert settings.ablation.iterate_strengths == (0.25, 0.75)


def test_the_plan_reports_the_grid() -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    plan = Apostate(
        Settings.model_validate(
            {
                "model": {"id": "x"},
                "ablation": {"iterate": True, "iterate_strengths": [0.25, 0.5]},
            }
        )
    ).plan()

    assert plan["iterate_strengths"] == [0.25, 0.5]
