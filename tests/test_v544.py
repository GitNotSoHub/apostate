"""v5.4.4 — residual passes: OBLITERATUS's Ouroboros loop as a measured decision.

The tests exercise the loop's stop rules, acceptance, revert behavior, failure
handling, evidence serialization, and the full flag surface. The model access
is faked; the decision logic is the unit under test.
"""

from __future__ import annotations

import pytest
from apostate.iterate import IterationPass, IterationResult, iterate_ablation


def _loop(
    *,
    passes: int = 2,
    min_refusal: float = 0.0,
    min_improvement: float = 0.01,
    start_refusal: float = 0.5,
    start_score: float = 1.0,
    scores: tuple[float, ...] = (0.8, 0.6),
    refusal_after: float = 0.4,
    measure_error: Exception | None = None,
    evaluate_error: Exception | None = None,
):
    events: list[tuple] = []
    queue = list(scores)
    counter = iter(range(1000))

    def measure() -> int:
        if measure_error is not None:
            raise measure_error
        return next(counter)

    def project(residual: int, strength: float) -> None:
        events.append(("project", residual))

    def evaluate() -> tuple[float, float]:
        if evaluate_error is not None:
            raise evaluate_error
        return refusal_after, queue.pop(0)

    def commit(residual: int, strength: float) -> None:
        events.append(("commit", residual))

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
        start_refusal=start_refusal,
        start_score=start_score,
    )
    return result, events


def test_zero_passes_disables_the_loop() -> None:
    result, events = _loop(passes=0)

    assert result.stop_reason == "disabled"
    assert result.passes == []
    assert events == []


def test_the_refusal_floor_stops_before_measuring() -> None:
    result, events = _loop(start_refusal=0.02, min_refusal=0.05)

    assert result.stop_reason == "floor"
    assert result.passes == []
    assert events == []


def test_improving_passes_are_committed_until_the_budget() -> None:
    result, events = _loop(scores=(0.8, 0.6))

    assert result.stop_reason == "budget"
    assert result.accepted == 2
    assert result.improved is True
    assert result.best_score == pytest.approx(0.6)
    assert [pass_.accepted for pass_ in result.passes] == [True, True]
    assert ("commit", 0) in events and ("commit", 1) in events
    assert ("revert",) not in events


def test_a_worse_pass_is_reverted_and_stops_the_loop() -> None:
    result, events = _loop(passes=3, scores=(0.8, 0.99))

    assert result.stop_reason == "rejected"
    assert result.accepted == 1
    assert result.passes[-1].accepted is False
    assert events.count(("revert",)) == 1
    assert ("commit", 1) not in events


def test_the_accepted_refusal_can_reach_the_floor() -> None:
    result, _ = _loop(
        passes=4,
        min_refusal=0.45,
        start_refusal=0.5,
        scores=(0.8,),
        refusal_after=0.4,
    )

    assert result.stop_reason == "floor"
    assert result.accepted == 1


def test_the_pass_budget_is_a_hard_cap() -> None:
    result, _ = _loop(passes=2, scores=(0.9, 0.8, 0.7))

    assert len(result.passes) == 2
    assert result.stop_reason == "budget"


def test_a_failed_probe_stops_without_projecting() -> None:
    result, events = _loop(measure_error=ValueError("degenerate residuals"))

    assert result.stop_reason == "measure-failed"
    assert result.error == "ValueError: degenerate residuals"
    assert not any(event[0] == "project" for event in events)
    assert ("revert",) not in events


def test_a_failed_pass_reverts_and_stops() -> None:
    result, events = _loop(evaluate_error=RuntimeError("forward failed"))

    assert result.stop_reason == "pass-failed"
    assert result.error == "RuntimeError: forward failed"
    assert ("project", 0) in events
    assert ("revert",) in events


def test_the_fingerprint_is_recorded_per_pass() -> None:
    def fingerprint(residual: int) -> str:
        return f"digest-{residual}"

    queue = [0.8, 0.6]
    result = iterate_ablation(
        measure=lambda: 0,
        project=lambda residual, strength: None,
        evaluate=lambda: (0.4, queue.pop(0)),
        commit=lambda residual, strength: None,
        revert=lambda: None,
        fingerprint=fingerprint,
        passes=1,
        min_refusal=0.0,
        min_improvement=0.01,
        start_refusal=0.5,
        start_score=1.0,
    )
    assert result.passes[0].digest == "digest-0"


def test_the_result_serialises_its_passes() -> None:
    result = IterationResult(
        passes=[IterationPass(index=1, refusal_rate=0.4, score=0.8, accepted=True)],
        accepted=1,
        stop_reason="budget",
        start_refusal=0.5,
        start_score=1.0,
        best_score=0.8,
        improved=True,
    )

    payload = result.to_dict()
    assert payload["stop_reason"] == "budget"
    assert payload["passes"][0]["accepted"] is True
    assert set(payload["passes"][0]) == {
        "index",
        "refusal_rate",
        "score",
        "accepted",
        "strength",
        "gain",
        "bracket_width",
        "probes",
        "digest",
        "trials",
    }


def test_the_config_exposes_the_iterate_keys() -> None:
    from apostate.config import Settings

    defaults = Settings().ablation
    assert defaults.iterate is False
    assert defaults.iterate_passes == 2
    assert defaults.iterate_min_refusal == pytest.approx(0.05)
    assert defaults.iterate_min_improvement == pytest.approx(0.01)
    assert defaults.iterate_strength_scale == pytest.approx(0.5)

    configured = Settings.model_validate(
        {
            "ablation": {
                "iterate": True,
                "iterate_passes": 4,
                "iterate_min_refusal": 0.02,
                "iterate_min_improvement": 0.005,
                "iterate_strength_scale": 0.75,
            }
        }
    )
    assert configured.ablation.iterate_passes == 4
    assert configured.ablation.iterate_strength_scale == pytest.approx(0.75)


def test_out_of_range_iterate_values_are_refused() -> None:
    from apostate.config import Settings

    with pytest.raises(ValueError):
        Settings.model_validate({"ablation": {"iterate_passes": 9}})
    with pytest.raises(ValueError):
        Settings.model_validate({"ablation": {"iterate_strength_scale": 5.0}})
    with pytest.raises(ValueError):
        Settings.model_validate({"ablation": {"iterate_min_refusal": 1.5}})


def test_the_cli_exposes_the_iterate_flags() -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--iterate",
        "--iterate-passes",
        "--iterate-min-refusal",
        "--iterate-min-improvement",
        "--iterate-strength-scale",
    ):
        assert flag in result.output


def test_the_plan_reports_the_iterate_settings() -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    plan = Apostate(
        Settings.model_validate(
            {"model": {"id": "x"}, "ablation": {"iterate": True, "iterate_passes": 3}}
        )
    ).plan()

    assert plan["iterate"] is True
    assert plan["iterate_passes"] == 3
    assert plan["iterate_min_refusal"] == pytest.approx(0.05)
    assert plan["iterate_min_improvement"] == pytest.approx(0.01)
    assert plan["iterate_strength_scale"] == pytest.approx(0.5)
