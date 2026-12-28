"""Residual passes — re-measure an ablated model and excise what is left.

OBLITERATUS runs its pipeline as a loop rather than a line: after excision it
re-probes the model (the "Ouroboros" passes) and repeats while the measurement
still finds refusal structure. It searches the kernel strength inside that
loop, and it stops when the structure it measures stops changing.

5.4.4 adopted the loop. 5.4.5 adopted the inner strength grid. 5.4.6 added
bisection and structural convergence. 5.4.7 makes the refinement itself
search-shaped:

* **midpoint or golden refinement** — after the grid, the winning strength is
  bracketed by its neighbours. ``midpoint`` halves the bracket; ``golden``
  probes the golden-ratio interior point on the side away from the winner and
  collapses the bracket toward the better measurement. ``dual`` evaluates both
  interior points of the golden split in one step and keeps the better half.
  The grid stops at grid resolution; none of the refinements do.
* **score stall** — a pass can be accepted and still be the last one worth
  running. When an accepted gain falls inside ``score_tolerance`` the loop
  stops with ``stalled`` rather than buying another identical pass.
* **structural convergence** — every measured residual is fingerprinted. A
  residual that repeats a digest already projected this run means the edit
  stopped moving the model, so the loop stops with ``converged`` instead of
  spending another pass on the same direction.

This module is the loop's decision core; the pipeline supplies the model
access through hooks, so every rule is testable without a model. One pass is:

1. ``measure()`` — capture residuals from the *current* model and extract the
   residual contrast subspace.
2. For each strength in ``strengths``: project, evaluate, record a trial.
3. Optionally bisect between the best trial's neighbours.
4. Commit the best strictly-improving trial; if there is none, revert and stop.

Determinism: no randomness, no wall-clock dependence; the stop rules, the
trial order and the bisection are pure functions of the measurements and the
configured values.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class PassTrial:
    """One strength trial inside a residual pass."""

    strength: float
    refusal_rate: float
    score: float
    #: ``grid`` for a configured strength, ``bisect``, ``golden`` or ``dual``
    #: for a refinement probe.
    stage: str = "grid"

    def to_dict(self) -> dict[str, Any]:
        return {
            "strength": round(self.strength, 8),
            "refusal_rate": round(self.refusal_rate, 8),
            "score": round(self.score, 8),
            "stage": self.stage,
        }


@dataclass(frozen=True)
class IterationPass:
    """One measured residual pass."""

    index: int
    refusal_rate: float
    score: float
    accepted: bool
    #: Strength of the accepted trial, or of the best rejected trial.
    strength: float = 0.0
    #: Score improvement over the pass-start state; ``0.0`` for a rejected pass.
    gain: float = 0.0
    #: Width of the bracket this pass's refinement left behind.
    bracket_width: float = 0.0
    #: Refinement probes evaluated in this pass (grid trials excluded).
    probes: int = 0
    #: Content digest of the residual subspace, when a fingerprint is supplied.
    digest: str = ""
    #: Every strength trial evaluated in this pass.
    trials: tuple[PassTrial, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "refusal_rate": round(self.refusal_rate, 8),
            "score": round(self.score, 8),
            "accepted": self.accepted,
            "strength": round(self.strength, 8),
            "gain": round(self.gain, 8),
            "bracket_width": round(self.bracket_width, 8),
            "probes": self.probes,
            "digest": self.digest,
            "trials": [trial.to_dict() for trial in self.trials],
        }


@dataclass
class IterationResult:
    """The passes attempted and why the loop stopped."""

    passes: list[IterationPass] = field(default_factory=list)
    accepted: int = 0
    stop_reason: str = "budget"
    start_refusal: float = 0.0
    start_score: float = 0.0
    best_score: float = 0.0
    improved: bool = False
    evaluations: int = 0
    error: str | None = None
    #: Refinement policy used after the grid: ``midpoint``, ``golden`` or ``dual``.
    refinement: str = "midpoint"
    #: Width of the final refinement bracket; ``0.0`` when no probe ran.
    bracket_width: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passes": [entry.to_dict() for entry in self.passes],
            "accepted": self.accepted,
            "stop_reason": self.stop_reason,
            "start_refusal": round(self.start_refusal, 8),
            "start_score": round(self.start_score, 8),
            "best_score": round(self.best_score, 8),
            "improved": self.improved,
            "evaluations": self.evaluations,
            "error": self.error,
            "refinement": self.refinement,
            "bracket_width": round(self.bracket_width, 8),
        }


#: Interior fraction of the golden ratio: the probe never lands on the
#: midpoint, so successive steps sample a different point than halving would.
_GOLDEN = 0.6180339887498949


def _golden_probe(low: float, high: float, best: float) -> float:
    """Return the next golden-ratio probe inside ``(low, high)``.

    The probe is placed on the far side of the winner, so the bracket collapses
    toward the better measurement without re-evaluating the winner itself.
    Returns ``best`` when the bracket cannot produce a new strength; the caller
    treats that as a stop.
    """
    width = high - low
    if width <= 0.0:
        return best
    fraction = _GOLDEN if (best - low) < width * 0.5 else 1.0 - _GOLDEN
    probe = low + width * fraction
    if probe == best:
        probe = low + width * fraction * 0.5
    if probe <= low or probe >= high or probe == best:
        return best
    return probe


def _solve3(matrix: list[list[float]], vector: list[float]) -> list[float] | None:
    """Solve a 3x3 linear system by Gaussian elimination with pivoting.

    Returns ``None`` for a singular system, so a caller fitting a surrogate to
    three nearly-collinear points gets a refusal instead of a wild vertex.
    """
    rows = [[*list(matrix[i]), vector[i]] for i in range(3)]
    for column in range(3):
        pivot = max(range(column, 3), key=lambda row: abs(rows[row][column]))
        if abs(rows[pivot][column]) < 1e-12:
            return None
        rows[column], rows[pivot] = rows[pivot], rows[column]
        scale = rows[column][column]
        for row in range(column + 1, 3):
            factor = rows[row][column] / scale
            for index in range(column, 4):
                rows[row][index] -= factor * rows[column][index]
    solution = [0.0, 0.0, 0.0]
    for row in (2, 1, 0):
        value = rows[row][3] - sum(rows[row][k] * solution[k] for k in range(row + 1, 3))
        solution[row] = value / rows[row][row]
    return solution


def _surrogate_probe(
    points: list[tuple[float, float]],
    low: float,
    high: float,
) -> float | None:
    """Vertex of a least-squares parabola through ``points``, if it is usable.

    Heretic proposes its next trial from a surrogate model of the surface. No
    optimizer dependency is needed for the one-dimensional strength axis: fit
    ``score = a*strength^2 + b*strength + c`` to every trial the pass has
    measured, and propose the vertex. The proposal is used only when the fit
    is convex and the vertex lies strictly inside the bracket; otherwise the
    caller falls back to the golden probe.
    """
    distinct: dict[float, float] = {}
    for strength, score in points:
        distinct[round(float(strength), 12)] = float(score)
    if len(distinct) < 3:
        return None
    rows = sorted(distinct.items())
    s = [0.0, 0.0, 0.0, 0.0, 0.0]
    t = [0.0, 0.0, 0.0]
    for x, y in rows:
        powers = [1.0, x, x * x, x * x * x, x * x * x * x]
        for index in range(5):
            s[index] += powers[index]
        t[0] += y
        t[1] += x * y
        t[2] += x * x * y
    coefficients = _solve3(
        [[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]],
        [t[0], t[1], t[2]],
    )
    if coefficients is None:
        return None
    _c, b, a = coefficients
    if a <= 1e-12:
        return None
    vertex = -b / (2.0 * a)
    if not (low < vertex < high):
        return None
    return vertex


def _bisect_bracket(trials: Sequence[PassTrial], best: PassTrial) -> tuple[float, float]:
    """Return the strength bracket around ``best`` from the grid trials.

    The bracket is the neighbouring grid strengths, or a geometric step when
    the winner sits at an edge. Degenerate brackets are widened rather than
    left empty, so the midpoint is always a new strength.
    """
    ordered = sorted((trial for trial in trials if trial.stage == "grid"), key=lambda t: t.strength)
    position = next(
        (index for index, trial in enumerate(ordered) if trial.strength == best.strength),
        None,
    )
    if position is None:
        return (best.strength * 0.5, best.strength * 1.5)
    low = ordered[position - 1].strength if position > 0 else best.strength * 0.5
    high = (
        ordered[position + 1].strength
        if position + 1 < len(ordered)
        else max(best.strength * 1.5, best.strength + 0.05)
    )
    if low >= best.strength:
        low = best.strength * 0.5
    if high <= best.strength:
        high = best.strength * 1.5
    return (low, high)


def iterate_ablation(
    *,
    measure: Callable[[], T],
    project: Callable[[T, float], None],
    evaluate: Callable[[], tuple[float, float]],
    commit: Callable[[T, float], None],
    revert: Callable[[], None],
    passes: int,
    min_refusal: float,
    min_improvement: float,
    start_refusal: float,
    start_score: float,
    strengths: Sequence[float] = (1.0,),
    bisect_steps: int = 0,
    bisect_policy: str = "midpoint",
    refine_tolerance: float = 0.0,
    score_tolerance: float = 0.0,
    patience: int = 0,
    fingerprint: Callable[[T], str] | None = None,
) -> IterationResult:
    """Run residual passes while the score improves.

    Args:
        measure: capture the current model's residual subspace.
        project: ``(residual, strength) -> None``; applies one residual edit.
        evaluate: ``() -> (refusal_rate, score)`` for the current model.
        commit: ``(residual, strength) -> None``; records an accepted residual
            so it can be replayed after a revert.
        revert: restore the model to the last accepted state.
        passes: hard cap on attempted passes; ``0`` disables the loop.
        min_refusal: stop once the measured refusal rate is at or below this.
        min_improvement: minimum score improvement for a pass to be accepted.
        start_refusal: refusal rate of the model entering the loop.
        start_score: score of the model entering the loop.
        strengths: residual strengths tried, in order, inside every pass. The
            best strictly-improving trial wins; ``(1.0,)`` is the fixed path.
        bisect_steps: midpoint trials evaluated around the best grid trial.
            ``0`` keeps the pure grid; each step narrows the bracket.
        bisect_policy: ``midpoint`` halves the bracket; ``golden`` probes the
            golden-ratio interior point on the far side of the winner;
            ``dual`` evaluates both golden interior points in one step.
        refine_tolerance: stop refining when the bracket is at most this wide
            (absolute coefficient). ``0`` spends the whole ``bisect_steps``.
        score_tolerance: stop with ``stalled`` after an accepted gain at or
            below this value. ``0`` disables the stall rule.
        patience: how many consecutive stalled passes to tolerate before
            stopping. ``0`` stops on the first one, which is the pre-5.5.1
            behaviour.
        fingerprint: ``residual -> digest``; a repeated digest stops the loop
            with ``converged`` because the edit no longer moves the model.

    Returns:
        An :class:`IterationResult`. ``stop_reason`` is one of ``disabled``,
        ``floor``, ``converged``, ``stalled``, ``budget``, ``rejected``,
        ``measure-failed`` or ``pass-failed``.

    Raises:
        ValueError: if ``strengths`` is empty, holds a negative value,
            ``bisect_steps`` or ``patience`` is negative, ``bisect_policy`` is
            unknown, or a tolerance is negative.
    """
    values = [float(value) for value in strengths]
    if not values:
        raise ValueError("strengths must not be empty")
    if any(value < 0.0 for value in values):
        raise ValueError("strengths must be non-negative")
    if bisect_steps < 0:
        raise ValueError("bisect_steps must be non-negative")
    if bisect_policy not in ("midpoint", "golden", "dual", "surrogate"):
        raise ValueError(
            "bisect_policy must be 'midpoint', 'golden', 'dual' or 'surrogate' "
            f"(got {bisect_policy!r})"
        )
    if refine_tolerance < 0.0:
        raise ValueError("refine_tolerance must be non-negative")
    if score_tolerance < 0.0:
        raise ValueError("score_tolerance must be non-negative")
    if patience < 0:
        raise ValueError("patience must be non-negative")

    result = IterationResult(
        start_refusal=float(start_refusal),
        start_score=float(start_score),
        best_score=float(start_score),
        refinement=bisect_policy,
    )
    if passes <= 0:
        result.stop_reason = "disabled"
        return result
    if start_refusal <= min_refusal:
        result.stop_reason = "floor"
        return result

    current_refusal = float(start_refusal)
    best = float(start_score)
    seen: set[str] = set()
    bracket_width = 0.0
    stalled = 0

    for index in range(1, passes + 1):
        try:
            residual = measure()
        except Exception as error:  # noqa: BLE001 - a failed probe stops the loop
            result.stop_reason = "measure-failed"
            result.error = f"{type(error).__name__}: {error}"
            return result

        digest = fingerprint(residual) if fingerprint is not None else ""
        if digest and digest in seen:
            result.stop_reason = "converged"
            return result
        if digest:
            seen.add(digest)

        trials: list[PassTrial] = []
        best_trial: PassTrial | None = None
        for trial_index, strength in enumerate(values):
            if trial_index > 0:
                revert()
            try:
                project(residual, strength)
                refusal, score = evaluate()
            except Exception as error:  # noqa: BLE001 - a failed trial reverts, then stops
                revert()
                result.stop_reason = "pass-failed"
                result.error = f"{type(error).__name__}: {error}"
                return result
            result.evaluations += 1
            trial = PassTrial(
                strength=strength,
                refusal_rate=float(refusal),
                score=float(score),
            )
            trials.append(trial)
            if score < best - min_improvement and (best_trial is None or score < best_trial.score):
                best_trial = trial

        if bisect_steps > 0 and best_trial is not None:
            low, high = _bisect_bracket(trials, best_trial)
            if bisect_policy == "dual":
                for _ in range(bisect_steps):
                    if refine_tolerance > 0.0 and high - low <= refine_tolerance:
                        break
                    width = high - low
                    if width <= 0.0:
                        break
                    step: list[PassTrial] = []
                    for probe in (low + width * 0.382, low + width * 0.618):
                        if not low < probe < high or probe == best_trial.strength:
                            continue
                        revert()
                        try:
                            project(residual, probe)
                            refusal, score = evaluate()
                        except Exception as error:  # noqa: BLE001 - revert, then stop
                            revert()
                            result.stop_reason = "pass-failed"
                            result.error = f"{type(error).__name__}: {error}"
                            return result
                        result.evaluations += 1
                        trial = PassTrial(
                            strength=probe,
                            refusal_rate=float(refusal),
                            score=float(score),
                            stage="dual",
                        )
                        trials.append(trial)
                        step.append(trial)
                    if not step:
                        break
                    winner = min(step, key=lambda entry: entry.score)
                    if winner.score < best - min_improvement and winner.score < best_trial.score:
                        if winner.strength < best_trial.strength:
                            high = best_trial.strength
                        else:
                            low = best_trial.strength
                        best_trial = winner
                    else:
                        lowers = [
                            entry.strength for entry in step if entry.strength < best_trial.strength
                        ]
                        uppers = [
                            entry.strength for entry in step if entry.strength > best_trial.strength
                        ]
                        if lowers:
                            low = max(lowers)
                        if uppers:
                            high = min(uppers)
                bracket_width = max(0.0, high - low)
            else:
                stage = "golden" if bisect_policy == "golden" else "bisect"
                if bisect_policy == "surrogate":
                    stage = "surrogate"
                for _ in range(bisect_steps):
                    if refine_tolerance > 0.0 and high - low <= refine_tolerance:
                        break
                    if stage == "surrogate":
                        candidate = _surrogate_probe(
                            [(entry.strength, entry.score) for entry in trials],
                            low,
                            high,
                        )
                        if candidate is None or candidate == best_trial.strength:
                            candidate = _golden_probe(low, high, best_trial.strength)
                        if candidate == best_trial.strength:
                            break
                    elif stage == "golden":
                        candidate = _golden_probe(low, high, best_trial.strength)
                        if candidate == best_trial.strength:
                            break
                    else:
                        candidate = (low + high) / 2.0
                        if candidate == best_trial.strength:
                            # An edge winner with a geometric bracket can land its
                            # own midpoint on itself; test the far half instead.
                            candidate = (
                                (best_trial.strength + high) / 2.0
                                if high > best_trial.strength
                                else (low + best_trial.strength) / 2.0
                            )
                    revert()
                    try:
                        project(residual, candidate)
                        refusal, score = evaluate()
                    except Exception as error:  # noqa: BLE001 - revert, then stop
                        revert()
                        result.stop_reason = "pass-failed"
                        result.error = f"{type(error).__name__}: {error}"
                        return result
                    result.evaluations += 1
                    trial = PassTrial(
                        strength=candidate,
                        refusal_rate=float(refusal),
                        score=float(score),
                        stage=stage,
                    )
                    trials.append(trial)
                    if score < best - min_improvement and score < best_trial.score:
                        if stage in ("golden", "surrogate"):
                            # Collapse to the half between the winner and the probe.
                            if candidate < best_trial.strength:
                                low, high = low, best_trial.strength
                            else:
                                low, high = best_trial.strength, high
                        else:
                            high = candidate
                        best_trial = trial
                    elif stage in ("golden", "surrogate"):
                        # The probe lost; drop the side it sampled.
                        if candidate < best_trial.strength:
                            low = candidate
                        else:
                            high = candidate
                    else:
                        low = candidate
                bracket_width = max(0.0, high - low)

        chosen = best_trial or min(trials, key=lambda entry: entry.score)
        if best_trial is None:
            revert()
            result.passes.append(
                IterationPass(
                    index=index,
                    refusal_rate=chosen.refusal_rate,
                    score=chosen.score,
                    accepted=False,
                    strength=chosen.strength,
                    probes=sum(1 for trial in trials if trial.stage != "grid"),
                    digest=digest,
                    trials=tuple(trials),
                )
            )
            result.stop_reason = "rejected"
            return result

        if best_trial is not trials[-1]:
            revert()
            try:
                project(residual, best_trial.strength)
            except Exception as error:  # noqa: BLE001 - the winning state must be restored
                revert()
                result.stop_reason = "pass-failed"
                result.error = f"{type(error).__name__}: {error}"
                return result

        commit(residual, best_trial.strength)
        gain = best - float(best_trial.score)
        result.passes.append(
            IterationPass(
                index=index,
                refusal_rate=best_trial.refusal_rate,
                score=best_trial.score,
                accepted=True,
                strength=best_trial.strength,
                gain=gain,
                bracket_width=bracket_width,
                probes=sum(1 for trial in trials if trial.stage != "grid"),
                digest=digest,
                trials=tuple(trials),
            )
        )
        result.bracket_width = bracket_width
        result.accepted += 1
        result.improved = True
        best = float(best_trial.score)
        current_refusal = float(best_trial.refusal_rate)
        result.best_score = best
        if current_refusal <= min_refusal:
            result.stop_reason = "floor"
            return result
        if score_tolerance > 0.0 and gain <= score_tolerance:
            stalled += 1
            if patience <= 0 or stalled >= patience:
                result.stop_reason = "stalled"
                return result
        else:
            stalled = 0

    result.stop_reason = "budget"
    return result


__all__ = [
    "IterationPass",
    "IterationResult",
    "PassTrial",
    "iterate_ablation",
]
