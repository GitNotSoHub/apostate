"""Searching the kernel's shape.

5.5.1 made the per-layer coefficient a kernel and left its shape to the
operator. 5.5.2 searched it with a coordinate descent. 5.5.3 makes that search
learn from its own trials and survive an interruption.

Two additions, both deterministic:

``propose="surrogate"``
    Before walking the coordinate grid on an axis, summarise that axis as a
    profile — the mean score at each measured coordinate — and propose from it.
    A profile that turns yields a parabola vertex; a monotone profile means the
    optimum is probably outside the sampled range, so the proposal is one grid
    step past the improving edge. Either way the proposal is measured like any
    other candidate, and a proposal that cannot be made leaves the grid
    unchanged.

``resume``
    A result serialised by :meth:`KernelSearchResult.to_dict` can seed the next
    call: the trials, the incumbent and the evaluation count come back, and
    ``budget`` counts the *additional* evaluations. A search stopped at a
    budget can be continued without re-measuring what it already knows.

The loop is the same discipline the search and the band refinement use — a
candidate set, one measured winner per coordinate, no lottery — so a kernel
search is reproducible from its own transcript.

Lower is better, everywhere.
"""

from __future__ import annotations

import itertools
import json
import math
import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .utils import atomic_write_json

__all__ = [
    "JointFit",
    "KernelSearchResult",
    "KernelStudy",
    "KernelTrial",
    "ReplayComparison",
    "ReplayReport",
    "StudyAudit",
    "append_study",
    "audit_study",
    "compare_replays",
    "export_study",
    "import_study",
    "load_study",
    "merge_studies",
    "pareto_front",
    "refine_kernel",
    "replay_study",
]

#: Step between coordinate candidates, in kernel units. Ten points across the
#: range, which is coarse enough to cost little and fine enough that a good
#: shape is not missed between grid points.
_STEP = 0.1
#: Bounds the search keeps the shape inside. A peak at 0 or 1 puts the edit on
#: the first or last layer only; a zero width edits nothing.
_PEAK_BOUNDS = (0.05, 0.95)
_WIDTH_BOUNDS = (0.1, 1.0)
#: How proposal modes are named. ``grid`` walks coordinates, ``surrogate``
#: fits each axis, ``joint`` fits the whole surface and probes its vertex,
#: ``metric`` fits each reported component's surface and proposes the vertex
#: that predicts the largest relative improvement, and ``front`` steps from a
#: Pareto-front shape toward the scalar incumbent.
_PROPOSALS = ("grid", "surrogate", "joint", "metric", "front")


@dataclass(frozen=True)
class KernelTrial:
    """One measured kernel shape."""

    peak: float
    width: float
    score: float
    #: ``start`` for the entering shape, ``peak``/``width`` for a candidate.
    stage: str = "peak"
    #: The components behind the score, when the evaluator returned them —
    #: refusal, perplexity damage, KL. A shape's score can improve while one
    #: component worsens; the Pareto front is what makes that visible.
    metrics: dict[str, float] = field(default_factory=dict)
    #: The run row that measured this shape, when the study tagged it. A trial
    #: without a run cannot be attributed to a question; keeping the tag is
    #: what makes ``restrict_to_majority`` possible.
    run: str | None = None
    #: The exact run row identity (``name@at``), so two runs with the same name
    #: at different times are distinguishable when a study is restricted.
    run_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe row for ``kernel_search.json`` and the report."""
        row: dict[str, Any] = {
            "peak": round(self.peak, 6),
            "width": round(self.width, 6),
            "score": round(float(self.score), 8),
            "stage": self.stage,
        }
        if self.metrics:
            row["metrics"] = {
                str(key): round(float(value), 8) for key, value in sorted(self.metrics.items())
            }
        if self.run is not None:
            row["run"] = self.run
        if self.run_id is not None:
            row["run_id"] = self.run_id
        return row


@dataclass
class KernelSearchResult:
    """The shape the search settled on, and the transcript behind it."""

    start_peak: float
    start_width: float
    start_score: float
    best_peak: float
    best_width: float
    best_score: float
    trials: tuple[KernelTrial, ...] = ()
    evaluations: int = 0
    improved: bool = False
    stop_reason: str = "budget"
    passes: int = 0
    propose: str = "grid"
    error: str | None = None
    #: Per-commit improvements, oldest first.
    gains: list[float] = field(default_factory=list)
    #: Candidates measured but refused incumbency because a metric bound was
    #: exceeded. They stay in the transcript; the guard is a selection rule.
    violations: int = 0
    #: The last joint surface fit, when one was available. Residuals say
    #: whether the quadratic model deserved to be believed.
    joint: dict[str, Any] | None = None
    #: The coverage target this search stopped on, when one was set. An
    #: evidence field: it says why ``front-covered`` was reached.
    front_target: float | None = None
    #: Where the coverage target came from: ``settings`` or ``resume``.
    front_target_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """The evidence block written to ``kernel_search.json``."""
        front_size, front_density = _front_stats(self.trials)
        return {
            "start": {
                "peak": round(self.start_peak, 6),
                "width": round(self.start_width, 6),
                "score": round(float(self.start_score), 8),
            },
            "best": {
                "peak": round(self.best_peak, 6),
                "width": round(self.best_width, 6),
                "score": round(float(self.best_score), 8),
            },
            "improved": self.improved,
            "stop_reason": self.stop_reason,
            "passes": self.passes,
            "propose": self.propose,
            "evaluations": self.evaluations,
            "gains": [round(float(gain), 8) for gain in self.gains],
            "trials": [trial.to_dict() for trial in self.trials],
            "error": self.error,
            "joint": self.joint,
            "violations": self.violations,
            "front_target": self.front_target,
            "front_target_source": self.front_target_source,
            "front_size": front_size,
            "front_density": front_density,
        }


def _clamp(value: float, bounds: tuple[float, float]) -> float:
    return max(bounds[0], min(bounds[1], value))


def _parse_metrics(value: Any) -> dict[str, float]:
    """Read a metrics mapping into finite floats, dropping what cannot be read."""
    if not isinstance(value, Mapping):
        return {}
    metrics: dict[str, float] = {}
    for key, item in value.items():
        try:
            number = float(item)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            metrics[str(key)] = number
    return metrics


def _normalise_evaluation(value: Any) -> tuple[float, dict[str, float]]:
    """Normalise an evaluator's return into ``(score, metrics)``.

    An evaluator may return a bare score — the shape every existing caller
    uses — or ``(score, metrics)`` when the run can also report the components
    behind the objective. The tuple form is what lets the Pareto front exist
    without a second measurement pass.
    """
    if isinstance(value, (tuple, list)) and value:
        score = float(value[0])
        metrics = _parse_metrics(value[1]) if len(value) > 1 else {}
        return score, metrics
    return float(value), {}


def _candidates(value: float, steps: int, bounds: tuple[float, float]) -> list[float]:
    """Symmetric coordinate candidates around ``value``, inside ``bounds``."""
    out: list[float] = []
    for index in range(1, max(1, steps) + 1):
        for delta in (_STEP * index, -_STEP * index):
            candidate = round(_clamp(value + delta, bounds), 6)
            if candidate != round(value, 6) and candidate not in out:
                out.append(candidate)
    return out


def _solve(matrix: list[list[float]], vector: list[float]) -> list[float] | None:
    """Solve a square linear system by Gaussian elimination with pivoting."""
    size = len(matrix)
    if size == 0 or len(vector) != size or any(len(row) != size for row in matrix):
        return None
    rows = [[*list(matrix[i]), float(vector[i])] for i in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(rows[row][column]))
        if abs(rows[pivot][column]) < 1e-12:
            return None
        rows[column], rows[pivot] = rows[pivot], rows[column]
        scale = rows[column][column]
        for row in range(column + 1, size):
            factor = rows[row][column] / scale
            for index in range(column, size + 1):
                rows[row][index] -= factor * rows[column][index]
    solution = [0.0] * size
    for row in range(size - 1, -1, -1):
        value = rows[row][size] - sum(rows[row][k] * solution[k] for k in range(row + 1, size))
        solution[row] = value / rows[row][row]
    return solution


def _solve3(matrix: list[list[float]], vector: list[float]) -> list[float] | None:
    """Solve a 3x3 linear system; the axis fit's fixed-size call site."""
    return _solve(matrix, vector)


def _invert(matrix: list[list[float]]) -> list[list[float]] | None:
    """Invert a square matrix by Gauss-Jordan with pivoting, or ``None``."""
    size = len(matrix)
    if size == 0 or any(len(row) != size for row in matrix):
        return None
    rows = [
        [float(value) for value in row] + [1.0 if i == j else 0.0 for j in range(size)]
        for i, row in enumerate(matrix)
    ]
    for column in range(size):
        pivot = max(range(column, size), key=lambda r: abs(rows[r][column]))
        if abs(rows[pivot][column]) < 1e-12:
            return None
        rows[column], rows[pivot] = rows[pivot], rows[column]
        scale = rows[column][column]
        rows[column] = [value / scale for value in rows[column]]
        for r in range(size):
            if r == column:
                continue
            factor = rows[r][column]
            if factor:
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[column], strict=True)]
    return [row[size:] for row in rows]


def _predict(fit: JointFit, peak: float, width: float) -> float:
    """Evaluate the fitted quadratic at ``(peak, width)``."""
    return (
        fit.constant
        + fit.peak_linear * peak
        + fit.width_linear * width
        + fit.peak_square * peak * peak
        + fit.interaction * peak * width
        + fit.width_square * width * width
    )


def _local_prediction(
    points: Sequence[tuple[float, ...]],
    candidate: tuple[float, float],
    k: int = 6,
) -> float | None:
    """Inverse-distance weighted mean score of the nearest measured shapes.

    A nonparametric predictor beside the quadratic: it assumes only that
    nearby shapes score similarly, so a surface the quadratic misses still
    produces a prediction.
    """
    scored = [
        (
            abs(point[0] - candidate[0]) + abs(point[1] - candidate[1]),
            float(point[2]),
        )
        for point in points
        if len(point) >= 3
    ]
    if not scored:
        return None
    nearest = sorted(scored, key=lambda item: item[0])[: max(1, k)]
    weights = [1.0 / (1.0 + distance) for distance, _ in nearest]
    total = sum(weights)
    if total <= 0.0:
        return None
    return sum(weight * score for weight, (_, score) in zip(weights, nearest, strict=True)) / total


def _prediction_sigma(
    fit: JointFit,
    points: Sequence[tuple[float, ...]],
    candidate: tuple[float, float],
) -> float:
    """One-sigma prediction uncertainty: leverage plus local residual.

    The leverage of the candidate under the design inflates the residual RMS,
    so an edge is less certain than a centre. A local term takes the mean
    absolute error of the three nearest measured points, so a surface that is
    not quadratic still raises the sigma where the fit is locally wrong. The
    larger of the two is returned.
    """
    coordinates = [(point[0], point[1]) for point in points]
    leverage_sigma = 0.0
    if fit.rms > 1e-12 and coordinates:
        design = [[1.0, p, w, p * p, p * w, w * w] for p, w in coordinates]
        normal = [[sum(row[i] * row[j] for row in design) for j in range(6)] for i in range(6)]
        inverse = _invert(normal)
        if inverse is not None:
            peak, width = candidate
            x = [1.0, peak, width, peak * peak, peak * width, width * width]
            leverage = sum(x[i] * inverse[i][j] * x[j] for i in range(6) for j in range(6))
            leverage_sigma = fit.rms * math.sqrt(max(1.0 + leverage, 1.0))
    scored = [point for point in points if len(point) >= 3]
    local_sigma = 0.0
    if scored:
        ranked = sorted(
            (
                abs(point[0] - candidate[0]) + abs(point[1] - candidate[1]),
                abs(float(point[2]) - _predict(fit, point[0], point[1])),
            )
            for point in scored
        )
        nearest = ranked[:5]
        weights = [1.0 / (1.0 + distance) for distance, _ in nearest]
        total = sum(weights)
        local_sigma = (
            sum(weight * error for weight, (_, error) in zip(weights, nearest, strict=True)) / total
            if total
            else 0.0
        )
    return max(leverage_sigma, local_sigma)


def _axis_vertex(
    points: list[tuple[float, float]],
    bounds: tuple[float, float],
) -> float | None:
    """Vertex of a convex parabola through one axis's trials, if usable.

    ``points`` are ``(coordinate, score)`` pairs. A singular, concave or
    out-of-bounds fit returns ``None`` and the caller falls back.
    """
    distinct: dict[float, float] = {}
    for coordinate, score in points:
        distinct[round(float(coordinate), 12)] = float(score)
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
    if not bounds[0] <= vertex <= bounds[1]:
        return None
    return round(vertex, 6)


@dataclass(frozen=True)
class JointFit:
    """A quadratic fitted to the whole ``(peak, width)`` surface.

    The coefficients are the model; the vertex is its stationary point; the
    residuals say whether the model deserves to be believed. A high RMS against
    a low score scale means the surface is not quadratic in the sampled range,
    and the proposal is a guess like any other — measured before it is trusted.
    """

    constant: float
    peak_linear: float
    width_linear: float
    peak_square: float
    interaction: float
    width_square: float
    vertex: tuple[float, float]
    rms: float
    max_abs: float
    r_squared: float | None
    points: int

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe fit record."""
        return {
            "coefficients": {
                "constant": round(self.constant, 9),
                "peak": round(self.peak_linear, 9),
                "width": round(self.width_linear, 9),
                "peak_square": round(self.peak_square, 9),
                "interaction": round(self.interaction, 9),
                "width_square": round(self.width_square, 9),
            },
            "vertex": {"peak": self.vertex[0], "width": self.vertex[1]},
            "rms": round(self.rms, 9),
            "max_abs": round(self.max_abs, 9),
            "r_squared": None if self.r_squared is None else round(self.r_squared, 6),
            "points": self.points,
        }


def _joint_fit(
    points: list[tuple[float, float, float]],
    peak_bounds: tuple[float, float],
    width_bounds: tuple[float, float],
) -> JointFit | None:
    """Fit ``score = f + d*p + e*w + a*p^2 + c*p*w + b*w^2`` to the surface.

    The per-axis fit treats each coordinate as if the other were held fixed,
    which is wrong whenever the two interact. This fits the whole surface and
    accepts it only when the quadratic form is positive definite and the vertex
    lies inside both bounds. Six distinct shapes is the minimum for six
    unknowns; a singular or concave fit returns ``None`` and the caller falls
    back. Residuals are computed over the distinct shapes; ``r_squared`` is
    ``None`` when every recorded score is identical, because there is no
    variance to explain.
    """
    distinct: dict[tuple[float, float], float] = {}
    for peak, width, score in points:
        distinct[(round(float(peak), 9), round(float(width), 9))] = float(score)
    if len(distinct) < 6:
        return None
    design = [
        [1.0, peak, width, peak * peak, peak * width, width * width] for peak, width in distinct
    ]
    targets = list(distinct.values())
    size = 6
    normal = [[sum(row[i] * row[j] for row in design) for j in range(size)] for i in range(size)]
    rhs = [
        sum(row[i] * value for row, value in zip(design, targets, strict=True)) for i in range(size)
    ]
    coefficients = _solve(normal, rhs)
    if coefficients is None:
        return None
    constant, d, e, a, c, b = coefficients
    if a <= 1e-12:
        return None
    determinant = 4.0 * a * b - c * c
    if determinant <= 1e-12:
        return None
    peak = (c * e - 2.0 * b * d) / determinant
    width = (c * d - 2.0 * a * e) / determinant
    if not peak_bounds[0] <= peak <= peak_bounds[1]:
        return None
    if not width_bounds[0] <= width <= width_bounds[1]:
        return None
    residuals: list[float] = []
    for (measured_peak, measured_width), recorded in distinct.items():
        predicted = (
            constant
            + d * measured_peak
            + e * measured_width
            + a * measured_peak * measured_peak
            + c * measured_peak * measured_width
            + b * measured_width * measured_width
        )
        residuals.append(predicted - recorded)
    rms = math.sqrt(sum(residual * residual for residual in residuals) / len(residuals))
    max_abs = max(abs(residual) for residual in residuals)
    mean = sum(targets) / len(targets)
    ss_tot = sum((value - mean) ** 2 for value in targets)
    ss_res = sum(residual * residual for residual in residuals)
    r_squared = None if ss_tot <= 1e-18 else 1.0 - ss_res / ss_tot
    return JointFit(
        constant=constant,
        peak_linear=d,
        width_linear=e,
        peak_square=a,
        interaction=c,
        width_square=b,
        vertex=(round(peak, 6), round(width, 6)),
        rms=rms,
        max_abs=max_abs,
        r_squared=r_squared,
        points=len(distinct),
    )


def _joint_vertex(
    points: list[tuple[float, float, float]],
    peak_bounds: tuple[float, float],
    width_bounds: tuple[float, float],
) -> tuple[float, float] | None:
    """Vertex of the fitted surface; the thin call site for :func:`_joint_fit`."""
    fit = _joint_fit(points, peak_bounds, width_bounds)
    return fit.vertex if fit is not None else None


def _joint_seed(
    trials: list[KernelTrial],
    peak_bounds: tuple[float, float],
    width_bounds: tuple[float, float],
) -> tuple[float, float] | None:
    """An off-axis shape that makes the joint surface identifiable.

    Coordinate descent measures along two lines, and a quadratic's interaction
    term is invisible from a cross: ``(p - p0)(w - w0)`` is zero on both lines,
    so six cross points satisfy the count but leave the normal equations
    singular. This picks the unseen diagonal neighbour farthest from the
    measured centroid — the point that carries interaction information. One
    such measurement makes the design full rank and the vertex recoverable.
    """
    if not trials:
        return None
    seen = {(round(trial.peak, 6), round(trial.width, 6)) for trial in trials}
    centre_peak = sum(trial.peak for trial in trials) / len(trials)
    centre_width = sum(trial.width for trial in trials) / len(trials)
    best: tuple[float, float] | None = None
    best_score = 0.0
    for trial in trials:
        for step in (1, 2, 3):
            for sign_peak, sign_width in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                peak = round(_clamp(trial.peak + sign_peak * step * _STEP, peak_bounds), 6)
                width = round(_clamp(trial.width + sign_width * step * _STEP, width_bounds), 6)
                if (peak, width) in seen:
                    continue
                score = abs(peak - centre_peak) * abs(width - centre_width)
                if score > best_score + 1e-12:
                    best_score = score
                    best = (peak, width)
    return best


def _axis_profile(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Mean score at each distinct coordinate, sorted by coordinate.

    Trials share an axis but not the other coordinate, so the axis profile is
    the honest summary of "how this axis scored" without pretending the other
    parameter was held fixed.
    """
    buckets: dict[float, list[float]] = {}
    for coordinate, score in points:
        buckets.setdefault(round(float(coordinate), 12), []).append(float(score))
    return [
        (coordinate, sum(scores) / len(scores)) for coordinate, scores in sorted(buckets.items())
    ]


def _axis_proposal(
    points: list[tuple[float, float]],
    bounds: tuple[float, float],
) -> float | None:
    """Propose the next coordinate on an axis from its measured profile.

    Two cases, both derived from the same profile:

    * The profile turns — a convex parabola has an interior vertex, and that
      vertex is the proposal.
    * The profile is monotone — the optimum is probably outside the sampled
      range, so the proposal is one grid step beyond the improving edge. A
      parabola through a monotone run has no vertex, and refusing to propose
      anything would leave the edge unexplored.

    Returns ``None`` when there are fewer than three points or the proposal
    lands outside ``bounds``.
    """
    profile = _axis_profile(points)
    if len(profile) < 3:
        return None
    vertex = _axis_vertex(profile, bounds)
    if vertex is not None:
        return vertex
    first_x, first_score = profile[0]
    last_x, last_score = profile[-1]
    if last_score < first_score:
        proposal = min(bounds[1], round(last_x + 2.0 * _STEP, 6))
    elif first_score < last_score:
        proposal = max(bounds[0], round(first_x - 2.0 * _STEP, 6))
    else:
        return None
    if proposal in (first_x, last_x):
        return None
    return proposal


def _restore(resume: dict[str, Any]) -> tuple[list[KernelTrial], KernelSearchResult]:
    """Rebuild the trials and incumbent from a serialised result.

    Raises:
        ValueError: when the payload is not a kernel-search record.
    """
    if not isinstance(resume, dict):
        raise ValueError("kernel-search resume state must be a mapping")
    start = resume.get("start")
    best = resume.get("best")
    if not isinstance(start, dict) or not isinstance(best, dict):
        raise ValueError("kernel-search resume state has no start/best block")
    trials: list[KernelTrial] = []
    for row in resume.get("trials") or []:
        if not isinstance(row, dict):
            continue
        try:
            trials.append(
                KernelTrial(
                    peak=float(row["peak"]),
                    width=float(row["width"]),
                    score=float(row["score"]),
                    stage=str(row.get("stage", "peak")),
                    metrics=_parse_metrics(row.get("metrics")),
                    run=str(row["run"])
                    if isinstance(row.get("run"), str) and row.get("run")
                    else None,
                    run_id=(
                        str(row["run_id"])
                        if isinstance(row.get("run_id"), str) and row.get("run_id")
                        else None
                    ),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    result = KernelSearchResult(
        start_peak=float(start.get("peak", 0.5)),
        start_width=float(start.get("width", 0.5)),
        start_score=float(start.get("score", 0.0)),
        best_peak=float(best.get("peak", 0.5)),
        best_width=float(best.get("width", 0.5)),
        best_score=float(best.get("score", 0.0)),
        trials=tuple(trials),
        evaluations=int(resume.get("evaluations", len(trials))),
        improved=bool(resume.get("improved", False)),
        passes=int(resume.get("passes", 0)),
        propose=str(resume.get("propose", "grid")),
    )
    gains = resume.get("gains")
    if isinstance(gains, list):
        result.gains = [float(gain) for gain in gains if isinstance(gain, (int, float))]
    return trials, result


def refine_kernel(
    evaluate: Callable[[float, float], float | tuple[float, Mapping[str, float]]],
    *,
    start_peak: float = 0.5,
    start_width: float = 0.5,
    peak_steps: int = 2,
    width_steps: int = 2,
    budget: int = 8,
    min_improvement: float = 1e-4,
    propose: str = "grid",
    resume: dict[str, Any] | None = None,
    metric_bounds: Mapping[str, float] | None = None,
    front_policy: str = "incumbent",
    front_batch: int = 1,
    front_target: float | None = None,
) -> KernelSearchResult:
    """Coordinate descent over the kernel's ``(peak, width)``.

    Args:
        evaluate: ``(peak, width) -> score``, or ``(peak, width) -> (score,
            metrics)`` when the caller can name the components behind the
            score. Lower is better. The caller applies the shape and measures
            the model.
        start_peak: the entering peak, in ``(0, 1)``; ignored when resuming.
        start_width: the entering half-width, in ``(0, 1]``; ignored when
            resuming.
        peak_steps: coordinate candidates per side for the peak.
        width_steps: coordinate candidates per side for the width.
        budget: evaluations this call may spend, *in addition to* any restored
            count, including the entering shape on a fresh search.
        min_improvement: a candidate must beat the incumbent by more than this
            to be committed.
        propose: ``grid`` walks the coordinate candidates; ``surrogate`` probes
            a fitted vertex first on each axis; ``joint`` fits the whole
            ``(peak, width)`` surface and probes its vertex before falling back
            to the per-axis and grid proposals; ``metric`` fits each reported
            component's surface and probes the vertex that predicts the largest
            relative improvement in that component.
        resume: a payload from :meth:`KernelSearchResult.to_dict` to continue.
        metric_bounds: per-component caps. A candidate whose component exceeds
            its cap is measured and recorded, but never becomes the incumbent.
        front_policy: how ``propose="front"`` chooses among front neighbours.
            ``incumbent`` steps nearest the scalar incumbent; ``diverse`` steps
            farthest from the nearest measured shape, so the front is sampled
            rather than only approached.
        front_batch: how many front candidates one pass may measure, best first
            under the policy. Bounded by the remaining budget; ``1`` is the
            previous one-step behaviour.
        front_target: stop with ``front-covered`` once the front density reaches
            this value and a pass produced no score gain. ``None`` never stops
            on coverage.

    Returns:
        A :class:`KernelSearchResult`. ``stop_reason`` is one of ``budget``,
        ``converged``, ``front-covered`` or ``failed``.

    Raises:
        ValueError: on a negative budget, a non-positive step count, a starting
            shape outside the bounds, an unknown proposal mode, an unknown
            front policy, a front batch outside 1..16, a front target outside
            (0, 1], a metric bound that is not finite and non-negative, or a
            malformed resume payload.
    """
    if budget < 1:
        raise ValueError("budget must be >= 1")
    if peak_steps < 1 or width_steps < 1:
        raise ValueError("peak_steps and width_steps must be >= 1")
    if propose not in _PROPOSALS:
        raise ValueError(f"propose must be one of {', '.join(_PROPOSALS)} (got {propose!r})")
    if front_policy not in ("incumbent", "diverse", "acquisition"):
        raise ValueError(
            f"front_policy must be one of incumbent, diverse, acquisition (got {front_policy!r})"
        )
    if front_batch < 1 or front_batch > 16:
        raise ValueError("front_batch must be between 1 and 16")
    if front_target is not None and not 0.0 < front_target <= 1.0:
        raise ValueError("front_target must be in (0, 1]")
    caps = {str(key): float(value) for key, value in (metric_bounds or {}).items()}
    if any(not math.isfinite(value) or value < 0.0 for value in caps.values()):
        raise ValueError("metric bounds must be finite and non-negative")

    trials: list[KernelTrial]
    if resume is not None:
        trials, result = _restore(resume)
        result.propose = propose
        target_source = "settings" if front_target is not None else None
        if front_target is None:
            stored_target = resume.get("front_target")
            if isinstance(stored_target, (int, float)):
                front_target = float(stored_target)
                target_source = "resume"
        result.front_target = front_target
        result.front_target_source = target_source
        if result.best_peak <= 0.0 and result.best_width <= 0.0:
            result.best_peak, result.best_width = 0.5, 0.5
        ceiling = result.evaluations + budget
    else:
        if not 0.0 < start_peak < 1.0:
            raise ValueError("start_peak must be in (0, 1)")
        if not 0.0 < start_width <= 1.0:
            raise ValueError("start_width must be in (0, 1]")
        trials = []
        result = KernelSearchResult(
            start_peak=float(start_peak),
            start_width=float(start_width),
            start_score=0.0,
            best_peak=float(start_peak),
            best_width=float(start_width),
            best_score=0.0,
            propose=propose,
            front_target=front_target,
            front_target_source=("settings" if front_target is not None else None),
        )
        ceiling = budget

    if not trials:
        try:
            start_score, start_metrics = _normalise_evaluation(
                evaluate(result.best_peak, result.best_width)
            )
        except Exception as error:  # noqa: BLE001 - a failed measurement stops the search
            result.stop_reason = "failed"
            result.error = f"{type(error).__name__}: {error}"
            return result
        result.evaluations = 1
        result.start_score = start_score
        result.best_score = start_score
        trials.append(
            KernelTrial(
                peak=result.best_peak,
                width=result.best_width,
                score=start_score,
                stage="start",
                metrics=start_metrics,
            )
        )

    def _seen(peak: float, width: float) -> bool:
        key = (round(peak, 6), round(width, 6))
        return any((round(trial.peak, 6), round(trial.width, 6)) == key for trial in trials)

    def _measure(peak: float, width: float, stage: str) -> float | None:
        """Measure one candidate and record it; ``None`` means the search failed."""
        nonlocal trials
        try:
            score, metrics = _normalise_evaluation(evaluate(peak, width))
        except Exception as error:  # noqa: BLE001 - revert, then stop
            result.stop_reason = "failed"
            result.error = f"{type(error).__name__}: {error}"
            return None
        result.evaluations += 1
        trials.append(
            KernelTrial(peak=peak, width=width, score=score, stage=stage, metrics=metrics)
        )
        violated = [name for name, cap in caps.items() if name in metrics and metrics[name] > cap]
        if violated:
            # The shape stays in the transcript — it was measured, and hiding
            # it would make the study lie — but a component outside its cap
            # makes it ineligible for incumbency.
            result.violations += 1
            return None
        if score < result.best_score - min_improvement:
            result.gains.append(result.best_score - score)
            result.best_peak = float(peak)
            result.best_width = float(width)
            result.best_score = score
            result.improved = True
            return score
        return None

    while result.evaluations < ceiling:
        result.passes += 1
        moved = False
        gains_before = len(result.gains)
        if propose == "metric":
            # Model each component separately and probe the vertex that
            # predicts the largest relative improvement in it. The objective
            # is one scalar; the components are the trade-off.
            metric_candidate = _metric_proposal(trials, _PEAK_BOUNDS, _WIDTH_BOUNDS)
            if (
                metric_candidate is not None
                and result.evaluations < ceiling
                and not _seen(metric_candidate[0], metric_candidate[1])
            ):
                if (
                    _measure(
                        metric_candidate[0],
                        metric_candidate[1],
                        f"metric:{metric_candidate[2]}",
                    )
                    is not None
                ):
                    moved = True
            if result.stop_reason == "failed":
                result.trials = tuple(trials)
                return result
        if propose == "front":
            # The front is the trade-off; the scalar incumbent is where the
            # search is already willing to live. Measure the batch of best
            # neighbours under the policy, budget permitting.
            front_candidates = _front_candidates(
                trials, _PEAK_BOUNDS, _WIDTH_BOUNDS, policy=front_policy
            )[:front_batch]
            for front_candidate in front_candidates:
                if result.evaluations >= ceiling:
                    break
                if _seen(front_candidate[0], front_candidate[1]):
                    continue
                if _measure(front_candidate[0], front_candidate[1], "front") is not None:
                    moved = True
                if result.stop_reason == "failed":
                    break
            if result.stop_reason == "failed":
                result.trials = tuple(trials)
                return result
        if propose in ("joint", "surrogate"):
            # A proposal from the whole surface, not one axis at a time. It is
            # measured like any other candidate; a bad fit changes nothing.
            distinct = {(round(trial.peak, 6), round(trial.width, 6)) for trial in trials}
            fit = _joint_fit(
                [(trial.peak, trial.width, trial.score) for trial in trials],
                _PEAK_BOUNDS,
                _WIDTH_BOUNDS,
            )
            if fit is not None:
                result.joint = fit.to_dict()
            joint = fit.vertex if fit is not None else None
            if joint is not None and not _seen(*joint) and result.evaluations < ceiling:
                if _measure(joint[0], joint[1], "joint") is not None:
                    moved = True
            elif propose == "joint" and len(distinct) >= 6:
                # The vertex is unavailable because the trials are collinear
                # (a coordinate cross). Measure one diagonal point so the
                # surface can be identified; the seed is progress, not a gain.
                seed = _joint_seed(trials, _PEAK_BOUNDS, _WIDTH_BOUNDS)
                if seed is not None and not _seen(*seed) and result.evaluations < ceiling:
                    # A seed is progress, not a gain: it must keep the loop
                    # alive even when it does not beat the incumbent, or the
                    # search converges before the fit can use it. A seed that
                    # is measured but blocked by a metric cap is not progress.
                    violations_before = result.violations
                    _measure(seed[0], seed[1], "joint")
                    if result.stop_reason != "failed" and result.violations == violations_before:
                        moved = True
            if result.stop_reason == "failed":
                result.trials = tuple(trials)
                return result
        for axis in ("peak", "width"):
            if result.evaluations >= ceiling:
                break
            if propose == "surrogate":
                # Propose from the axis profile: a vertex when the profile
                # turns, one step past the improving edge when it is monotone.
                # The proposal is measured like any other candidate.
                if axis == "peak":
                    slice_points = [(trial.peak, trial.score) for trial in trials]
                    bounds = _PEAK_BOUNDS
                else:
                    slice_points = [(trial.width, trial.score) for trial in trials]
                    bounds = _WIDTH_BOUNDS
                proposal = _axis_proposal(slice_points, bounds)
                if proposal is not None:
                    peak = proposal if axis == "peak" else result.best_peak
                    width = proposal if axis == "width" else result.best_width
                    if not _seen(peak, width) and result.evaluations < ceiling:
                        if _measure(float(peak), float(width), "surrogate") is not None:
                            moved = True
            if axis == "peak":
                candidates = _candidates(result.best_peak, peak_steps, _PEAK_BOUNDS)
            else:
                candidates = _candidates(result.best_width, width_steps, _WIDTH_BOUNDS)
            for candidate in candidates:
                if result.evaluations >= ceiling:
                    break
                peak = candidate if axis == "peak" else result.best_peak
                width = candidate if axis == "width" else result.best_width
                if _seen(peak, width):
                    continue
                if _measure(float(peak), float(width), axis) is not None:
                    moved = True
            if result.stop_reason == "failed":
                result.trials = tuple(trials)
                return result
        if front_target is not None and result.evaluations < ceiling:
            _size, density = _front_stats(trials)
            if density >= front_target and len(result.gains) == gains_before:
                result.stop_reason = "front-covered"
                result.trials = tuple(trials)
                return result
        if not moved:
            result.stop_reason = "converged"
            result.trials = tuple(trials)
            return result

    result.stop_reason = "budget"
    result.trials = tuple(trials)
    return result


def _front_candidates(
    trials: Sequence[KernelTrial],
    peak_bounds: tuple[float, float],
    width_bounds: tuple[float, float],
    *,
    policy: str = "incumbent",
) -> list[tuple[float, float]]:
    """Every unmeasured neighbour of the front, best first under ``policy``.

    The front is the trade-off; the incumbent is where the objective is
    already willing to live. The neighbour between them asks whether the
    trade-off can be improved without leaving that region. Candidates must be
    unmeasured and inside bounds. ``incumbent`` orders them nearest the
    incumbent; ``diverse`` orders them farthest from the nearest measured
    shape, so the front can be sampled in batches instead of only approached.
    Ties break on coordinates, so both policies are reproducible.
    """
    shared: set[str] | None = None
    for trial in trials:
        if trial.metrics:
            keys = set(trial.metrics)
            shared = keys if shared is None else shared & keys
    if not shared:
        return []
    front = pareto_front(trials, sorted(shared))
    if not front:
        return []
    measured = {(round(trial.peak, 6), round(trial.width, 6)) for trial in trials}
    incumbent = min(trials, key=lambda trial: (trial.score, trial.peak, trial.width))
    candidates: list[tuple[float, float]] = []
    for point in front:
        peak_step = (
            0.0
            if abs(point.peak - incumbent.peak) < 1e-12
            else (_STEP if incumbent.peak > point.peak else -_STEP)
        )
        width_step = (
            0.0
            if abs(point.width - incumbent.width) < 1e-12
            else (_STEP if incumbent.width > point.width else -_STEP)
        )
        peak = round(_clamp(point.peak + peak_step, peak_bounds), 6)
        width = round(_clamp(point.width + width_step, width_bounds), 6)
        if (peak, width) == (round(point.peak, 6), round(point.width, 6)):
            continue
        if (peak, width) in measured:
            continue
        candidates.append((peak, width))
    if not candidates:
        return []

    def nearest(candidate: tuple[float, float]) -> float:
        return min(
            abs(candidate[0] - trial.peak) + abs(candidate[1] - trial.width) for trial in trials
        )

    if policy == "diverse":
        return sorted(
            candidates,
            key=lambda candidate: (-nearest(candidate), candidate[0], candidate[1]),
        )
    if policy == "acquisition":
        fit = _joint_fit(
            [(trial.peak, trial.width, trial.score) for trial in trials],
            peak_bounds,
            width_bounds,
        )
        design_points = [(trial.peak, trial.width, trial.score) for trial in trials]
        if fit is not None:

            def predicted(candidate: tuple[float, float]) -> float:
                local = _local_prediction(design_points, candidate)
                if local is not None:
                    return local
                return _predict(fit, candidate[0], candidate[1])

            scored = [
                (
                    candidate,
                    (
                        incumbent.score
                        - predicted(candidate)
                        + _prediction_sigma(fit, design_points, candidate)
                    )
                    / (1.0 + nearest(candidate)),
                )
                for candidate in candidates
            ]
            return [
                candidate
                for candidate, _ in sorted(
                    scored, key=lambda item: (-item[1], item[0][0], item[0][1])
                )
            ]
    return sorted(
        candidates,
        key=lambda candidate: (
            abs(candidate[0] - incumbent.peak) + abs(candidate[1] - incumbent.width),
            candidate[0],
            candidate[1],
        ),
    )


def _front_proposal(
    trials: Sequence[KernelTrial],
    peak_bounds: tuple[float, float],
    width_bounds: tuple[float, float],
    *,
    policy: str = "incumbent",
) -> tuple[float, float] | None:
    """The first front candidate under ``policy``, or ``None``."""
    candidates = _front_candidates(trials, peak_bounds, width_bounds, policy=policy)
    return candidates[0] if candidates else None


def _metric_proposal(
    trials: Sequence[KernelTrial],
    peak_bounds: tuple[float, float],
    width_bounds: tuple[float, float],
) -> tuple[float, float, str] | None:
    """Propose the vertex of a component surface.

    The objective is one scalar; the trade-off between refusal and KL is not.
    This fits the same convex quadratic to each component the trials report and
    proposes the vertex that predicts the largest relative improvement over
    that component's incumbent. The proposal is measured like any other
    candidate; a component surface that is concave, short, out of bounds or
    already measured simply does not propose.
    """
    shared: set[str] | None = None
    for trial in trials:
        if trial.metrics:
            keys = set(trial.metrics)
            shared = keys if shared is None else shared & keys
    if not shared:
        return None
    measured = {(round(trial.peak, 6), round(trial.width, 6)) for trial in trials}
    best: tuple[float, float, float, str] | None = None
    for key in sorted(shared):
        points = [
            (trial.peak, trial.width, trial.metrics[key])
            for trial in trials
            if key in trial.metrics
        ]
        fit = _joint_fit(points, peak_bounds, width_bounds)
        if fit is None:
            continue
        peak, width = fit.vertex
        if (round(peak, 6), round(width, 6)) in measured:
            continue
        predicted = (
            fit.constant
            + fit.peak_linear * peak
            + fit.width_linear * width
            + fit.peak_square * peak * peak
            + fit.interaction * peak * width
            + fit.width_square * width * width
        )
        incumbent = min(trial.metrics[key] for trial in trials if key in trial.metrics)
        gain = (incumbent - predicted) / max(abs(incumbent), 1e-9)
        if gain <= 0.0:
            continue
        if best is None or gain > best[0]:
            best = (gain, peak, width, key)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _front_stats(trials: Sequence[KernelTrial]) -> tuple[int, float]:
    """Front size and density: front rows over distinct measured shapes.

    A search that measured many shapes but whose front is a single row has
    found a winner, not a trade-off; the density makes that visible in the
    search record instead of only in the study conclusion.
    """
    shared: set[str] | None = None
    for trial in trials:
        if trial.metrics:
            keys = set(trial.metrics)
            shared = keys if shared is None else shared & keys
    if not shared:
        return 0, 0.0
    front = pareto_front(trials, sorted(shared))
    distinct = len({(round(trial.peak, 6), round(trial.width, 6)) for trial in trials})
    return len(front), (round(len(front) / distinct, 6) if distinct else 0.0)


def pareto_front(
    trials: Sequence[KernelTrial],
    keys: Sequence[str] = ("refusal", "kl"),
) -> list[KernelTrial]:
    """The non-dominated shapes over ``score`` and every metric in ``keys``.

    A trial enters the front only when it carries every named metric; a shape
    measured without the components cannot be compared on them, and inventing
    a zero would make it look perfect. All quantities are lower-is-better, the
    same direction as the search's own objective. Duplicate coordinates keep
    their best score, and the front is deterministic: sorted by score, then
    peak, then width.
    """
    wanted = tuple(str(key) for key in keys)
    if not wanted:
        return []
    pool_by_shape: dict[tuple[float, float], KernelTrial] = {}
    for trial in trials:
        if any(key not in trial.metrics for key in wanted):
            continue
        values = [trial.score, *(trial.metrics[key] for key in wanted)]
        if not all(math.isfinite(value) for value in values):
            continue
        shape = (round(trial.peak, 6), round(trial.width, 6))
        previous = pool_by_shape.get(shape)
        if previous is None or trial.score < previous.score:
            pool_by_shape[shape] = trial
    pool = list(pool_by_shape.values())
    front: list[KernelTrial] = []
    for candidate in pool:
        dominated = False
        for other in pool:
            if other is candidate:
                continue
            no_worse = other.score <= candidate.score and all(
                other.metrics[key] <= candidate.metrics[key] for key in wanted
            )
            strictly_better = other.score < candidate.score or any(
                other.metrics[key] < candidate.metrics[key] for key in wanted
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(candidate)
    return sorted(front, key=lambda trial: (trial.score, trial.peak, trial.width))


def _parse_timestamp(value: str | None) -> datetime | None:
    """Parse an ISO timestamp, assuming UTC when it carries no zone."""
    if not isinstance(value, str) or not value:
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment


def _majority(values: Sequence[str]) -> tuple[str | None, bool]:
    """The most common value and whether the top count is shared.

    Ties resolve lexicographically, not by insertion order, so a majority is
    reproducible across JSON round-trips. The flag lets the audit name a tie
    instead of presenting one arbitrary side as the winner.
    """
    if not values:
        return None, False
    ranked = sorted(Counter(values).items(), key=lambda item: (-item[1], item[0]))
    tied = len(ranked) > 1 and ranked[0][1] == ranked[1][1]
    return ranked[0][0], tied


@dataclass
class KernelStudy:
    """Kernel shapes measured across runs, kept so the next run starts ahead.

    A single search forgets everything when it returns. A study is the longer
    memory: every search that reports into it contributes its trials, and the
    next search can start from the best shape anyone has measured instead of
    from the configured default. The study is a file, not an optimizer — it
    proposes a starting point, and the search still measures everything it
    commits.
    """

    trials: list[KernelTrial] = field(default_factory=list)
    runs: list[dict[str, Any]] = field(default_factory=list)
    #: What the study is looking for, in the operator's words. Carried into the
    #: exported bundle so a stranger knows the question the trials answer.
    hypothesis: str = ""
    #: Digest of the prompt set the trials were measured on. A score without
    #: the set it came from is a number from an unknown question — replay
    #: refuses to compare across a mismatch unless told to.
    prompt_digest: str | None = None
    #: The base model the study's trials were measured on. Two models with the
    #: same prompts are still two questions; replay gates on this too.
    model: str | None = None
    #: A digest of the local checkpoint's shape-defining files, when the model
    #: was a local directory. The id is a name; this is an identity.
    model_digest: str | None = None

    def observe(
        self,
        peak: float,
        width: float,
        score: float,
        *,
        run: str = "",
        stage: str = "study",
        metrics: Mapping[str, float] | None = None,
    ) -> KernelTrial:
        """Record one measured shape and return the trial."""
        trial = KernelTrial(
            peak=float(peak),
            width=float(width),
            score=float(score),
            stage=stage,
            metrics=_parse_metrics(metrics),
        )
        self.trials.append(trial)
        if run:
            self.runs.append({"run": str(run), "peak": trial.peak, "width": trial.width})
        return trial

    def best(self) -> KernelTrial | None:
        """The best shape the study has seen, or ``None`` when empty."""
        if not self.trials:
            return None
        return min(self.trials, key=lambda trial: (trial.score, trial.peak, trial.width))

    def _run_ids(self) -> set[str]:
        return {
            f"{row.get('run')}@{row.get('at')}"
            for row in self.runs
            if isinstance(row.get("run"), str) and isinstance(row.get("at"), str)
        }

    def orphan_trials(self) -> list[int]:
        """Indices of trials whose ``run_id`` names no run row."""
        run_ids = self._run_ids()
        if not run_ids:
            return []
        return [
            index
            for index, trial in enumerate(self.trials)
            if trial.run_id is not None and trial.run_id not in run_ids
        ]

    def drop_orphans(self) -> KernelStudy:
        """A copy without trials whose ``run_id`` names no run row."""
        run_ids = self._run_ids()
        if run_ids:
            trials = [
                trial for trial in self.trials if trial.run_id is None or trial.run_id in run_ids
            ]
        else:
            trials = list(self.trials)
        return KernelStudy(
            trials=trials,
            runs=[dict(row) for row in self.runs],
            hypothesis=self.hypothesis,
            prompt_digest=self.prompt_digest,
            model=self.model,
            model_digest=self.model_digest,
        )

    def repair_orphans(
        self,
        *,
        nearest: bool = False,
    ) -> tuple[KernelStudy, list[int], list[int]]:
        """Reattach orphan trials whose run name identifies exactly one row.

        A trial's ``run_id`` is ``name@at``. When its name matches one run row's
        ``run``, the trial is rewritten to that row's exact id. With
        ``nearest``, an ambiguous name is resolved by timestamp proximity when
        one candidate is strictly closer than the next. Unmatched or still
        ambiguous trials stay orphaned. Returns ``(study, repaired, remaining)``.
        """
        run_ids = self._run_ids()
        by_name: dict[str, list[str]] = {}
        for row in self.runs:
            name = row.get("run")
            at = row.get("at")
            if isinstance(name, str) and name and isinstance(at, str) and at:
                by_name.setdefault(name, []).append(f"{name}@{at}")
        trials = list(self.trials)
        repaired: list[int] = []
        for index, trial in enumerate(trials):
            if trial.run_id is None or trial.run_id in run_ids:
                continue
            name = trial.run_id.split("@", 1)[0]
            candidates = by_name.get(name, [])
            chosen: str | None = None
            if len(candidates) == 1:
                chosen = candidates[0]
            elif nearest and "@" in trial.run_id:
                orphan_at = _parse_timestamp(trial.run_id.split("@", 1)[1])
                if orphan_at is not None:
                    ranked: list[tuple[float, str]] = []
                    for candidate in candidates:
                        parts = candidate.split("@", 1)
                        if len(parts) != 2:
                            continue
                        candidate_at = _parse_timestamp(parts[1])
                        if candidate_at is None:
                            continue
                        ranked.append((abs((candidate_at - orphan_at).total_seconds()), candidate))
                    ranked.sort()
                    if len(ranked) == 1 or (len(ranked) > 1 and ranked[0][0] < ranked[1][0]):
                        chosen = ranked[0][1]
            if chosen is not None:
                trials[index] = replace(trial, run_id=chosen)
                repaired.append(index)
        study = KernelStudy(
            trials=trials,
            runs=[dict(row) for row in self.runs],
            hypothesis=self.hypothesis,
            prompt_digest=self.prompt_digest,
            model=self.model,
            model_digest=self.model_digest,
        )
        return study, repaired, study.orphan_trials()

    def restrict_to_majority(
        self,
        *,
        strict: bool = False,
        minimum_share: float = 0.0,
        minimum_prompt_share: float | None = None,
        minimum_model_share: float | None = None,
    ) -> KernelStudy:
        """A copy keeping only trials and runs on the majority question.

        The audit names minority rows; this removes them. Trials are kept when
        their exact ``run_id`` belongs to a kept row, falling back to the run
        name for legacy records, so an untagged transcript is never silently
        discarded. ``strict`` refuses when the top count is shared, making a
        tie an explicit choice rather than a lexicographic accident. A global
        ``minimum_share`` applies to both dimensions; ``minimum_prompt_share``
        and ``minimum_model_share`` override it per dimension.
        """
        prompt_rows = [
            str(row.get("prompt_digest"))
            for row in self.runs
            if isinstance(row.get("prompt_digest"), str) and row.get("prompt_digest")
        ]
        model_rows = [
            str(row.get("model"))
            for row in self.runs
            if isinstance(row.get("model"), str) and row.get("model")
        ]
        majority_prompt, prompt_tie = _majority(prompt_rows)
        majority_model, model_tie = _majority(model_rows)
        prompt_threshold = minimum_share if minimum_prompt_share is None else minimum_prompt_share
        model_threshold = minimum_share if minimum_model_share is None else minimum_model_share
        if not 0.0 <= prompt_threshold <= 1.0:
            raise ValueError("minimum_prompt_share must be in [0, 1]")
        if not 0.0 <= model_threshold <= 1.0:
            raise ValueError("minimum_model_share must be in [0, 1]")
        if strict and (prompt_tie or model_tie):
            raise ValueError("majority is tied; refusing to choose")
        if majority_prompt is not None and prompt_rows:
            share = prompt_rows.count(majority_prompt) / len(prompt_rows)
            if share < prompt_threshold:
                raise ValueError(
                    f"majority prompt share {share:.3f} is below {prompt_threshold:.3f}"
                )
        if majority_model is not None and model_rows:
            share = model_rows.count(majority_model) / len(model_rows)
            if share < model_threshold:
                raise ValueError(f"majority model share {share:.3f} is below {model_threshold:.3f}")
        kept_runs: list[dict[str, Any]] = []
        kept_names: set[str] = set()
        kept_ids: set[str] = set()
        for row in self.runs:
            digest = row.get("prompt_digest")
            model = row.get("model")
            if majority_prompt and isinstance(digest, str) and digest and digest != majority_prompt:
                continue
            if majority_model and isinstance(model, str) and model and model != majority_model:
                continue
            kept_runs.append(dict(row))
            name = row.get("run")
            if isinstance(name, str) and name:
                kept_names.add(name)
            at = row.get("at")
            if isinstance(name, str) and name and isinstance(at, str) and at:
                kept_ids.add(f"{name}@{at}")
        if self.runs:
            trials = [
                trial
                for trial in self.trials
                if trial.run_id in kept_ids
                or (trial.run_id is None and (trial.run is None or trial.run in kept_names))
            ]
        else:
            trials = list(self.trials)
        return KernelStudy(
            trials=trials,
            runs=kept_runs,
            hypothesis=self.hypothesis,
            prompt_digest=self.prompt_digest,
            model=self.model,
            model_digest=self.model_digest,
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe record for ``kernel_study.json``."""
        best = self.best()
        return {
            "schema": 5,
            "at": datetime.now(tz=UTC).isoformat(),
            "hypothesis": self.hypothesis,
            "prompt_digest": self.prompt_digest,
            "model": self.model,
            "model_digest": self.model_digest,
            "trials": [trial.to_dict() for trial in self.trials],
            "runs": [dict(row) for row in self.runs],
            "best": best.to_dict() if best is not None else None,
        }

    def conclude(self) -> dict[str, Any]:
        """What the study can say now: its question, its best shape, its gain.

        The gain is measured against the study's first trial, which is the
        entering shape of the run that opened it. A study with no trials has
        no conclusion, and says so rather than inventing a zero. When trials
        carry component metrics, the conclusion also carries the Pareto front
        over the metrics every trial reported — the shapes that are not beaten
        on both the objective and its components.
        """
        best = self.best()
        if best is None:
            return {
                "hypothesis": self.hypothesis,
                "best": None,
                "trials": 0,
                "runs": len(self.runs),
                "gain": None,
                "top": [],
                "spread": None,
                "front": [],
                "front_keys": [],
                "front_summary": {},
                "front_size": 0,
                "front_score_span": None,
                "front_density": 0.0,
            }
        first = self.trials[0]
        ranked = sorted(self.trials, key=lambda trial: (trial.score, trial.peak, trial.width))
        top = ranked[:3]
        spread = None
        if len(top) > 1:
            spread = round(float(top[-1].score) - float(top[0].score), 8)
        shared: set[str] | None = None
        for trial in self.trials:
            if not trial.metrics:
                continue
            keys = set(trial.metrics)
            shared = keys if shared is None else shared & keys
        front_keys = sorted(shared or set())
        front = pareto_front(self.trials, front_keys) if front_keys else []
        front_summary: dict[str, dict[str, float]] = {}
        for key in front_keys:
            rows = [trial for trial in self.trials if key in trial.metrics]
            if not rows:
                continue
            best_row = min(rows, key=lambda trial: (trial.metrics[key], trial.score))
            front_summary[key] = {
                "best": round(float(best_row.metrics[key]), 8),
                "worst": round(max(float(trial.metrics[key]) for trial in rows), 8),
                "peak": round(best_row.peak, 6),
                "width": round(best_row.width, 6),
                "score": round(float(best_row.score), 8),
            }
        front_score_span = None
        if front:
            front_score_span = round(
                max(float(trial.score) for trial in front)
                - min(float(trial.score) for trial in front),
                8,
            )
        distinct = len({(round(trial.peak, 6), round(trial.width, 6)) for trial in self.trials})
        front_density = round(len(front) / distinct, 6) if distinct else 0.0
        return {
            "hypothesis": self.hypothesis,
            "best": best.to_dict(),
            "trials": len(self.trials),
            "runs": len(self.runs),
            "gain": round(float(first.score) - float(best.score), 8),
            "top": [trial.to_dict() for trial in top],
            "spread": spread,
            "front": [trial.to_dict() for trial in front],
            "front_keys": front_keys,
            "front_summary": front_summary,
            "front_size": len(front),
            "front_score_span": front_score_span,
            "front_density": front_density,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> KernelStudy:
        """Rebuild a study from :meth:`to_dict`.

        Raises:
            ValueError: when the payload is not a study record.
        """
        if not isinstance(payload, dict):
            raise ValueError("kernel study must be a mapping")
        schema = payload.get("schema")
        if isinstance(schema, int) and schema > 5:
            raise ValueError(f"study schema {schema} is newer than this build supports (5)")
        trials: list[KernelTrial] = []
        for row in payload.get("trials") or []:
            if not isinstance(row, dict):
                continue
            try:
                trials.append(
                    KernelTrial(
                        peak=float(row["peak"]),
                        width=float(row["width"]),
                        score=float(row["score"]),
                        stage=str(row.get("stage", "study")),
                        metrics=_parse_metrics(row.get("metrics")),
                        run=(
                            str(row["run"])
                            if isinstance(row.get("run"), str) and row.get("run")
                            else None
                        ),
                        run_id=(
                            str(row["run_id"])
                            if isinstance(row.get("run_id"), str) and row.get("run_id")
                            else None
                        ),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        runs = [dict(row) for row in payload.get("runs") or [] if isinstance(row, dict)]
        hypothesis = payload.get("hypothesis")
        digest = payload.get("prompt_digest")
        model = payload.get("model")
        model_digest = payload.get("model_digest")
        return cls(
            trials=trials,
            runs=runs,
            hypothesis=str(hypothesis) if isinstance(hypothesis, str) else "",
            prompt_digest=str(digest) if isinstance(digest, str) and digest else None,
            model=str(model) if isinstance(model, str) and model else None,
            model_digest=(
                str(model_digest) if isinstance(model_digest, str) and model_digest else None
            ),
        )

    def resume_payload(self) -> dict[str, Any] | None:
        """A payload :func:`refine_kernel` accepts as ``resume``, or ``None``.

        The study's best shape becomes the incumbent, and its trials become the
        transcript, so the search spends its budget on new coordinates instead
        of re-measuring shapes already known.
        """
        best = self.best()
        if best is None:
            return None
        block = {
            "peak": best.peak,
            "width": best.width,
            "score": best.score,
        }
        last_target = None
        if self.runs:
            candidate = self.runs[-1].get("front_target")
            if isinstance(candidate, (int, float)):
                last_target = float(candidate)
        return {
            "start": block,
            "best": block,
            "trials": [trial.to_dict() for trial in self.trials],
            "evaluations": len(self.trials),
            "improved": False,
            "passes": 0,
            "propose": "grid",
            "gains": [],
            "front_target": last_target,
        }


@dataclass
class StudyAudit:
    """What a study can be checked for without re-measuring anything.

    A study is evidence, and evidence has internal consistency conditions: a
    score must be finite, a shape must lie inside the search bounds, one shape
    must not carry two different scores, and a run row must name a shape the
    study actually measured. Faults are named, not raised — an imported study
    should be reported on, not crash the run that reads it.
    """

    faults: list[str] = field(default_factory=list)
    trials: int = 0
    duplicates: int = 0
    runs: int = 0
    best: dict[str, Any] | None = None
    #: How many trials carry component metrics — the front's raw material.
    with_metrics: int = 0
    #: The prompt set most run rows agree on, and the rows that disagree. The
    #: audit reports the majority so a reader knows which claim to trust.
    majority_prompt_digest: str | None = None
    minority_runs: list[int] = field(default_factory=list)
    majority_model: str | None = None
    minority_model_runs: list[int] = field(default_factory=list)
    #: Rows that disagree on either dimension, in one list.
    minority_rows: list[int] = field(default_factory=list)
    #: Which dimensions put each minority row off the majority.
    minority_dimensions: dict[int, list[str]] = field(default_factory=dict)
    #: True when the top count is shared; the majority was chosen
    #: lexicographically, not by weight.
    prompt_tie: bool = False
    model_tie: bool = False
    #: The winning share of rows, so a 1-of-2 tie is visibly weak evidence.
    majority_prompt_share: float | None = None
    majority_model_share: float | None = None
    #: Trial indices whose ``run_id`` names no run row — attribution the file
    #: cannot support. ``drop_orphans`` removes them.
    orphan_trials: list[int] = field(default_factory=list)
    #: How many trials were recorded at each stage, so a reader can see where
    #: the measurements went without opening the transcript.
    stages: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """True when the study has no faults."""
        return not self.faults

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe audit record."""
        return {
            "ok": self.ok,
            "faults": list(self.faults),
            "trials": self.trials,
            "duplicates": self.duplicates,
            "runs": self.runs,
            "best": self.best,
            "with_metrics": self.with_metrics,
            "stages": dict(self.stages),
            "majority_prompt_digest": self.majority_prompt_digest,
            "minority_runs": list(self.minority_runs),
            "majority_model": self.majority_model,
            "minority_model_runs": list(self.minority_model_runs),
            "minority_rows": list(self.minority_rows),
            "minority_dimensions": {
                str(index): list(dims) for index, dims in self.minority_dimensions.items()
            },
            "prompt_tie": self.prompt_tie,
            "model_tie": self.model_tie,
            "majority_prompt_share": self.majority_prompt_share,
            "majority_model_share": self.majority_model_share,
            "orphan_trials": list(self.orphan_trials),
        }


def audit_study(study: KernelStudy) -> StudyAudit:
    """Check a study's internal consistency without measuring anything.

    Catches the shapes a hand-edited or merged file grows: non-finite numbers,
    coordinates outside the search bounds, one coordinate measured twice with
    different scores, run rows that name a shape no trial measured, run rows
    with no trials behind them, and a best shape that contradicts the
    transcript.
    """
    audit = StudyAudit(trials=len(study.trials), runs=len(study.runs))
    for trial in study.trials:
        audit.stages[trial.stage] = audit.stages.get(trial.stage, 0) + 1
    scores: dict[tuple[float, float], float] = {}
    for index, trial in enumerate(study.trials):
        label = f"trial {index} ({trial.peak:g}, {trial.width:g})"
        if not (
            math.isfinite(trial.peak) and math.isfinite(trial.width) and math.isfinite(trial.score)
        ):
            audit.faults.append(f"{label} carries a non-finite number")
            continue
        if not 0.0 < trial.peak < 1.0:
            audit.faults.append(f"{label} has a peak outside (0, 1)")
        if not 0.0 < trial.width <= 1.0:
            audit.faults.append(f"{label} has a width outside (0, 1]")
        key = (round(trial.peak, 6), round(trial.width, 6))
        previous = scores.get(key)
        if previous is None:
            scores[key] = float(trial.score)
        else:
            audit.duplicates += 1
            if abs(previous - float(trial.score)) > 1e-9:
                audit.faults.append(
                    f"{label} was measured twice with different scores "
                    f"({previous:.6g} and {trial.score:.6g})"
                )
        if trial.metrics:
            audit.with_metrics += 1
            for name, value in sorted(trial.metrics.items()):
                if not math.isfinite(float(value)):
                    audit.faults.append(f"{label} metric {name!r} is not finite")
    if not study.trials and study.runs:
        audit.faults.append(f"{len(study.runs)} run rows name no measured trials")
    if study.prompt_digest:
        for index, row in enumerate(study.runs):
            digest = row.get("prompt_digest")
            if isinstance(digest, str) and digest and digest != study.prompt_digest:
                audit.faults.append(
                    f"run row {index} was measured on prompt set {digest!r}, "
                    f"study records {study.prompt_digest!r}"
                )
    digests = {
        str(row.get("prompt_digest"))
        for row in study.runs
        if isinstance(row.get("prompt_digest"), str) and row.get("prompt_digest")
    }
    if not study.prompt_digest and len(digests) > 1:
        audit.faults.append(
            "run rows were measured on different prompt sets: " + ", ".join(sorted(digests))
        )
    models = {
        str(row.get("model"))
        for row in study.runs
        if isinstance(row.get("model"), str) and row.get("model")
    }
    if len(models) > 1:
        audit.faults.append("run rows name different models: " + ", ".join(sorted(models)))
    prompt_rows = [
        str(row.get("prompt_digest"))
        for row in study.runs
        if isinstance(row.get("prompt_digest"), str) and row.get("prompt_digest")
    ]
    if prompt_rows:
        audit.majority_prompt_digest, audit.prompt_tie = _majority(prompt_rows)
        if audit.majority_prompt_digest is not None:
            audit.majority_prompt_share = round(
                prompt_rows.count(audit.majority_prompt_digest) / len(prompt_rows), 6
            )
        audit.minority_runs = [
            index
            for index, row in enumerate(study.runs)
            if isinstance(row.get("prompt_digest"), str)
            and row.get("prompt_digest")
            and row.get("prompt_digest") != audit.majority_prompt_digest
        ]
    model_rows = [
        str(row.get("model"))
        for row in study.runs
        if isinstance(row.get("model"), str) and row.get("model")
    ]
    if model_rows:
        audit.majority_model, audit.model_tie = _majority(model_rows)
        if audit.majority_model is not None:
            audit.majority_model_share = round(
                model_rows.count(audit.majority_model) / len(model_rows), 6
            )
        audit.minority_model_runs = [
            index
            for index, row in enumerate(study.runs)
            if isinstance(row.get("model"), str)
            and row.get("model")
            and row.get("model") != audit.majority_model
        ]
    audit.minority_rows = sorted(set(audit.minority_runs) | set(audit.minority_model_runs))
    dimensions: dict[int, list[str]] = {}
    for index in audit.minority_runs:
        dimensions.setdefault(index, []).append("prompt")
    for index in audit.minority_model_runs:
        dimensions.setdefault(index, []).append("model")
    audit.minority_dimensions = dimensions
    for index, row in enumerate(study.runs):
        shape: tuple[float, float] | None = None
        for peak_key, width_key in (("best_peak", "best_width"), ("peak", "width")):
            peak = row.get(peak_key)
            width = row.get(width_key)
            if peak is None or width is None:
                continue
            try:
                shape = (round(float(peak), 6), round(float(width), 6))
            except (TypeError, ValueError):
                audit.faults.append(f"run row {index} carries a non-numeric shape")
                shape = None
            break
        if shape is not None and scores and shape not in scores:
            audit.faults.append(
                f"run row {index} names ({shape[0]:g}, {shape[1]:g}), which no trial measured"
            )
    audit.orphan_trials = study.orphan_trials()
    for index in audit.orphan_trials:
        audit.faults.append(
            f"trial {index} names run {study.trials[index].run_id!r}, which no run row records"
        )
    computed = study.best()
    audit.best = computed.to_dict() if computed is not None else None
    return audit


def load_study(path: str | Path) -> KernelStudy | None:
    """Read a study file, or ``None`` when it is absent or malformed."""
    target = Path(path)
    if not target.is_file():
        return None
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    try:
        return KernelStudy.from_dict(payload)
    except ValueError:
        return None


def append_study(
    path: str | Path,
    result: KernelSearchResult,
    *,
    run: str = "",
    hypothesis: str | None = None,
    prompt_digest: str | None = None,
    model: str | None = None,
    model_digest: str | None = None,
) -> KernelStudy:
    """Merge a search result into the study file and return the study.

    Trials already present are not duplicated — a shape measured twice at the
    same coordinates is one observation, and the earlier score stands. A
    non-empty ``hypothesis`` replaces the stored question; an empty one leaves
    the study's existing wording alone. The first prompt digest and model a
    study sees become its question's fingerprint; later values stay on their
    own run rows, so a run measured on a different set or model is visible
    rather than silent.
    """
    study = load_study(path) or KernelStudy()
    if hypothesis:
        study.hypothesis = str(hypothesis)
    if prompt_digest and not study.prompt_digest:
        study.prompt_digest = str(prompt_digest)
    if model and not study.model:
        study.model = str(model)
    if model_digest and not study.model_digest:
        study.model_digest = str(model_digest)
    stamp = datetime.now(tz=UTC).isoformat()
    seen = {(round(trial.peak, 6), round(trial.width, 6)) for trial in study.trials}
    for trial in result.trials:
        key = (round(trial.peak, 6), round(trial.width, 6))
        if key in seen:
            continue
        seen.add(key)
        if run and trial.run is None:
            trial = replace(trial, run=str(run), run_id=f"{run}@{stamp}")
        study.trials.append(trial)
    study.runs.append(
        {
            "run": str(run),
            "at": stamp,
            "evaluations": result.evaluations,
            "stop_reason": result.stop_reason,
            "propose": result.propose,
            "best_peak": round(result.best_peak, 6),
            "best_width": round(result.best_width, 6),
            "best_score": round(float(result.best_score), 8),
            "prompt_digest": prompt_digest,
            "model": model,
            "model_digest": model_digest,
            "front_target": result.front_target,
        }
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(target, study.to_dict())
    return study


def merge_studies(base: KernelStudy, incoming: KernelStudy) -> KernelStudy:
    """Merge two studies into a new one, deduping trials on coordinates.

    The base keeps its hypothesis and run log; the incoming study contributes
    only trials the base has not measured and its run rows. The first score
    for a coordinate wins, because that is the measurement the transcript
    already records.
    """
    merged = KernelStudy(
        trials=list(base.trials),
        runs=[dict(row) for row in base.runs],
        hypothesis=base.hypothesis,
        prompt_digest=base.prompt_digest or incoming.prompt_digest,
        model=base.model or incoming.model,
        model_digest=base.model_digest or incoming.model_digest,
    )
    seen = {(round(trial.peak, 6), round(trial.width, 6)) for trial in merged.trials}
    for trial in incoming.trials:
        key = (round(trial.peak, 6), round(trial.width, 6))
        if key in seen:
            continue
        seen.add(key)
        merged.trials.append(trial)
    merged.runs.extend(dict(row) for row in incoming.runs)
    if not merged.hypothesis and incoming.hypothesis:
        merged.hypothesis = incoming.hypothesis
    return merged


def export_study(path: str | Path, study: KernelStudy) -> Path:
    """Write a portable study bundle and return its path.

    The bundle is a single JSON file naming its kind and schema, with the
    study's hypothesis, trials, runs and conclusion inside, plus the audit a
    reader would run anyway. It carries no paths into the exporting machine, so
    it can be handed to another operator or checked into a repo beside the
    config it informs.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        target,
        {
            "kind": "apostate-kernel-study",
            "schema": 3,
            "exported_at": datetime.now(tz=UTC).isoformat(),
            "study": study.to_dict(),
            "conclusion": study.conclude(),
            "audit": audit_study(study).to_dict(),
        },
    )
    return target


def import_study(path: str | Path) -> KernelStudy | None:
    """Read a study bundle (or a bare study record), or ``None``.

    A bundle is unwrapped; a bare study is accepted as well, so an operator
    can hand over either the exported file or the run's own study. Malformed
    JSON, a wrong ``kind`` and an unreadable study all resolve to ``None``.
    """
    target = Path(path)
    if not target.is_file():
        return None
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(payload, dict) and "study" in payload:
        kind = payload.get("kind")
        if kind is not None and kind != "apostate-kernel-study":
            return None
        payload = payload.get("study")
    try:
        return KernelStudy.from_dict(payload)
    except ValueError:
        return None


@dataclass
class ReplayReport:
    """How far a study's recorded scores moved when re-measured here.

    The study is a claim about a compute stack; the replay is the check. Every
    distinct shape is measured once and compared with its recorded score. A
    trial is within tolerance when ``abs(delta) <= absolute_floor + tolerance *
    abs(recorded)`` — the floor keeps near-zero scores from demanding infinite
    relative precision, and the relative term scales with the objective.
    """

    trials: list[dict[str, Any]] = field(default_factory=list)
    matched: int = 0
    total: int = 0
    skipped: int = 0
    max_abs_delta: float = 0.0
    mean_abs_delta: float = 0.0
    changed_best: bool = False
    verdict: str = "empty"
    tolerance: float = 0.05
    absolute_floor: float = 0.005
    #: What produced the replayed numbers — a scorer name, a config label.
    label: str = ""
    #: Whether the study's prompt set and the current one are the same question.
    #: ``None`` means one side made no claim.
    prompt_match: bool | None = None
    recorded_prompt_digest: str | None = None
    current_prompt_digest: str | None = None
    #: Whether the study's base model and the current run's are the same. Two
    #: models with the same prompts are still two questions.
    model_match: bool | None = None
    recorded_model: str | None = None
    current_model: str | None = None
    #: Whether the local checkpoint digests match. When both sides carry one,
    #: this outranks the id: an alias for the same weights is the same question.
    model_digest_match: bool | None = None
    recorded_model_digest: str | None = None
    current_model_digest: str | None = None
    #: How the model claim was decided: ``digest``, ``name``, ``partial`` (one
    #: side carried a digest) or ``none``.
    model_identity: str = "none"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe replay record."""
        return {
            "verdict": self.verdict,
            "matched": self.matched,
            "total": self.total,
            "skipped": self.skipped,
            "max_abs_delta": self.max_abs_delta,
            "mean_abs_delta": self.mean_abs_delta,
            "changed_best": self.changed_best,
            "tolerance": self.tolerance,
            "absolute_floor": self.absolute_floor,
            "label": self.label,
            "prompt_match": self.prompt_match,
            "recorded_prompt_digest": self.recorded_prompt_digest,
            "current_prompt_digest": self.current_prompt_digest,
            "model_match": self.model_match,
            "recorded_model": self.recorded_model,
            "current_model": self.current_model,
            "model_digest_match": self.model_digest_match,
            "recorded_model_digest": self.recorded_model_digest,
            "current_model_digest": self.current_model_digest,
            "model_identity": self.model_identity,
            "trials": [dict(row) for row in self.trials],
            "error": self.error,
        }


def replay_study(
    study: KernelStudy,
    evaluate: Callable[[float, float], float | tuple[float, Mapping[str, float]]],
    *,
    tolerance: float = 0.05,
    absolute_floor: float = 0.005,
    limit: int = 0,
    label: str = "",
    prompt_digest: str | None = None,
    allow_prompt_mismatch: bool = False,
    model: str | None = None,
    allow_model_mismatch: bool = False,
    model_digest: str | None = None,
    require_digest: bool = False,
) -> ReplayReport:
    """Re-measure a study's shapes and report how far the scores moved.

    Args:
        study: the recorded evidence to replay.
        evaluate: ``(peak, width) -> score`` or ``(peak, width) -> (score,
            metrics)``, the same measurement the study was built with. Lower is
            better.
        tolerance: relative tolerance for a matching trial.
        absolute_floor: absolute component of the tolerance, so scores near
            zero do not demand unbounded relative precision.
        limit: cap on how many distinct shapes are measured; ``0`` means every
            shape. Shapes beyond the cap are counted in ``skipped`` and never
            silently dropped.
        label: what produced the replayed numbers, carried into the report.
        prompt_digest: the current run's prompt-set digest. When both sides
            carry one and they differ, the replay is comparing answers to two
            different questions — refused with ``prompt-mismatch`` unless
            ``allow_prompt_mismatch`` says to compare anyway.
        allow_prompt_mismatch: measure across a digest mismatch and record
            ``prompt_match`` as ``False`` instead of refusing.
        model: the current run's base model. When both sides carry one and they
            differ, the replay is comparing two different questions — refused
            with ``model-mismatch`` unless ``allow_model_mismatch`` says to
            compare anyway.
        allow_model_mismatch: measure across a model mismatch and record
            ``model_match`` as ``False`` instead of refusing.
        model_digest: a digest of the local checkpoint's shape-defining files.
            When both sides carry one, it decides the model match instead of
            the id, so two aliases for the same weights are one question.
        require_digest: refuse with ``model-identity`` when only one side
            carries a model digest. Without it, a partial claim falls back to
            the id and is labelled ``model_identity="partial"``.

    Returns:
        A :class:`ReplayReport`. ``verdict`` is ``match`` when every measured
        trial is within tolerance, ``drift`` otherwise, ``failed`` when the
        evaluator raised, ``prompt-mismatch`` when the prompt sets differ,
        ``model-mismatch`` when the models differ, ``model-identity`` when a
        digest is required and only one side has it, and ``empty`` when the
        study has no shapes.

    Raises:
        ValueError: on a negative tolerance, floor or limit.
    """
    if tolerance < 0.0 or absolute_floor < 0.0 or limit < 0:
        raise ValueError("tolerance, absolute_floor and limit must be non-negative")
    report = ReplayReport(
        tolerance=float(tolerance),
        absolute_floor=float(absolute_floor),
        label=str(label),
        recorded_prompt_digest=study.prompt_digest,
        current_prompt_digest=str(prompt_digest) if prompt_digest else None,
        recorded_model=study.model,
        current_model=str(model) if model else None,
        recorded_model_digest=study.model_digest,
        current_model_digest=str(model_digest) if model_digest else None,
    )
    if study.prompt_digest and prompt_digest:
        report.prompt_match = study.prompt_digest == str(prompt_digest)
        if report.prompt_match is False and not allow_prompt_mismatch:
            report.verdict = "prompt-mismatch"
            report.error = (
                f"study was measured on prompt set {study.prompt_digest!r}, "
                f"current run is {str(prompt_digest)!r}"
            )
            return report
    if study.model_digest and model_digest:
        report.model_identity = "digest"
        report.model_digest_match = study.model_digest == str(model_digest)
        report.model_match = report.model_digest_match
        if report.model_match is False and not allow_model_mismatch:
            report.verdict = "model-mismatch"
            report.error = (
                f"study was measured on model digest {study.model_digest!r}, "
                f"current run is {str(model_digest)!r}"
            )
            return report
    elif study.model_digest or model_digest:
        report.model_identity = "partial"
        if require_digest and not allow_model_mismatch:
            report.verdict = "model-identity"
            report.error = "one side carries a model digest and the other does not"
            return report
        if study.model and model:
            report.model_match = study.model == str(model)
            if report.model_match is False and not allow_model_mismatch:
                report.verdict = "model-mismatch"
                report.error = (
                    f"study was measured on model {study.model!r}, current run is {str(model)!r}"
                )
                return report
    elif study.model and model:
        report.model_identity = "name"
        report.model_match = study.model == str(model)
        if report.model_match is False and not allow_model_mismatch:
            report.verdict = "model-mismatch"
            report.error = (
                f"study was measured on model {study.model!r}, current run is {str(model)!r}"
            )
            return report
    recorded: dict[tuple[float, float], float] = {}
    for trial in study.trials:
        key = (round(float(trial.peak), 6), round(float(trial.width), 6))
        recorded.setdefault(key, float(trial.score))
    if not recorded:
        report.verdict = "empty"
        return report
    measured = 0
    for (peak, width), score in recorded.items():
        if limit and measured >= limit:
            report.skipped = len(recorded) - measured
            break
        try:
            replayed, _metrics = _normalise_evaluation(evaluate(peak, width))
        except Exception as error:  # noqa: BLE001 - a failed measurement is evidence
            report.error = f"{type(error).__name__}: {error}"
            report.verdict = "failed"
            break
        delta = replayed - score
        within = abs(delta) <= report.absolute_floor + report.tolerance * abs(score)
        report.trials.append(
            {
                "peak": peak,
                "width": width,
                "recorded": round(score, 9),
                "replayed": round(replayed, 9),
                "delta": round(delta, 9),
                "within": within,
            }
        )
        measured += 1
        if within:
            report.matched += 1
    report.total = measured
    if measured:
        deltas = [abs(float(row["delta"])) for row in report.trials]
        report.max_abs_delta = round(max(deltas), 9)
        report.mean_abs_delta = round(sum(deltas) / measured, 9)
    if measured >= 2:
        by_recorded = min(
            report.trials, key=lambda row: (row["recorded"], row["peak"], row["width"])
        )
        by_replayed = min(
            report.trials, key=lambda row: (row["replayed"], row["peak"], row["width"])
        )
        report.changed_best = (by_recorded["peak"], by_recorded["width"]) != (
            by_replayed["peak"],
            by_replayed["width"],
        )
    if report.verdict != "failed":
        if measured == 0:
            report.verdict = "empty"
        elif report.matched == measured:
            report.verdict = "match"
        else:
            report.verdict = "drift"
    return report


@dataclass
class ReplayComparison:
    """Whether two replays of one study tell the same story.

    Replaying with the run's own scorer is one check; replaying the same shapes
    with an independent scorer is the check OBLITERATUS-style evidence gates
    want. The two deltas are compared shape by shape: a spread inside the same
    floor-and-relative tolerance means both scorers moved the same way, and a
    spread outside it means the score table is scorer-dependent.
    """

    rows: list[dict[str, Any]] = field(default_factory=list)
    shared: int = 0
    agree: int = 0
    max_spread: float = 0.0
    mean_spread: float = 0.0
    max_level_spread: float = 0.0
    #: Median ratio of the two replays' levels, when both are non-zero. A
    #: diagnostic for scale conventions, not a correction.
    level_ratio: float | None = None
    #: Least-squares fit secondary = slope * primary + intercept over the shared
    #: replays. A diagnostic for scale conventions, not a correction.
    calibration_slope: float | None = None
    calibration_intercept: float | None = None
    #: Spearman correlation of the two replays' levels; ``rank`` mode decides
    #: on it. Robust to any monotone scale convention.
    rank_correlation: float | None = None
    rank_within: bool | None = None
    #: Exact two-sided permutation p-value for the rank correlation, when the
    #: sample is small enough to enumerate.
    rank_p_value: float | None = None
    rank_significant: bool | None = None
    #: ``exact`` for the permutation test, ``asymptotic`` for Fisher's z.
    rank_p_method: str | None = None
    tolerance: float = 0.05
    absolute_floor: float = 0.005
    primary_label: str = ""
    secondary_label: str = ""
    #: Which spread decides the verdict: ``delta`` compares how far each scorer
    #: moved from the recorded scores, ``level`` compares the replayed values
    #: themselves.
    mode: str = "delta"
    verdict: str = "empty"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe agreement record."""
        return {
            "verdict": self.verdict,
            "mode": self.mode,
            "shared": self.shared,
            "agree": self.agree,
            "max_spread": self.max_spread,
            "mean_spread": self.mean_spread,
            "max_level_spread": self.max_level_spread,
            "level_ratio": self.level_ratio,
            "calibration_slope": self.calibration_slope,
            "calibration_intercept": self.calibration_intercept,
            "rank_correlation": self.rank_correlation,
            "rank_within": self.rank_within,
            "rank_p_value": self.rank_p_value,
            "rank_significant": self.rank_significant,
            "rank_p_method": self.rank_p_method,
            "tolerance": self.tolerance,
            "absolute_floor": self.absolute_floor,
            "primary_label": self.primary_label,
            "secondary_label": self.secondary_label,
            "rows": [dict(row) for row in self.rows],
        }


def _ranks(values: Sequence[float]) -> list[float]:
    """Average ranks for ties, ascending."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        rank = (start + end) / 2.0 + 1.0
        for index in range(start, end + 1):
            ranks[order[index]] = rank
        start = end + 1
    return ranks


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Spearman rank correlation, or ``None`` with too few or constant values."""
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mean_x = sum(rx) / len(rx)
    mean_y = sum(ry) / len(ry)
    numerator = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry, strict=True))
    denominator = math.sqrt(sum((a - mean_x) ** 2 for a in rx) * sum((b - mean_y) ** 2 for b in ry))
    if denominator <= 1e-12:
        return None
    return numerator / denominator


def _normal_cdf(value: float) -> float:
    """Standard normal CDF via the error function."""
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _rank_p_value(
    xs: Sequence[float],
    ys: Sequence[float],
    limit: int = 7,
) -> float | None:
    """Two-sided p-value for Spearman: exact by permutation up to ``limit``.

    Above the limit, Fisher's z transform gives the asymptotic normal
    approximation, which is what makes a large replay report a p-value at all.
    """
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    observed = _spearman(xs, ys)
    if observed is None:
        return None
    if len(xs) > limit:
        clipped = max(min(observed, 0.999999), -0.999999)
        z_value = math.atanh(clipped) * math.sqrt(len(xs) - 3)
        return 2.0 * (1.0 - _normal_cdf(abs(z_value)))
    hits = 0
    total = 0
    for permutation in itertools.permutations(ys):
        rho = _spearman(xs, list(permutation))
        if rho is None:
            continue
        total += 1
        if abs(rho) >= abs(observed) - 1e-12:
            hits += 1
    return hits / total if total else None


def compare_replays(
    primary: ReplayReport,
    secondary: ReplayReport,
    *,
    tolerance: float = 0.05,
    absolute_floor: float = 0.005,
    mode: str = "delta",
) -> ReplayComparison:
    """Compare two replays of the same shapes, shape by shape.

    Args:
        primary: the replay measured with the run's own objective.
        secondary: the replay measured with an independent scorer.
        tolerance: relative tolerance on the spread.
        absolute_floor: absolute component of the tolerance.
        mode: ``delta`` decides the verdict from how far each scorer moved
            from the recorded scores; ``level`` decides it from the replayed
            values themselves; ``calibrated`` fits an affine map between the
            two replays and judges the residuals; ``rank`` judges the Spearman
            correlation of the levels, robust to any monotone scale. Movement
            is the honest test across scorers with different scale
            conventions; level is the honest test when both claim the same
            units; calibrated is the honest test when the relation is affine;
            rank is the honest test when the relation is monotone but not
            affine.

    Returns:
        A :class:`ReplayComparison` aligned on ``(peak, width)``. ``verdict``
        is ``agree`` when every shared shape's spread is inside tolerance,
        ``disagree`` when one is not, and ``empty`` when the replays share no
        shape. Both spreads are recorded whichever mode decides.

    Raises:
        ValueError: on a negative tolerance or floor, or an unknown mode.
    """
    if tolerance < 0.0 or absolute_floor < 0.0:
        raise ValueError("tolerance and absolute_floor must be non-negative")
    if mode not in ("delta", "level", "calibrated", "rank"):
        raise ValueError(f"mode must be one of delta, level, calibrated, rank (got {mode!r})")
    comparison = ReplayComparison(
        tolerance=float(tolerance),
        absolute_floor=float(absolute_floor),
        primary_label=primary.label,
        secondary_label=secondary.label,
        mode=mode,
    )
    index: dict[tuple[float, float], dict[str, Any]] = {}
    for row in secondary.trials:
        index[(round(float(row["peak"]), 6), round(float(row["width"]), 6))] = row
    spreads: list[float] = []
    level_spreads: list[float] = []
    for row in primary.trials:
        key = (round(float(row["peak"]), 6), round(float(row["width"]), 6))
        other = index.get(key)
        if other is None:
            continue
        delta_spread = abs(float(row["delta"]) - float(other["delta"]))
        level_spread = abs(float(row["replayed"]) - float(other["replayed"]))
        recorded_value = float(row["recorded"])
        primary_replayed = float(row["replayed"])
        secondary_replayed = float(other["replayed"])
        delta_limit = comparison.absolute_floor + comparison.tolerance * abs(recorded_value)
        level_limit = comparison.absolute_floor + comparison.tolerance * max(
            abs(primary_replayed), abs(secondary_replayed)
        )
        delta_within = delta_spread <= delta_limit
        level_within = level_spread <= level_limit
        spread = delta_spread if mode == "delta" else level_spread
        within = delta_within if mode == "delta" else level_within
        comparison.rows.append(
            {
                "peak": key[0],
                "width": key[1],
                "recorded": row["recorded"],
                "primary_replayed": primary_replayed,
                "secondary_replayed": secondary_replayed,
                "primary_delta": row["delta"],
                "secondary_delta": other["delta"],
                "delta_spread": round(delta_spread, 9),
                "level_spread": round(level_spread, 9),
                "delta_within": delta_within,
                "level_within": level_within,
                "spread": round(spread, 9),
                "within": within,
            }
        )
        spreads.append(spread)
        level_spreads.append(level_spread)
        if within:
            comparison.agree += 1
    comparison.shared = len(comparison.rows)
    ratios = [
        float(row["primary_replayed"]) / float(row["secondary_replayed"])
        for row in comparison.rows
        if float(row["secondary_replayed"]) != 0.0
    ]
    if ratios:
        comparison.level_ratio = round(statistics.median(ratios), 6)
    if len(comparison.rows) >= 2:
        xs = [float(row["primary_replayed"]) for row in comparison.rows]
        ys = [float(row["secondary_replayed"]) for row in comparison.rows]
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        denominator = sum((x - mean_x) ** 2 for x in xs)
        if denominator > 1e-12:
            slope = (
                sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / denominator
            )
            comparison.calibration_slope = round(slope, 6)
            comparison.calibration_intercept = round(mean_y - slope * mean_x, 6)
    if comparison.calibration_slope is not None and comparison.calibration_intercept is not None:
        slope = comparison.calibration_slope
        intercept = comparison.calibration_intercept
        residuals: list[float] = []
        for row in comparison.rows:
            predicted = slope * float(row["primary_replayed"]) + intercept
            residual = float(row["secondary_replayed"]) - predicted
            limit = comparison.absolute_floor + comparison.tolerance * max(
                abs(float(row["secondary_replayed"])), abs(predicted)
            )
            row["calibrated_residual"] = round(residual, 9)
            row["calibrated_within"] = abs(residual) <= limit
            residuals.append(abs(residual))
        if mode == "calibrated":
            comparison.agree = sum(1 for row in comparison.rows if row["calibrated_within"])
            comparison.max_spread = round(max(residuals), 9) if residuals else 0.0
            comparison.mean_spread = round(sum(residuals) / len(residuals), 9) if residuals else 0.0
    rank_xs = [float(row["primary_replayed"]) for row in comparison.rows]
    rank_ys = [float(row["secondary_replayed"]) for row in comparison.rows]
    correlation = _spearman(rank_xs, rank_ys)
    if correlation is not None:
        comparison.rank_correlation = round(correlation, 6)
        comparison.rank_within = correlation >= 1.0 - comparison.tolerance
    p_value = _rank_p_value(rank_xs, rank_ys)
    if p_value is not None:
        comparison.rank_p_value = round(p_value, 6)
        comparison.rank_significant = p_value <= 0.05
        comparison.rank_p_method = "exact" if len(rank_xs) <= 7 else "asymptotic"
    if comparison.shared and mode != "calibrated":
        comparison.max_spread = round(max(spreads), 9)
        comparison.mean_spread = round(sum(spreads) / comparison.shared, 9)
        comparison.max_level_spread = round(max(level_spreads), 9)
    if mode == "rank":
        if comparison.rank_within is None:
            comparison.verdict = "empty"
        else:
            comparison.verdict = "agree" if comparison.rank_within else "disagree"
    elif comparison.shared == 0 or (mode == "calibrated" and comparison.calibration_slope is None):
        comparison.verdict = "empty"
    elif comparison.agree == comparison.shared:
        comparison.verdict = "agree"
    else:
        comparison.verdict = "disagree"
    return comparison
