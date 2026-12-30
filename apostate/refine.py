"""Band refinement of per-layer coefficients ("tuning after measuring").

Heretic searches a per-layer ablation weight kernel with a TPE optimizer;
OBLITERATUS optimizes a parametric bell-curve kernel over depth. Both answers
are the same observation: a single global coefficient edits every layer at one
strength, and that is never exactly right.

Apostate keeps its no-optimizer, deterministic posture and refines by
coordinate descent instead: the kept layers are split into a few contiguous
depth bands, each band's multiplier is swept over a fixed grid, and the best
strictly-improving value is kept. The budget is a hard evaluation count, and
the trace records every trial, so the result is reproducible from the report.

Lower scores are better; the caller supplies the scorer (the search objective)
so refinement ranks candidates exactly the way the search did.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

_BAND_NAMES = ("early", "mid", "late", "final", "tail")


@dataclass(frozen=True)
class Band:
    """A contiguous depth band of layer indices."""

    name: str
    layers: tuple[int, ...]

    @property
    def size(self) -> int:
        return len(self.layers)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "layers": list(self.layers), "size": self.size}


@dataclass(frozen=True)
class RefineStep:
    """One evaluated band/multiplier pair."""

    band: str
    multiplier: float
    score: float
    improved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "band": self.band,
            "multiplier": self.multiplier,
            "score": round(self.score, 8),
            "improved": self.improved,
        }


@dataclass
class RefineResult:
    """The schedule refinement settled on, with its evidence."""

    schedule: dict[int, float]
    bands: list[Band]
    trace: list[RefineStep]
    baseline_score: float
    best_score: float
    evaluations: int
    improved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "schedule": {str(layer): value for layer, value in sorted(self.schedule.items())},
            "bands": [band.to_dict() for band in self.bands],
            "trace": [step.to_dict() for step in self.trace],
            "baseline_score": round(self.baseline_score, 8),
            "best_score": round(self.best_score, 8),
            "evaluations": self.evaluations,
            "improved": self.improved,
        }


def band_layers(layers: Iterable[int], bands: int = 4) -> list[Band]:
    """Split sorted layer indices into balanced contiguous depth bands.

    Args:
        layers: layer indices to split; duplicates are collapsed.
        bands: number of bands to produce (at least 1).

    Returns:
        Bands in depth order. If fewer layers than bands are supplied, each
        layer becomes its own band.

    Raises:
        ValueError: if ``bands`` is below 1 or no layers are supplied.
    """
    if bands < 1:
        raise ValueError("bands must be >= 1")
    ordered = sorted({int(layer) for layer in layers})
    if not ordered:
        raise ValueError("no layers to band")
    count = min(bands, len(ordered))
    base, extra = divmod(len(ordered), count)
    result: list[Band] = []
    start = 0
    for index in range(count):
        size = base + (1 if index < extra else 0)
        chunk = tuple(ordered[start : start + size])
        start += size
        name = _BAND_NAMES[index] if count <= len(_BAND_NAMES) else f"band-{index + 1}"
        result.append(Band(name=name, layers=chunk))
    return result


def refine_schedule(
    layers: Iterable[int],
    evaluate: Callable[[dict[int, float]], float],
    *,
    baseline_score: float,
    bands: int = 4,
    grid: Sequence[float] = (0.5, 0.75, 1.25, 1.5),
    budget: int = 8,
    tolerance: float = 0.01,
) -> RefineResult:
    """Coordinate-descent refinement of per-layer multipliers.

    Each band's multiplier starts at 1.0. Bands are swept in depth order; for
    every grid value the full trial schedule is handed to ``evaluate`` and the
    value is kept only when it improves the best score by more than
    ``tolerance``. The grid is sorted, ``1.0`` is skipped (it is the baseline),
    and a strict improvement is required, so the result is deterministic.

    Args:
        layers: model block indices in the ablation set. Schedule keys are
            these block indices; the caller translates to basis rows.
        evaluate: ``schedule -> score``, lower is better. The schedule maps
            every band member to its trial multiplier; bands not yet refined
            stay at 1.0.
        baseline_score: the score of the unrefined schedule.
        bands: depth bands to sweep.
        grid: multiplier candidates; sorted ascending before use.
        budget: maximum number of evaluations.
        tolerance: minimum improvement to accept a candidate.

    Returns:
        A :class:`RefineResult`; ``schedule`` holds only multipliers that
        differ from 1.0.

    Raises:
        ValueError: on a negative budget, empty grid, or non-positive grid value.
    """
    if budget < 0:
        raise ValueError("budget must be >= 0")
    candidates = sorted(float(value) for value in grid)
    if not candidates:
        raise ValueError("grid must not be empty")
    if any(value <= 0.0 for value in candidates):
        raise ValueError("grid values must be positive")

    grouped = band_layers(layers, bands)
    current: dict[int, float] = {}
    best = float(baseline_score)
    evaluations = 0
    trace: list[RefineStep] = []

    for band in grouped:
        band_best = 1.0
        band_best_score = best
        for multiplier in candidates:
            if abs(multiplier - 1.0) < 1e-12:
                continue
            if evaluations >= budget:
                break
            trial = dict(current)
            for layer in band.layers:
                trial[layer] = multiplier
            score = float(evaluate(trial))
            evaluations += 1
            improved = score < band_best_score - tolerance
            trace.append(
                RefineStep(
                    band=band.name,
                    multiplier=multiplier,
                    score=score,
                    improved=improved,
                )
            )
            if improved:
                band_best = multiplier
                band_best_score = score
        if band_best != 1.0:
            best = band_best_score
            for layer in band.layers:
                current[layer] = band_best
        if evaluations >= budget:
            break

    schedule = {layer: value for layer, value in current.items() if abs(value - 1.0) > 1e-12}
    return RefineResult(
        schedule=schedule,
        bands=grouped,
        trace=trace,
        baseline_score=float(baseline_score),
        best_score=best,
        evaluations=evaluations,
        improved=best < float(baseline_score) - tolerance,
    )


def summarise_refine(result: RefineResult) -> dict[str, Any]:
    """Compact report block: bands, winning multipliers, score movement."""
    return {
        "bands": [
            {
                "name": band.name,
                "layers": list(band.layers),
                "multiplier": result.schedule.get(band.layers[0], 1.0),
            }
            for band in result.bands
        ],
        "schedule": {str(layer): value for layer, value in sorted(result.schedule.items())},
        "baseline_score": round(result.baseline_score, 8),
        "best_score": round(result.best_score, 8),
        "evaluations": result.evaluations,
        "improved": result.improved,
    }


__all__ = [
    "Band",
    "RefineResult",
    "RefineStep",
    "band_layers",
    "refine_schedule",
    "summarise_refine",
]
