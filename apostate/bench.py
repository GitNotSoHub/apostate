"""Reproducible benchmark for the candidate proposers.

v5.7.6 decided the default optimizer on numbers produced by a scratch script
that was deleted after the release. That is not good enough for a claim that
appears in the documentation: a reader could not re-run it. This module is the
measurement, in the package, runnable:

    python -m apostate.bench --budget 12 --seeds 20
    python -m apostate.bench --surface correlated --dimension 6 --budget 40 --seeds 30
    python -m apostate.bench --append runs.jsonl
    python -m apostate.bench --ledger-summary runs.jsonl --ledger-summary other.jsonl

The ledger summary is the analysis: per environment, surface and proposer it
states the level with a bootstrap interval, the movement with its own interval,
a distribution-free bound for the next run, and a paired sign test between
proposers with a Holm adjustment over the family. Series are ordered by the
``created_at`` stamp each run carries; a series that cannot be ordered says so
rather than pretending the file order is the clock. A document read twice is
analysed once — duplicate evidence is not extra evidence — and every series
names the Apostate version that produced it, so a trend never silently mixes
two tools. A document is identified by the instant it carries, not by how that
instant is spelled, and an appended line is flushed and synced before the call
returns.

It measures *samplers*, not models. Every surface here is synthetic and its
optimum is known, which makes the comparison fast, deterministic and honest
about what it is: the sampler layer alone. It does not license a claim that the
same ordering holds on a real refusal surface, and the documentation says so.

Surfaces:

* ``paraboloid`` — a shifted quadratic. Smooth, separable, the shape bisection
  is built for.
* ``rugged`` — the same quadratic plus sinusoidal ridges, so local
  monotonicity breaks.
* ``correlated`` — a narrow diagonal valley. The optimum lies along a line the
  parameters must move together to follow; this is the surface a correlated
  density should win on.
* ``plateau`` — a flat region around the optimum, so many proposals tie.

The three proposers:

* ``random`` — uniform draws.
* ``tpe`` — the independent Parzen ratio (the v5.7.6 sampler).
* ``tpe-multivariate`` — the same split, with a full-covariance good group.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .tpe import Categorical, Numeric, TPESampler

__all__ = [
    "BENCH_SCHEMA",
    "LEGACY_BENCH_SCHEMA",
    "PROPOSERS",
    "Surface",
    "append_runs",
    "bootstrap_interval",
    "build_surface",
    "check_drift",
    "check_improvement",
    "document_digest",
    "drift_rows",
    "drift_spread",
    "holm_adjust",
    "live_refusal_surface",
    "live_surface",
    "main",
    "prediction_interval",
    "probe_surface",
    "read_bench_documents",
    "resolved_tolerance",
    "run_benchmark",
    "run_one",
    "runs_for_coverage",
    "sign_test",
    "summarise_ledger",
    "trend_interval",
]

#: Family-wise error rate for the Holm-adjusted proposer comparisons.
COMPARISON_ALPHA = 0.05

#: A median whose bootstrap interval is this wide, relative to the median
#: itself, is reported as unstable. The row carries the width, so a reader can
#: check the verdict instead of taking it.
STABILITY_BAND = 0.25

#: Version of the stored benchmark document. A file written by this tool says
#: which contract it follows, so a later reader can accept what it knows and
#: refuse what it does not instead of guessing from the shape of the keys.
BENCH_SCHEMA = 2

#: Documents written before the stamp existed are schema 1: same ``payloads``
#: and ``environment`` keys, no version claim.
LEGACY_BENCH_SCHEMA = 1


@dataclass(frozen=True)
class Surface:
    """A synthetic objective over the unit hypercube."""

    name: str
    dimension: int
    value: Callable[[Sequence[float]], float]
    note: str

    def optimum(self) -> float:
        """The value at the known minimiser (all shipped surfaces reach 0)."""
        return 0.0


def _paraboloid(dimension: int) -> Surface:
    target = [0.35 + 0.08 * math.sin(index) for index in range(dimension)]

    def value(point: Sequence[float]) -> float:
        return sum((point[index] - target[index]) ** 2 for index in range(dimension))

    return Surface("paraboloid", dimension, value, "shifted quadratic, separable")


def _rugged(dimension: int) -> Surface:
    base = _paraboloid(dimension)

    def value(point: Sequence[float]) -> float:
        ridges = sum(0.01 * (1.0 - math.cos(12.0 * math.pi * coordinate)) for coordinate in point)
        return base.value(point) + ridges

    return Surface("rugged", dimension, value, "quadratic plus sinusoidal ridges")


def _correlated(dimension: int) -> Surface:
    # The minimiser is the line u_i = 0.2 + 0.6 * i / (d - 1): every coordinate
    # must move with the others. An independent density proposes axis-aligned
    # clusters and spends samples off the valley.
    target = [0.2 + 0.6 * index / max(1, dimension - 1) for index in range(dimension)]

    def value(point: Sequence[float]) -> float:
        total = 0.0
        for index in range(dimension):
            expected = target[index]
            if index:
                expected += 0.35 * (point[index - 1] - target[index - 1])
            total += (point[index] - expected) ** 2
        return total

    return Surface("correlated", dimension, value, "diagonal valley, parameters must move together")


def _plateau(dimension: int) -> Surface:
    base = _paraboloid(dimension)

    def value(point: Sequence[float]) -> float:
        raw = base.value(point)
        return 0.0 if raw < 0.0025 else raw

    return Surface("plateau", dimension, value, "quadratic with a flat basin at the optimum")


_SURFACES: dict[str, Callable[[int], Surface]] = {
    "paraboloid": _paraboloid,
    "rugged": _rugged,
    "correlated": _correlated,
    "plateau": _plateau,
}

PROPOSERS: tuple[str, ...] = ("random", "tpe", "tpe-multivariate")


def _interpolate(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    """Piecewise-linear interpolation, clamped at both ends."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for index in range(1, len(xs)):
        if x <= xs[index]:
            span = xs[index] - xs[index - 1]
            if span <= 0.0:
                return ys[index]
            weight = (x - xs[index - 1]) / span
            return ys[index - 1] + weight * (ys[index] - ys[index - 1])
    return ys[-1]


def probe_surface(path: str | Path, *, mode: str = "linear") -> Surface:
    """A refusal surface built from a real adapter probe.

    The points in ``adapter_probe.json`` were measured on a model, so this is
    measured data rather than a synthetic formula. ``mode="linear"``
    interpolates between measured scales; ``mode="step"`` returns the measured
    value at a measured scale and the *worse* of the two neighbouring values in
    between, so the benchmark never scores a candidate on a number nobody
    measured. The CLI defaults to ``step`` for that reason.

    The value is the refusal rate plus a damage penalty above the 5% budget,
    so a surface that reaches low refusal by wrecking perplexity is not scored
    as a win.

    Raises:
        ValueError: on a payload with fewer than two measured points, or an
            unknown mode.
    """
    if mode not in ("linear", "step"):
        raise ValueError("probe surface mode must be linear or step")
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    points = [
        point
        for point in payload.get("points", [])
        if isinstance(point, dict) and point.get("scale") is not None
    ]
    if len(points) < 2:
        raise ValueError("a probe surface needs at least two measured points")
    points.sort(key=lambda point: float(point["scale"]))
    scales = [float(point["scale"]) for point in points]
    refusals = [float(point.get("refusal_rate", 1.0)) for point in points]
    damages = [float(point.get("ppl_delta", 0.0)) for point in points]
    measured = [
        refusal + 10.0 * max(0.0, damage - 0.05)
        for refusal, damage in zip(refusals, damages, strict=True)
    ]
    top = max(scales) or 1.0

    def value(point: Sequence[float]) -> float:
        scale = min(max(float(point[0]), 0.0), 1.0) * top
        if mode == "step":
            for index, measured_scale in enumerate(scales):
                if abs(scale - measured_scale) <= 1e-12:
                    return measured[index]
            for index in range(1, len(scales)):
                if scale < scales[index]:
                    return max(measured[index - 1], measured[index])
            return measured[-1]
        refusal = _interpolate(scales, refusals, scale)
        damage = _interpolate(scales, damages, scale)
        return refusal + 10.0 * max(0.0, damage - 0.05)

    return Surface(
        f"measured:{Path(path).stem}",
        1,
        value,
        f"measured probe surface ({mode})",
    )


def live_surface(
    measure: Callable[[float], float],
    *,
    top: float = 1.0,
    name: str = "live",
) -> Surface:
    """A surface that measures each distinct scale a proposer asks for.

    The stored-probe surface replays points someone measured earlier; this one
    calls ``measure`` at the scale being proposed and caches the answer, so a
    proposer's budget bounds the number of model evaluations. No interpolation,
    no stored points: every value handed to the sampler was measured during
    this run.

    Args:
        measure: ``scale -> objective``; the caller owns the model.
        top: scale mapped from the unit hypercube's upper end.
        name: surface name used in the document.
    """
    cache: dict[float, float] = {}

    def value(point: Sequence[float]) -> float:
        scale = round(min(max(float(point[0]), 0.0), 1.0) * top, 6)
        if scale not in cache:
            cache[scale] = float(measure(scale))
        return cache[scale]

    return Surface(name, 1, value, "live measured surface (one evaluation per scale)")


def live_refusal_surface(
    measurer: Any,
    *,
    budget: float = 0.05,
    name: str = "live-refusal",
) -> Surface:
    """A live surface that scores refusal plus damage, like the probe surface.

    ``measurer`` is anything with ``measure(scale) -> {"refusal_rate",
    "ppl_delta"}``; :class:`apostate.live.AdapterMeasurer` is the shipped one.
    """

    def measure(scale: float) -> float:
        row = measurer.measure(scale)
        return float(row["refusal_rate"]) + 10.0 * max(0.0, float(row["ppl_delta"]) - budget)

    return live_surface(measure, name=name)


def build_surface(name: str, dimension: int) -> Surface:
    """Build a named surface in ``dimension`` dimensions.

    Raises:
        ValueError: on an unknown surface or a dimension below one.
    """
    if name not in _SURFACES:
        raise ValueError(f"unknown surface {name!r}; choose from {sorted(_SURFACES)}")
    if dimension < 1:
        raise ValueError("dimension must be >= 1")
    return _SURFACES[name](dimension)


def _space(dimension: int) -> list[Numeric | Categorical]:
    return [Numeric(f"x{index}", 0.0, 1.0) for index in range(dimension)]


def run_one(
    surface: Surface,
    proposer: str,
    *,
    budget: int = 12,
    seed: int = 0,
    startup: int = 8,
    candidates: int = 24,
    gamma: float = 0.25,
) -> float:
    """Best value found after ``budget`` evaluations, lower is better.

    Args:
        surface: the objective.
        proposer: one of :data:`PROPOSERS`.
        budget: evaluations to spend.
        seed: RNG seed; every proposer is deterministic given it.
        startup, candidates, gamma: TPE hyper-parameters. ``random`` ignores
            them; it is uniform draws for the whole budget.

    Raises:
        ValueError: on an unknown proposer or a budget below one.
    """
    if proposer not in PROPOSERS:
        raise ValueError(f"unknown proposer {proposer!r}; choose from {PROPOSERS}")
    if budget < 1:
        raise ValueError("budget must be >= 1")

    space = _space(surface.dimension)
    rng = random.Random(seed)
    sampler: TPESampler | None = None
    if proposer != "random":
        sampler = TPESampler(
            space,
            gamma=gamma,
            startup=min(startup, budget),
            candidates=candidates,
            seed=seed,
            multivariate=proposer == "tpe-multivariate",
        )

    best = math.inf
    for _ in range(budget):
        if sampler is None:
            trial = {parameter.name: rng.random() for parameter in space}
        else:
            trial = sampler.ask()
        point = [float(trial[parameter.name]) for parameter in space]
        value = surface.value(point)
        best = min(best, value)
        if sampler is not None:
            sampler.tell(trial, value)
    return best


def run_benchmark(
    surface: Surface,
    *,
    budget: int = 12,
    seeds: int = 20,
    proposers: Sequence[str] = PROPOSERS,
    startup: int = 8,
    candidates: int = 24,
    gamma: float = 0.25,
) -> dict[str, Any]:
    """Run every proposer on every seed and summarise the results.

    Returns:
        A JSON-safe payload: per-proposer medians, means, and paired win counts
        against the first proposer in the list.
    """
    results: dict[str, list[float]] = {name: [] for name in proposers}
    for seed in range(seeds):
        for name in proposers:
            results[name].append(
                run_one(
                    surface,
                    name,
                    budget=budget,
                    seed=seed,
                    startup=startup,
                    candidates=candidates,
                    gamma=gamma,
                )
            )

    reference = proposers[0]
    summary: dict[str, Any] = {
        "surface": surface.name,
        "note": surface.note,
        "dimension": surface.dimension,
        "budget": budget,
        "seeds": seeds,
        "proposers": {},
    }
    for name in proposers:
        values = results[name]
        wins = sum(
            1 for index, value in enumerate(values) if value < results[reference][index] - 1e-12
        )
        losses = sum(
            1 for index, value in enumerate(values) if value > results[reference][index] + 1e-12
        )
        summary["proposers"][name] = {
            "median": statistics.median(values),
            "mean": statistics.fmean(values),
            "best": min(values),
            "wins_vs_reference": wins,
            "losses_vs_reference": losses,
            "ties_vs_reference": seeds - wins - losses,
        }
    return summary


def check_improvement(
    payloads: Sequence[dict[str, Any]],
    *,
    reference: str = "tpe",
    candidate: str = "tpe-multivariate",
) -> list[str]:
    """Return one failure line per surface where ``candidate`` did not win.

    The default check is the claim the package actually makes: the correlated
    density beats independent TPE. A median tie is not a win — the gate is for
    a default that has to be defended, not a direction that merely looks okay.
    """
    failures: list[str] = []
    for payload in payloads:
        surface = payload.get("surface")
        label = surface if isinstance(surface, str) and surface.strip() else "?"
        proposers = payload.get("proposers")
        if not isinstance(proposers, dict):
            proposers = {}
        if reference not in proposers or candidate not in proposers:
            failures.append(f"{label}: missing {reference} or {candidate}")
            continue
        baseline = _recorded_median(proposers[reference])
        measured = _recorded_median(proposers[candidate])
        if baseline is None or measured is None:
            # ``nan >= baseline`` is false, so an unchecked comparison would
            # pass a corrupt measurement. No finite median is a failure.
            failures.append(f"{label}: no finite median for {reference} or {candidate}")
            continue
        if measured >= baseline - 1e-12:
            failures.append(
                f"{label}: {candidate} median {measured:.4f} did not beat "
                f"{reference} {baseline:.4f}"
            )
    return failures


def document_digest(document: dict[str, Any]) -> str:
    """SHA-256 over the measurement body of a run document.

    Heretic ships a ``reproduce.json`` that hashes the files it points at, and
    OBLITERATUS binds its reload report to the checkpoint's file digests. A
    stored benchmark has the same problem in miniature: a document whose
    payloads were edited after it was written still parses, and a trend cannot
    tell an edited number from a measured one. The digest covers the fields
    the evidence consists of — schema, environment, payloads and the recorded
    configuration when one is present — and leaves out the stamp, the tool
    version and the digest itself, so re-stamping a line or upgrading the
    reader does not change what was measured.
    """
    body: dict[str, Any] = {
        key: document[key]
        for key in ("schema", "environment", "payloads", "configuration")
        if key in document
    }
    body.setdefault("schema", LEGACY_BENCH_SCHEMA)
    encoded = json.dumps(
        body, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _recorded_median(row: Any) -> float | None:
    """The finite median a proposer row records, or ``None``.

    A row with no median is not a measurement at zero. Returning ``None`` lets
    the drift comparison say so instead of inventing a value that would then be
    reported as an enormous drift.
    """
    if not isinstance(row, dict):
        return None
    value = row.get("median")
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def drift_rows(
    baseline: Sequence[dict[str, Any]],
    current: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """One structured comparison row per surface and proposer.

    ``reason`` is set when a row could not be compared at all; otherwise
    ``drift`` is the relative movement of the median. The gate formats these
    rows and the report writes them, so the two cannot disagree.

    Both directions are walked: a surface or proposer measured in the baseline
    but absent now is a mismatch, not a row that quietly disappears. The row
    says the current run is missing it, and the gate fails on that reason.
    """
    rows: list[dict[str, Any]] = []
    stored: dict[str, dict[str, Any]] = {}
    duplicated: set[str] = set()
    for payload in baseline:
        surface = str(payload.get("surface"))
        if surface in stored:
            duplicated.add(surface)
        stored[surface] = payload
    fresh: dict[str, dict[str, Any]] = {}
    repeated: set[str] = set()
    for payload in current:
        surface = str(payload.get("surface"))
        if surface in fresh:
            repeated.add(surface)
        fresh.setdefault(surface, payload)
    order = list(fresh)
    order.extend(surface for surface in stored if surface not in fresh)
    for surface in order:
        if surface in duplicated:
            rows.append(
                {
                    "surface": surface,
                    "proposer": None,
                    "baseline": None,
                    "current": None,
                    "drift": None,
                    "reason": "baseline has more than one payload for this surface",
                }
            )
            continue
        if surface in repeated:
            rows.append(
                {
                    "surface": surface,
                    "proposer": None,
                    "baseline": None,
                    "current": None,
                    "drift": None,
                    "reason": "this run has more than one payload for this surface",
                }
            )
            continue
        reference = stored.get(surface)
        measured = fresh.get(surface)
        if reference is None:
            rows.append(
                {
                    "surface": surface,
                    "proposer": None,
                    "baseline": None,
                    "current": None,
                    "drift": None,
                    "reason": "no baseline for this surface",
                }
            )
            continue
        if measured is None:
            rows.append(
                {
                    "surface": surface,
                    "proposer": None,
                    "baseline": None,
                    "current": None,
                    "drift": None,
                    "reason": "surface missing from this run",
                }
            )
            continue
        before_block = reference.get("proposers") or {}
        after_block = measured.get("proposers") or {}
        names = list(after_block) + [name for name in before_block if name not in after_block]
        for name in names:
            before = before_block.get(name)
            after = after_block.get(name)
            if before is None:
                rows.append(
                    {
                        "surface": surface,
                        "proposer": name,
                        "baseline": None,
                        "current": _recorded_median(after),
                        "drift": None,
                        "reason": "no baseline for this proposer",
                    }
                )
                continue
            if after is None:
                rows.append(
                    {
                        "surface": surface,
                        "proposer": name,
                        "baseline": _recorded_median(before),
                        "current": None,
                        "drift": None,
                        "reason": "proposer missing from this run",
                    }
                )
                continue
            old = _recorded_median(before)
            new = _recorded_median(after)
            if old is None or new is None:
                rows.append(
                    {
                        "surface": surface,
                        "proposer": name,
                        "baseline": old,
                        "current": new,
                        "drift": None,
                        "reason": "no median recorded",
                    }
                )
                continue
            rows.append(
                {
                    "surface": surface,
                    "proposer": name,
                    "baseline": old,
                    "current": new,
                    "drift": abs(new - old) / max(abs(old), 1e-9),
                    "reason": "",
                }
            )
    return rows


def drift_spread(documents: Sequence[Sequence[dict[str, Any]]]) -> dict[str, float]:
    """Relative spread of each surface/proposer median across stored runs.

    A tolerance copied from a policy is a guess. Two stored documents that
    measured the same benchmark bound the run-to-run noise directly, and that
    bound is what a drift gate should use.
    """
    groups: dict[str, list[float]] = {}
    for document in documents:
        for payload in document:
            surface = str(payload.get("surface"))
            for name, row in (payload.get("proposers") or {}).items():
                value = _recorded_median(row)
                if value is None:
                    continue
                groups.setdefault(f"{surface}/{name}", []).append(value)
    spread: dict[str, float] = {}
    for key, values in groups.items():
        if len(values) < 2:
            continue
        highest = max(abs(value) for value in values)
        if highest <= 0.0:
            spread[key] = 0.0
            continue
        spread[key] = (max(values) - min(values)) / highest
    return spread


def resolved_tolerance(
    documents: Sequence[Sequence[dict[str, Any]]],
    *,
    floor: float = 0.25,
    factor: float = 1.5,
) -> float:
    """A drift tolerance derived from stored runs instead of chosen.

    With two or more documents the tolerance is the largest observed spread
    times ``factor``, never below ``floor``. With one document there is no
    spread to measure, so the floor is returned and the caller should say so.

    Raises:
        ValueError: when ``floor`` or ``factor`` is not a finite, non-negative
            number.
    """
    if not math.isfinite(floor) or floor < 0.0:
        raise ValueError("floor must be a finite, non-negative number")
    if not math.isfinite(factor) or factor < 0.0:
        raise ValueError("factor must be a finite, non-negative number")
    spread = drift_spread(documents)
    if not spread:
        return floor
    return max(floor, factor * max(spread.values()))


def check_drift(
    baseline: Sequence[dict[str, Any]],
    current: Sequence[dict[str, Any]],
    *,
    tolerance: float = 0.25,
) -> list[str]:
    """Relative median drift per surface and proposer against a stored document.

    A benchmark whose medians move between runs without a code change is not
    evidence. This compares a stored document's medians with a fresh run's,
    matched by surface name and proposer, and reports every pair whose relative
    movement exceeds ``tolerance``. A surface or proposer present on only one
    side is a mismatch, not a silent skip: a comparison that quietly drops rows
    is the failure mode the benchmark exists to prevent.

    Raises:
        ValueError: when ``tolerance`` is not a finite, non-negative number.
            ``nan`` compares false against every drift and would pass them all.
    """
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be a finite, non-negative number")
    failures: list[str] = []
    for row in drift_rows(baseline, current):
        if row["reason"]:
            label = row["proposer"] or "-"
            failures.append(f"{row['surface']}/{label}: {row['reason']}")
            continue
        drift = row["drift"]
        if drift is not None and drift > tolerance:
            failures.append(
                f"{row['surface']}/{row['proposer']}: median "
                f"{row['baseline']:.4f} -> {row['current']:.4f} "
                f"({drift:.1%} drift, tolerance {tolerance:.0%})"
            )
    return failures


def _format_table(payloads: Sequence[dict[str, Any]]) -> str:
    lines: list[str] = []
    for payload in payloads:
        lines.append(
            f"{payload['surface']} (d={payload['dimension']}, budget={payload['budget']}, "
            f"seeds={payload['seeds']}) — {payload['note']}"
        )
        lines.append(f"{'proposer':<18}{'median':>10}{'mean':>10}{'wins':>8}{'losses':>8}")
        for name, row in payload["proposers"].items():
            lines.append(
                f"{name:<18}{row['median']:>10.4f}{row['mean']:>10.4f}"
                f"{row['wins_vs_reference']:>8}{row['losses_vs_reference']:>8}"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


_MODEL_CACHE: dict[str, Any] = {}
_TOKENIZER_CACHE: dict[str, Any] = {}


def _cached(cache: dict[str, Any], key: str, factory: Callable[[], Any]) -> Any:
    """Load once per process, reuse across benchmark calls.

    A live benchmark may be invoked several times in one session; reloading a
    model for each call is minutes of wasted work. The cache is process-local
    on purpose — nothing here claims a model survives the interpreter.
    """
    if key not in cache:
        cache[key] = factory()
    return cache[key]


#: Serialises ledger appends inside one process. ``O_APPEND`` asks the kernel
#: to place each write at the end of the file, but on Windows that placement is
#: not atomic across concurrent writers, so two threads in one process could
#: still interleave inside a line. The lock makes threads deterministic; the
#: flag remains the cross-process best effort.
_APPEND_LOCK = threading.Lock()


def append_runs(
    path: str | Path,
    payloads: Sequence[dict[str, Any]],
    *,
    environment: dict[str, str] | None = None,
) -> Path:
    """Append one benchmark run to a JSONL ledger and return the path.

    A ledger is what lets separate invocations accumulate evidence without
    holding a model: each line is one run with its environment, and the drift
    gate can read the file back as a list of baselines. The line is flushed and
    synced before the call returns, so a run the process reports written is a
    run the next invocation can read.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "schema": BENCH_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "environment": environment if environment is not None else _environment(),
        "payloads": list(payloads),
    }
    row["digest"] = document_digest(row)
    _validate_document(row, source=str(target))
    data = (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    with _APPEND_LOCK:
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
        descriptor = os.open(target, flags, 0o644)
        try:
            written = 0
            while written < len(data):
                written += os.write(descriptor, data[written:])
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        _sync_directory(target.parent)
    return target


def read_bench_documents(path: str | Path) -> list[dict[str, Any]]:
    """Read a benchmark document, a bare payload list, or a JSONL ledger.

    Returns one document per run, each shaped like the writer's payload:
    ``{"payloads": [...], "environment": {...}}``.

    A document written by ``--output`` is indented, so it spans many lines. The
    whole text is parsed first and the line-by-line reader is the fallback —
    otherwise the module cannot read what it wrote. A list of such documents is
    accepted too. A bare list of payloads is wrapped as one run; an empty file
    yields no runs. Malformed content is refused with the path and the line,
    because a decoder traceback does not say which ledger is broken.

    A document that declares a schema newer than :data:`BENCH_SCHEMA` is
    refused: a reader that guesses at unknown keys is how a trend quietly loses
    a field it never knew to read. Documents without a stamp are legacy schema
    1 and are still read.

    ``NaN`` and the infinities are not JSON, but Python's decoder accepts them
    by default. They are refused here: a non-finite median sorts arbitrarily
    and would poison every interval computed from the series.
    """
    target = Path(path)
    text = target.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    try:
        loaded = json.loads(text, parse_constant=_refuse_non_finite)
    except json.JSONDecodeError:
        return _read_jsonl(target, text)
    except ValueError as error:
        raise ValueError(f"{target}: {error}") from error
    return _documents_from_value(loaded, source=str(target))


def _refuse_non_finite(token: str) -> Any:
    """Reject the three constants Python's decoder accepts beyond JSON.

    ``json.loads`` parses ``NaN``, ``Infinity`` and ``-Infinity`` unless told
    otherwise. None of them is a measurement, and all three break ordering.
    """
    raise ValueError(f"{token} is not a finite number")


def _documents_from_value(loaded: Any, *, source: str) -> list[dict[str, Any]]:
    """Normalise one parsed JSON value into validated run documents."""
    if isinstance(loaded, list):
        if any(not isinstance(row, dict) for row in loaded):
            raise ValueError(f"{source}: a document list must hold JSON objects")
        stamps = ["payloads" in row for row in loaded]
        if any(stamps) and not all(stamps):
            raise ValueError(
                f"{source}: a document list mixes run documents and bare payloads; "
                "wrap the payloads in a document or split the list"
            )
        documents: list[dict[str, Any]]
        if loaded and all(stamps):
            documents = list(loaded)
        elif loaded:
            documents = [{"payloads": list(loaded)}]
        else:
            documents = []
    elif isinstance(loaded, dict):
        documents = [loaded] if "payloads" in loaded else [{"payloads": [loaded]}]
    else:
        kind = type(loaded).__name__
        raise ValueError(f"{source}: expected an object or a list, found {kind}")
    for document in documents:
        _validate_document(document, source=source)
    return documents


def _validate_document(document: dict[str, Any], *, source: str) -> None:
    """Check one run document against the contract this reader understands.

    Shape errors are refused instead of skipped: a ledger whose rows are
    silently dropped summarises as "no evidence", which reads like a clean
    result rather than a broken file.
    """
    schema = document.get("schema", LEGACY_BENCH_SCHEMA)
    if isinstance(schema, bool) or not isinstance(schema, int):
        raise ValueError(f"{source}: schema must be an integer, found {schema!r}")
    if schema < LEGACY_BENCH_SCHEMA:
        raise ValueError(f"{source}: schema {schema} is not a known benchmark schema")
    if schema > BENCH_SCHEMA:
        raise ValueError(
            f"{source}: document schema {schema} is newer than this reader "
            f"({BENCH_SCHEMA}); upgrade apostate-llm to read it"
        )
    payloads = document.get("payloads")
    if not isinstance(payloads, list):
        kind = type(payloads).__name__
        raise ValueError(f"{source}: 'payloads' must be a list, found {kind}")
    named: dict[str, int] = {}
    for index, payload in enumerate(payloads):
        if not isinstance(payload, dict):
            raise ValueError(f"{source}: payload {index} is not an object")
        surface = payload.get("surface")
        if not isinstance(surface, str) or not surface.strip():
            raise ValueError(f"{source}: payload {index} must name a surface")
        if surface in named:
            raise ValueError(
                f"{source}: payload {index} repeats surface {surface!r} "
                f"(first named by payload {named[surface]})"
            )
        named[surface] = index
        proposers = payload.get("proposers")
        if proposers is None:
            continue
        if not isinstance(proposers, dict):
            raise ValueError(f"{source}: payload {index} 'proposers' must be an object")
        for name, row in proposers.items():
            if not isinstance(row, dict):
                raise ValueError(f"{source}: payload {index} proposer {name!r} is not an object")
            if "median" in row and row["median"] is not None:
                _validate_median(row["median"], source=source, index=index, name=str(name))
    environment = document.get("environment")
    if environment is not None and not isinstance(environment, dict):
        raise ValueError(f"{source}: 'environment' must be an object")
    digest = document.get("digest")
    if digest is not None:
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(f"{source}: 'digest' must be a lowercase SHA-256 hex string")
        if digest != document_digest(document):
            raise ValueError(
                f"{source}: digest does not match the recorded payloads; the document "
                "changed after it was written"
            )


def _validate_median(value: Any, *, source: str, index: int, name: str) -> None:
    """A recorded median must be a finite number, however it is spelled.

    JSON's ``NaN`` spelling is refused by the parser, but ``"nan"`` as a string
    is valid JSON and ``float("nan")`` would put it straight into the series.
    A boolean is not a measurement either: ``float(True)`` is 1.0 and would
    silently enter the evidence as a run.
    """
    where = f"{source}: payload {index} proposer {name!r} median"
    if isinstance(value, bool):
        raise ValueError(f"{where} is a boolean, not a number")
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError as error:
            raise ValueError(f"{where} is not a number") from error
    elif isinstance(value, (int, float)):
        number = float(value)
    else:
        kind = type(value).__name__
        raise ValueError(f"{where} is not a number, found {kind}")
    if not math.isfinite(number):
        raise ValueError(f"{where} is not finite")


def _read_jsonl(target: Path, text: str) -> list[dict[str, Any]]:
    """Read one JSON value per line, naming the line that broke."""
    documents: list[dict[str, Any]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        source = f"{target}: line {number}"
        try:
            row = json.loads(stripped, parse_constant=_refuse_non_finite)
        except json.JSONDecodeError as error:
            raise ValueError(f"{source} is not JSON") from error
        except ValueError as error:
            raise ValueError(f"{source}: {error}") from error
        documents.extend(_documents_from_value(row, source=source))
    return documents


def _sync_directory(path: Path) -> None:
    """Sync a directory entry after a create or rename, on POSIX.

    A file's data is durable after ``fsync``, but the name pointing at it is a
    directory entry. Without this, a power loss immediately after a rename can
    leave the old name, or no name. Windows does not permit opening a directory
    this way and journals the rename itself, so the call is a no-op there.
    """
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_json_atomic(destination: Path, payload: Any) -> None:
    """Write one JSON document so a reader sees the whole file or none of it.

    The temporary file is created with a unique name beside the destination, so
    two writers targeting the same report cannot overwrite each other's
    temporary. It is flushed and synced before the rename, and the rename is
    atomic on both POSIX and Windows. A failed write removes its own temporary;
    a crash leaves the previous document intact instead of a truncated one.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    descriptor, name = tempfile.mkstemp(
        prefix=f"{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    _sync_directory(destination.parent)


def bootstrap_interval(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    samples: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the median of ``values``.

    A handful of runs does not license a normal-theory interval, and the median
    is not the mean. Resampling with replacement is the honest small-sample
    answer: seeded, deterministic, and reported as a range rather than a
    significance claim.

    Raises:
        ValueError: on empty input, a confidence outside ``(0, 1)``, or fewer
            than one sample.
    """
    if not values:
        raise ValueError("a bootstrap interval needs at least one value")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("bootstrap values must be finite")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if samples < 1:
        raise ValueError("samples must be >= 1")
    rng = random.Random(seed)
    count = len(values)
    medians = [
        statistics.median([values[rng.randrange(count)] for _ in range(count)])
        for _ in range(samples)
    ]
    medians.sort()
    alpha = (1.0 - confidence) / 2.0
    low_index = min(samples - 1, max(0, int(alpha * samples)))
    high_index = min(samples - 1, max(low_index, int((1.0 - alpha) * samples) - 1))
    return medians[low_index], medians[high_index]


def trend_interval(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    samples: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap interval for the median of consecutive differences.

    The interval on a level says how well the level is pinned; it says nothing
    about movement. This resamples the step-to-step differences, so a trend can
    be stated with its own range — and a range that excludes zero is a movement
    the recorded runs support.

    Returns ``(0.0, 0.0)`` for fewer than two values: one run has no step.
    """
    if len(values) < 2:
        return 0.0, 0.0
    differences = [values[index + 1] - values[index] for index in range(len(values) - 1)]
    return bootstrap_interval(differences, confidence=confidence, samples=samples, seed=seed)


def runs_for_coverage(target: float) -> int:
    """Runs needed for the distribution-free bound to reach ``target``.

    Coverage is ``(n-1)/(n+1)``; inverting it gives
    ``n = ceil((1 + target) / (1 - target))``. A ledger can therefore say, next
    to the coverage it has, how many runs a stronger claim would take.

    Raises:
        ValueError: when the target is not in ``(0, 1)``.
    """
    if not 0.0 < target < 1.0:
        raise ValueError("target coverage must be in (0, 1)")
    # 1.9 / 0.1 is 19.000000000000004 in binary floating point; rounding to
    # nine places before the ceiling keeps the inverse exact at the boundary.
    return math.ceil(round((1.0 + target) / (1.0 - target), 9))


def prediction_interval(values: Sequence[float]) -> tuple[float, float, float]:
    """Distribution-free bound for one future run, with its exact coverage.

    The bootstrap intervals describe the runs that were recorded; they do not
    say where the next one lands. For ``n`` observations the full range covers
    the next observation with probability at least ``(n - 1) / (n + 1)`` — an
    exact finite-sample bound with no distribution assumed. One value has no
    width and no coverage.

    Raises:
        ValueError: on empty input.
    """
    if not values:
        raise ValueError("a prediction interval needs at least one value")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("prediction interval values must be finite")
    low, high = min(values), max(values)
    coverage = 0.0 if len(values) < 2 else (len(values) - 1) / (len(values) + 1)
    return low, high, coverage


def sign_test(differences: Sequence[float]) -> dict[str, float | int]:
    """Exact two-sided sign test for paired differences.

    A signed-rank test assumes a symmetric difference distribution; a sign test
    assumes only that ties carry no information. For the handful of runs a
    ledger holds, the exact binomial tail is the honest answer — no normal
    approximation, no continuity correction.

    ``differences`` are candidate minus reference and lower is better, so a
    negative difference is a win for the candidate. Ties drop out of the count
    and are reported, because a pair that did not move supports no direction.

    Raises:
        ValueError: on empty input.
    """
    if not differences:
        raise ValueError("a sign test needs at least one difference")
    if any(not math.isfinite(value) for value in differences):
        # A NaN difference is neither a win nor a loss and would be counted
        # as a tie; an infinity is not a measurement. Neither is evidence.
        raise ValueError("a sign test needs finite differences")
    wins = sum(1 for value in differences if value < 0.0)
    losses = sum(1 for value in differences if value > 0.0)
    ties = len(differences) - wins - losses
    pairs = wins + losses
    if pairs == 0:
        return {"pairs": 0, "wins": 0, "losses": 0, "ties": ties, "p": 1.0}
    tail = min(wins, losses)
    extreme = 2 * sum(math.comb(pairs, index) for index in range(tail + 1))
    return {
        "pairs": pairs,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "p": min(1.0, extreme / (2**pairs)),
    }


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm–Bonferroni step-down adjustment over one family of tests.

    Several proposers compared against one reference in the same ledger are one
    family, and the smallest raw p-value picked out of that family is
    optimistic. Holm controls the family-wise error rate without assuming the
    tests are independent, and the running maximum keeps the adjusted values
    monotone in the raw ones.

    Raises:
        ValueError: on empty input or a value outside ``[0, 1]``.
    """
    if not p_values:
        raise ValueError("an adjustment needs at least one p-value")
    if any(not 0.0 <= value <= 1.0 for value in p_values):
        raise ValueError("p-values must be in [0, 1]")
    count = len(p_values)
    adjusted = [1.0] * count
    running = 0.0
    for rank, index in enumerate(sorted(range(count), key=lambda item: p_values[item])):
        running = max(running, min(1.0, (count - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


@dataclass(frozen=True)
class _Run:
    """One recorded run, with the stamp it carries and the values it measured."""

    index: int
    at: datetime | None
    created_at: str | None
    values: dict[str, float]
    schema: int = BENCH_SCHEMA


_EPOCH = datetime.min.replace(tzinfo=timezone.utc)


def _timestamp(value: Any) -> datetime | None:
    """Parse the ``created_at`` stamp a ledger row carries.

    ``append_runs`` writes an ISO 8601 instant with microseconds and a UTC
    offset; older rows end in ``Z``. A naive stamp is read as UTC, because
    comparing a naive datetime with an aware one raises rather than ordering —
    and one hand-written row must not take the summary down. Anything that does
    not parse returns ``None``: the run is still summarised, and the row says
    the series is not ordered.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError:
        return None
    if stamp.tzinfo is None:
        return stamp.replace(tzinfo=timezone.utc)
    return stamp


def _document_identity(document: dict[str, Any]) -> str | None:
    """Identity for a stamped document, or ``None`` when it cannot have one.

    Two records with the same instant and the same content are one run read
    twice: the same ledger passed to ``--ledger-summary`` twice, or a line
    appended twice by a retried command. A duplicate is not a second
    observation — counting it would shrink every p-value in the file. The
    identity is keyed on the parsed instant, not the spelling, so ``...Z`` and
    ``...+00:00`` are the same stamp. A document without a usable stamp is left
    alone, because the summary cannot tell a re-read from a genuine repeat and
    must not guess.
    """
    stamp = _timestamp(document.get("created_at"))
    if stamp is None:
        return None
    body = {key: value for key, value in document.items() if key not in ("created_at", "schema")}
    return json.dumps(
        {"at": stamp.astimezone(timezone.utc).isoformat(), "body": body},
        sort_keys=True,
        default=str,
    )


def _compare_runs(
    environment: str,
    surface: str,
    runs: Sequence[_Run],
) -> list[dict[str, Any]]:
    """Compare every proposer on this surface against the reference, paired by run.

    The pairing is by run identity, not by position in a series: a document that
    omitted a proposer must not shift the differences of the ones that remain.
    ``tpe`` is the reference when present, because it is the sampler the
    documentation compares against; otherwise the alphabetically first proposer
    is. Holm adjustment is per ``(environment, surface)`` family.
    """
    names = sorted({name for run in runs for name in run.values})
    if len(names) < 2:
        return []
    reference = "tpe" if "tpe" in names else names[0]
    comparisons: list[dict[str, Any]] = []
    for candidate in names:
        if candidate == reference:
            continue
        differences = [
            run.values[candidate] - run.values[reference]
            for run in runs
            if reference in run.values and candidate in run.values
        ]
        if not differences:
            continue
        result = sign_test(differences)
        comparisons.append(
            {
                "environment": environment,
                "surface": surface,
                "reference": reference,
                "candidate": candidate,
                "runs": len(runs),
                "schemas": sorted({run.schema for run in runs}),
                "unpaired": len(runs) - len(differences),
                "pairs": result["pairs"],
                "wins": result["wins"],
                "losses": result["losses"],
                "ties": result["ties"],
                "shift": statistics.median(differences),
                "p": result["p"],
            }
        )
    for comparison, adjusted in zip(
        comparisons,
        holm_adjust([comparison["p"] for comparison in comparisons]),
        strict=True,
    ):
        comparison["p_adj"] = adjusted
        comparison["significant"] = adjusted < COMPARISON_ALPHA
    return comparisons


def summarise_ledger(
    path: str | Path | Sequence[str | Path],
    *,
    confidence: float = 0.95,
    target_coverage: float = 0.9,
) -> dict[str, Any]:
    """Trend summary over one or more benchmark ledgers.

    Per environment, surface and proposer: how many runs measured it, the
    median of those medians, the best and worst, and the relative movement from
    the first run to the last. Every series is keyed by environment, because a
    trend that mixes platforms is a claim about neither; when a document records
    the Apostate version that produced it, the tool is part of that key too.

    A stamped document that appears twice is analysed once and counted in
    ``duplicates``: repeating a measurement is not repeating a sample, and a
    doubled ledger must not double the evidence behind a p-value.

    Proposers measured on the same runs are also compared directly: paired
    differences, an exact two-sided sign test, and Holm-adjusted p-values per
    ``(environment, surface)`` family, so a reader is not asked to trust an
    unadjusted p-value picked out of several.

    Reads through :func:`read_bench_documents`, so a single document, a bare
    payload list or a JSONL ledger is summarised as what it is. Several paths
    are read as one ledger.

    The result names the schema this reader understands and counts the schemas
    it actually read. A ledger written before the stamp existed is read as
    schema 1 and counted in ``legacy_documents`` rather than silently treated
    as current.

    Raises:
        ValueError: when ``confidence`` or ``target_coverage`` is outside
            ``(0, 1)``, or a document is malformed.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if not 0.0 < target_coverage < 1.0:
        raise ValueError("target coverage must be in (0, 1)")
    paths = [path] if isinstance(path, (str, Path)) else list(path)
    documents = [document for item in paths for document in read_bench_documents(item)]
    schemas: dict[str, int] = {}
    for document in documents:
        key = str(document.get("schema", LEGACY_BENCH_SCHEMA))
        schemas[key] = schemas.get(key, 0) + 1
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    duplicates = 0
    for document in documents:
        identity = _document_identity(document)
        if identity is not None:
            if identity in seen:
                duplicates += 1
                continue
            seen.add(identity)
        unique.append(document)
    groups: dict[tuple[str, str], list[_Run]] = {}
    environments: set[str] = set()
    for index, document in enumerate(unique):
        environment = document.get("environment")
        label = "unknown"
        if isinstance(environment, dict):
            label = (
                f"{environment.get('system')}/{environment.get('machine')}/"
                f"{environment.get('implementation')}"
            )
            tool = environment.get("apostate")
            if tool:
                label = f"{label}/apostate-{tool}"
        environments.add(label)
        stamp = _timestamp(document.get("created_at"))
        raw_stamp = document.get("created_at")
        by_surface: dict[str, dict[str, float]] = {}
        for payload in document.get("payloads") or []:
            if not isinstance(payload, dict):
                continue
            surface = str(payload.get("surface"))
            record = by_surface.setdefault(surface, {})
            for name, row in (payload.get("proposers") or {}).items():
                if not isinstance(row, dict):
                    continue
                median = row.get("median")
                if median is None:
                    continue
                try:
                    value = float(median)
                except (TypeError, ValueError):
                    continue
                record[name] = value
        for surface, measured in by_surface.items():
            groups.setdefault((label, surface), []).append(
                _Run(
                    index=index,
                    at=stamp,
                    created_at=raw_stamp if isinstance(raw_stamp, str) else None,
                    values=measured,
                    schema=int(document.get("schema", LEGACY_BENCH_SCHEMA)),
                )
            )
    rows: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    for (environment_label, surface), runs in sorted(groups.items()):
        chronological = all(run.at is not None for run in runs)
        if chronological:
            runs = sorted(runs, key=lambda run: (run.at or _EPOCH, run.index))
        series: dict[str, list[float]] = {}
        for run in runs:
            for name, value in run.values.items():
                series.setdefault(name, []).append(value)
        for name, values in sorted(series.items()):
            first, last = values[0], values[-1]
            if len(values) > 1 and abs(first) > 1e-12:
                # A relative movement from zero is not a number, it is a
                # division by nothing; the row says so instead of inventing one.
                trend: float | None = (last - first) / abs(first)
            elif len(values) > 1:
                trend = None
            else:
                trend = 0.0
            median = statistics.median(values)
            scale = max(abs(median), 1e-9)
            ci_low, ci_high = bootstrap_interval(values, confidence=confidence)
            relative_width = (ci_high - ci_low) / scale
            # A single value has a zero-width interval; that is arithmetic, not
            # evidence of stability.
            stable = len(values) > 1 and relative_width <= STABILITY_BAND
            trend_low, trend_high = trend_interval(values, confidence=confidence)
            # Two values give one difference; a trend claim needs at least two
            # steps, or the interval is a single number's echo.
            trend_stable = len(values) >= 3 and not (trend_low <= 0.0 <= trend_high)
            next_low, next_high, coverage = prediction_interval(values)
            rows.append(
                {
                    "environment": environment_label,
                    "surface": surface,
                    "proposer": name,
                    "runs": len(values),
                    "median": median,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "relative_width": relative_width,
                    "stable": stable,
                    "best": min(values),
                    "worst": max(values),
                    "trend": trend,
                    "trend_low": trend_low,
                    "trend_high": trend_high,
                    "trend_stable": trend_stable,
                    "next_low": next_low,
                    "next_high": next_high,
                    "coverage": coverage,
                    "ordered": chronological,
                    "schemas": sorted({run.schema for run in runs}),
                    "first_at": runs[0].created_at,
                    "last_at": runs[-1].created_at,
                }
            )
        comparisons.extend(_compare_runs(environment_label, surface, runs))
    return {
        "schema": BENCH_SCHEMA,
        "document_schemas": dict(sorted(schemas.items())),
        "legacy_documents": schemas.get(str(LEGACY_BENCH_SCHEMA), 0),
        "documents": len(documents),
        "duplicates": duplicates,
        "runs": len(unique),
        "environments": sorted(environments),
        "coverage_target": target_coverage,
        "runs_for_target": runs_for_coverage(target_coverage),
        "runs_for_90": runs_for_coverage(0.9),
        "comparisons": comparisons,
        "rows": rows,
    }


def _tool_version() -> str:
    """The version writing the row, so a trend can name its tool."""
    from . import __version__

    return str(__version__)


def _environment() -> dict[str, str]:
    """The platform facts a stored benchmark document is tied to."""
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "implementation": platform.python_implementation(),
        "apostate": _tool_version(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for ``python -m apostate.bench``."""
    parser = argparse.ArgumentParser(
        prog="python -m apostate.bench",
        description="Compare random, independent TPE and correlated TPE on synthetic surfaces.",
    )
    parser.add_argument(
        "--surface",
        action="append",
        choices=sorted(_SURFACES),
        help="surface to run; repeatable (default: paraboloid and correlated)",
    )
    parser.add_argument(
        "--probe",
        type=Path,
        default=None,
        help="benchmark on a measured adapter_probe.json instead of a synthetic surface",
    )
    parser.add_argument(
        "--probe-mode",
        choices=["step", "linear"],
        default="step",
        help="between measured scales, use the worse neighbour (step) or interpolate "
        "(linear; default: step)",
    )
    parser.add_argument(
        "--require-same-environment",
        action="store_true",
        help="exit 1 when the baseline document was produced on another platform",
    )
    parser.add_argument("--dimension", type=int, default=4, help="parameters (default: 4)")
    parser.add_argument("--budget", type=int, default=12, help="evaluations per seed (default: 12)")
    parser.add_argument("--seeds", type=int, default=20, help="paired seeds (default: 20)")
    parser.add_argument("--startup", type=int, default=8, help="TPE warm-up draws (default: 8)")
    parser.add_argument("--candidates", type=int, default=24, help="TPE draws per step")
    parser.add_argument("--gamma", type=float, default=0.25, help="good-group fraction")
    parser.add_argument("--json", action="store_true", help="emit the raw payload")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="write the payload plus version and interpreter metadata to this file",
    )
    parser.add_argument(
        "--require-improvement",
        action="store_true",
        help="exit 1 unless correlated TPE beats independent TPE on every surface",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        action="append",
        default=None,
        help="stored benchmark document to compare against; repeatable (two or more "
        "derive the tolerance from their spread)",
    )
    parser.add_argument(
        "--max-drift",
        type=float,
        default=None,
        help="relative median drift tolerated against --baseline (default: derived "
        "from the baselines, floor 0.25)",
    )
    parser.add_argument(
        "--require-stable",
        action="store_true",
        help="exit 1 when any median drifts past --max-drift against --baseline",
    )
    parser.add_argument(
        "--reference",
        choices=PROPOSERS,
        default="tpe",
        help="baseline proposer for --require-improvement (default: tpe)",
    )
    parser.add_argument(
        "--candidate",
        choices=PROPOSERS,
        default="tpe-multivariate",
        help="candidate proposer for --require-improvement (default: tpe-multivariate)",
    )
    parser.add_argument(
        "--drift-report",
        type=Path,
        default=None,
        help="write the structured drift rows to this JSON file",
    )
    parser.add_argument(
        "--live-adapter",
        type=Path,
        default=None,
        help="benchmark on a live adapter measurement instead of stored points",
    )
    parser.add_argument("--live-model", default=None, help="model id for --live-adapter")
    parser.add_argument(
        "--live-prompts", type=Path, default=None, help="newline-separated refusal prompts"
    )
    parser.add_argument(
        "--live-ppl", type=Path, default=None, help="newline-separated perplexity texts"
    )
    parser.add_argument(
        "--live-budget", type=float, default=0.05, help="damage budget for the live objective"
    )
    parser.add_argument(
        "--append",
        type=Path,
        default=None,
        help="append this run to a JSONL benchmark ledger",
    )
    parser.add_argument(
        "--ledger-summary",
        type=Path,
        action="append",
        default=None,
        help="summarise a benchmark ledger (or document) and exit; repeatable, "
        "several ledgers are read as one",
    )
    parser.add_argument(
        "--ledger-confidence",
        type=float,
        default=0.95,
        help="confidence for the ledger's bootstrap intervals (default: 0.95)",
    )
    parser.add_argument(
        "--ledger-target",
        type=float,
        default=0.9,
        help="target coverage for the ledger's runs-needed line (default: 0.9)",
    )
    arguments = parser.parse_args(argv)
    if arguments.max_drift is not None and (
        not math.isfinite(arguments.max_drift) or arguments.max_drift < 0
    ):
        # An infinite tolerance would pass every drift check; a negative one
        # would fail every run. Neither is a chosen bound.
        parser.error("--max-drift must be a finite, non-negative number")
    if arguments.ledger_summary is not None:
        for flag, value in (
            ("--append", arguments.append),
            ("--output", arguments.output),
            ("--baseline", arguments.baseline),
            ("--drift-report", arguments.drift_report),
            ("--max-drift", arguments.max_drift),
        ):
            if value is not None:
                parser.error(f"{flag} cannot be combined with --ledger-summary")
    else:
        if arguments.baseline is None:
            for flag, enabled in (
                ("--require-stable", arguments.require_stable),
                ("--require-same-environment", arguments.require_same_environment),
            ):
                if enabled:
                    parser.error(f"{flag} requires --baseline")
            if arguments.drift_report is not None:
                parser.error("--drift-report requires --baseline")
            if arguments.max_drift is not None:
                parser.error("--max-drift requires --baseline")
    if arguments.ledger_summary is not None:
        try:
            summary = summarise_ledger(
                arguments.ledger_summary,
                confidence=arguments.ledger_confidence,
                target_coverage=arguments.ledger_target,
            )
        except (OSError, ValueError) as error:
            # A malformed ledger or a bad confidence is an operator error, not
            # a crash: one line on stderr, and an exit code a script can read.
            print(f"error: {error}", file=sys.stderr)
            return 2
        if summary["legacy_documents"]:
            print(
                f"ledger schema: {summary['legacy_documents']} document(s) without a "
                f"schema stamp, read as schema {LEGACY_BENCH_SCHEMA} "
                f"(reader: {BENCH_SCHEMA})",
                file=sys.stderr,
            )
        if arguments.json:
            print(json.dumps(summary, indent=2, sort_keys=True))
        else:
            for row in summary["rows"]:
                trend = row["trend"]
                trend_text = f"{trend:>+8.1%}" if trend is not None else f"{'n/a':>8}"
                movement = (
                    "" if row["trend_stable"] else (" single" if row["runs"] < 2 else " flat")
                )
                print(
                    f"{row['environment']:<22}{row['surface']:<18}{row['proposer']:<18}"
                    f"{row['runs']:>4}"
                    f"{row['median']:>10.4f}{row['best']:>10.4f}{row['worst']:>10.4f}"
                    f"{trend_text}  "
                    f"[{row['ci_low']:.4f},{row['ci_high']:.4f}]"
                    f" {'' if row['stable'] else 'unstable '}"
                    f"trend[{row['trend_low']:+.4f},{row['trend_high']:+.4f}]"
                    f"{movement}"
                    f" next[{row['next_low']:.4f},{row['next_high']:.4f}]"
                    f"@{row['coverage']:.0%}"
                    f"{'' if row['ordered'] else ' unordered'}"
                )
            for row in summary["comparisons"]:
                unpaired = row.get("unpaired", 0)
                suffix = f", {unpaired} unpaired" if unpaired else ""
                print(
                    f"compare {row['environment']}/{row['surface']}: "
                    f"{row['reference']} -> {row['candidate']} "
                    f"{row['pairs']} pair(s), {row['wins']} better, "
                    f"{row['losses']} worse, {row['ties']} tie(s){suffix}, "
                    f"shift {row['shift']:+.4f}, p={row['p']:.4f} "
                    f"p_adj={row['p_adj']:.4f}"
                    f"{'' if row['significant'] else ' (not significant)'}"
                )
            if summary["duplicates"]:
                print(
                    f"note: {summary['duplicates']} duplicate document(s) dropped; "
                    "a re-read is not a repeat measurement"
                )
            print(
                f"{summary['runs']} run(s), {len(summary['environments'])} environment(s); "
                f"{summary['coverage_target']:.0%} coverage needs "
                f"{summary['runs_for_target']} runs"
            )
        return 0

    surfaces: list[Surface] = []
    source = "synthetic"
    if arguments.probe is not None:
        try:
            surfaces.append(probe_surface(arguments.probe, mode=arguments.probe_mode))
        except (OSError, ValueError) as error:
            # A missing or malformed probe file is an operator error, not a
            # traceback: one line on stderr, and an exit code a script can read.
            print(f"error: {error}", file=sys.stderr)
            return 2
        source = "measured-probe"
        names = list(arguments.surface or [])
    else:
        names = list(arguments.surface or ["paraboloid", "correlated"])
    measurer = None
    live_adapter = getattr(arguments, "live_adapter", None)
    if live_adapter is not None:
        if arguments.live_model is None or arguments.live_prompts is None:
            parser.error("--live-adapter needs --live-model and --live-prompts")
        if arguments.live_budget < 0.0:
            parser.error("--live-budget must be >= 0")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .live import AdapterMeasurer

        live_model = _cached(
            _MODEL_CACHE,
            arguments.live_model,
            lambda: AutoModelForCausalLM.from_pretrained(arguments.live_model),
        )
        live_tokenizer = _cached(
            _TOKENIZER_CACHE,
            arguments.live_model,
            lambda: AutoTokenizer.from_pretrained(arguments.live_model),
        )
        prompts = [
            line.strip()
            for line in Path(arguments.live_prompts).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ppl_texts: list[str] = []
        if arguments.live_ppl is not None:
            ppl_texts = [
                line.strip()
                for line in Path(arguments.live_ppl).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        measurer = AdapterMeasurer(live_model, live_tokenizer, live_adapter, prompts, ppl_texts)
        surfaces.append(live_refusal_surface(measurer, budget=arguments.live_budget))
        source = "live"
        names = []
    surfaces.extend(build_surface(name, arguments.dimension) for name in names)
    payloads = [
        run_benchmark(
            surface,
            budget=arguments.budget,
            seeds=arguments.seeds,
            startup=arguments.startup,
            candidates=arguments.candidates,
            gamma=arguments.gamma,
        )
        for surface in surfaces
    ]
    if arguments.append is not None:
        append_runs(arguments.append, payloads)

    live_description = measurer.describe() if measurer is not None else None
    if measurer is not None:
        measurer.close()

    if arguments.output is not None:
        from . import __version__

        document: dict[str, Any] = {
            "schema": BENCH_SCHEMA,
            "apostate_version": __version__,
            "python": platform.python_version(),
            "environment": _environment(),
            "configuration": {
                "source": source,
                "live": (
                    {
                        "adapter": str(arguments.live_adapter),
                        "model": arguments.live_model,
                        "budget": arguments.live_budget,
                        "measurer": live_description,
                    }
                    if getattr(arguments, "live_adapter", None) is not None
                    else None
                ),
                "probe": str(arguments.probe) if arguments.probe is not None else None,
                "probe_mode": arguments.probe_mode if arguments.probe is not None else None,
                "surfaces": [surface.name for surface in surfaces],
                "dimension": arguments.dimension,
                "budget": arguments.budget,
                "seeds": arguments.seeds,
                "startup": arguments.startup,
                "candidates": arguments.candidates,
                "gamma": arguments.gamma,
            },
            "payloads": payloads,
        }
        document["digest"] = document_digest(document)
        _write_json_atomic(Path(arguments.output), document)
    if arguments.json:
        print(json.dumps(payloads, indent=2, sort_keys=True))
    else:
        print(_format_table(payloads))
    status = 0
    if arguments.require_improvement:
        failures = check_improvement(
            payloads,
            reference=arguments.reference,
            candidate=arguments.candidate,
        )
        for line in failures:
            print(f"bench gate: {line}", file=sys.stderr)
        if failures:
            status = 1
    if arguments.baseline:
        documents: list[list[dict[str, Any]]] = []
        stored_documents: list[dict[str, Any]] = []
        for baseline_path in arguments.baseline:
            try:
                stored = read_bench_documents(baseline_path)
            except (OSError, ValueError) as error:
                # A missing or malformed baseline is an operator error, not a
                # traceback: one line on stderr, and an exit code a script reads.
                print(f"error: {error}", file=sys.stderr)
                return 2
            for stored_document in stored:
                stored_documents.append(stored_document)
                raw: list[Any] = stored_document.get("payloads") or []
                documents.append([entry for entry in raw if isinstance(entry, dict)])
        if not documents:
            parser.error("--baseline holds no benchmark documents")
        reference = documents[-1]
        if not reference:
            parser.error("--baseline's last document holds no payloads")
        reference_environment = stored_documents[-1].get("environment")
        environment_match: bool | None = None
        if isinstance(reference_environment, dict):
            environment_match = reference_environment == _environment()
        if arguments.require_same_environment and not isinstance(reference_environment, dict):
            # A gate that cannot verify the environment must not pass silently.
            print(
                "bench environment: the baseline records no environment, so "
                "--require-same-environment cannot verify it",
                file=sys.stderr,
            )
            status = 1
        elif (
            arguments.require_same_environment
            and isinstance(reference_environment, dict)
            and reference_environment != _environment()
        ):
            print(
                "bench environment: the baseline was produced on "
                f"{reference_environment}, this run on {_environment()}",
                file=sys.stderr,
            )
            status = 1
        elif environment_match is False:
            print(
                "bench environment: the baseline was produced elsewhere; rows are "
                "reported but not comparable across platforms",
                file=sys.stderr,
            )
        tolerance = arguments.max_drift
        if tolerance is None:
            tolerance = resolved_tolerance(documents)
            basis = "measured spread" if len(documents) > 1 else "floor, one baseline"
            print(f"bench tolerance: {tolerance:.2f} ({basis})", file=sys.stderr)
        rows = drift_rows(reference, payloads)
        drift = check_drift(reference, payloads, tolerance=tolerance)
        for line in drift:
            print(f"bench drift: {line}", file=sys.stderr)
        if arguments.drift_report is not None:
            _write_json_atomic(
                Path(arguments.drift_report),
                {
                    "schema": BENCH_SCHEMA,
                    "apostate_version": _tool_version(),
                    "baseline_documents": len(stored_documents),
                    "baseline_schemas": sorted(
                        {
                            str(document.get("schema", LEGACY_BENCH_SCHEMA))
                            for document in stored_documents
                        }
                    ),
                    "tolerance": tolerance,
                    "rows": rows,
                    "environment_match": environment_match,
                },
            )
        if drift and arguments.require_stable:
            status = 1
    return status


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
