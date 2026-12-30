"""Per-layer diagnostics for a finished run.

OBLITERATUS ships an analysis suite: the run is not just an edit, it is a set
of measurements about where the edit landed. Apostate already records most of
them in different files — the basis, the winnow plan, the ablation report, the
verification — but a reader has to open four JSONs and join them by layer.
This module joins them once, deterministically, and writes the table:

* ``layer`` — the block index;
* ``kept`` — whether the winnow left the layer in the ablation set;
* ``separability`` / ``stability`` — the measured contrast and its bootstrap
  agreement, when the run measured them;
* ``weight_mass`` — the basis weight the projection actually applied;
* ``kernel`` — the per-layer coefficient multiplier the kernel assigned;
* ``mean_relative_delta`` — the measured weight change from the ablation
  report, when the run recorded one.

The analysis is evidence, not a decision. It never changes the edit; it makes
the edit readable. A missing input is recorded as ``None`` rather than
invented, so a run that did not winnow still has a complete table.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .kernels import kernel_weight

__all__ = [
    "analysis_hotspots",
    "analysis_summary",
    "analysis_trend",
    "build_analysis",
    "compare_analysis",
    "layer_rows",
]


def _weight_mass(weights: Any) -> list[float]:
    """Per-layer L1 mass of a ``(layers, components, hidden)`` weight tensor."""
    try:
        return [float(row.abs().sum()) for row in weights]
    except (AttributeError, TypeError):
        return []


def _scalar(value: Any) -> float | None:
    """Read a per-layer number that may be a scalar or a component vector.

    ``explained_variance`` is stored per component, so a layer's row can be a
    short vector. The table wants one number per layer, so a multi-element
    value is summed — the variance that layer's selected components carry.
    """
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    try:
        return float(value.sum())
    except (AttributeError, TypeError, ValueError):
        return None


def layer_rows(
    *,
    n_layers: int,
    weights: Any = None,
    explained_variance: Any = None,
    stability: Any = None,
    winnow: dict[str, Any] | None = None,
    kernel: dict[str, Any] | None = None,
    deltas: dict[int, float] | None = None,
    layer_start: int = 0,
    layer_end: int | None = None,
) -> list[dict[str, Any]]:
    """Join the per-layer evidence into one row per layer.

    Args:
        n_layers: number of rows to emit.
        weights: per-layer basis weights, or ``None``.
        explained_variance: per-layer explained-variance ratios, or ``None``.
        stability: per-layer bootstrap agreement, or ``None``.
        winnow: the ``winnow`` report block, or ``None``.
        kernel: ``{"name", "peak", "width", "start", "end"}`` or ``None``.
        deltas: mean relative delta per layer from the ablation report.
        layer_start: first layer the ablation covered.
        layer_end: one past the last layer the ablation covered.

    Returns:
        One JSON-safe row per layer, in layer order.
    """
    masses = _weight_mass(weights)
    measures: dict[int, dict[str, Any]] = {}
    if isinstance(winnow, dict):
        for measure in winnow.get("measures") or []:
            if isinstance(measure, dict) and isinstance(measure.get("layer"), int):
                measures[int(measure["layer"])] = measure
    kept = set(winnow.get("kept") or []) if isinstance(winnow, dict) else set()
    pruned = set(winnow.get("pruned") or []) if isinstance(winnow, dict) else set()
    end = n_layers if layer_end is None else layer_end
    span = max(1, end - layer_start)
    kernel = kernel or {}
    name = str(kernel.get("name", "flat"))
    peak = float(kernel.get("peak", 0.5))
    width = float(kernel.get("width", 0.5))

    rows: list[dict[str, Any]] = []
    for layer in range(n_layers):
        measure = measures.get(layer, {})
        if layer in kept:
            kept_flag: bool | None = True
        elif layer in pruned:
            kept_flag = False
        else:
            kept_flag = None
        position = (layer - layer_start + 0.5) / span
        rows.append(
            {
                "layer": layer,
                "kept": kept_flag,
                "separability": measure.get("separability"),
                "separation": measure.get("separation"),
                "signal": measure.get("signal"),
                "stability": (
                    _scalar(stability[layer])
                    if stability is not None and layer < len(stability)
                    else measure.get("stability")
                ),
                "explained_variance": (
                    _scalar(explained_variance[layer])
                    if explained_variance is not None and layer < len(explained_variance)
                    else None
                ),
                "weight_mass": masses[layer] if layer < len(masses) else None,
                "kernel": (
                    round(
                        kernel_weight(position, kernel=name, peak=peak, width=width),
                        6,
                    )
                    if layer_start <= layer < end
                    else 0.0
                ),
                "mean_relative_delta": (deltas or {}).get(layer),
            }
        )
    return rows


def analysis_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compact roll-up of the per-layer table.

    Returns:
        ``{"layers", "kept", "pruned", "unmeasured", "mean_stability",
        "mean_separability", "max_delta_layer", "kernel_mass"}``.
    """
    separabilities = [
        float(row["separability"]) for row in rows if row.get("separability") is not None
    ]
    stabilities = [float(row["stability"]) for row in rows if row.get("stability") is not None]
    deltas = [
        (row["layer"], float(row["mean_relative_delta"]))
        for row in rows
        if row.get("mean_relative_delta") is not None
    ]
    return {
        "layers": len(rows),
        "kept": sum(1 for row in rows if row.get("kept") is True),
        "pruned": sum(1 for row in rows if row.get("kept") is False),
        "unmeasured": sum(1 for row in rows if row.get("separability") is None),
        "mean_stability": round(sum(stabilities) / len(stabilities), 6) if stabilities else None,
        "mean_separability": (
            round(sum(separabilities) / len(separabilities), 6) if separabilities else None
        ),
        "max_delta_layer": max(deltas, key=lambda item: item[1])[0] if deltas else None,
        "kernel_mass": round(sum(float(row["kernel"]) for row in rows), 6),
    }


def build_analysis(
    *,
    n_layers: int,
    weights: Any = None,
    explained_variance: Any = None,
    stability: Any = None,
    winnow: dict[str, Any] | None = None,
    kernel: dict[str, Any] | None = None,
    deltas: dict[int, float] | None = None,
    layer_start: int = 0,
    layer_end: int | None = None,
) -> dict[str, Any]:
    """Build the ``analysis.json`` payload: the per-layer table and its roll-up."""
    rows = layer_rows(
        n_layers=n_layers,
        weights=weights,
        explained_variance=explained_variance,
        stability=stability,
        winnow=winnow,
        kernel=kernel,
        deltas=deltas,
        layer_start=layer_start,
        layer_end=layer_end,
    )
    return {
        "rows": rows,
        "summary": analysis_summary(rows),
        "span": {
            "start": int(layer_start),
            "end": int(layer_end if layer_end is not None else n_layers),
        },
    }


def analysis_hotspots(rows: list[dict[str, Any]], *, top: int = 5) -> list[dict[str, Any]]:
    """Rank the layers the edit concentrated in.

    A layer is a hotspot when it both separates the classes and carries weight
    mass — either alone is a false positive (a separable layer that was pruned,
    or an edited layer with no measured contrast). The score is
    ``separability * weight_mass``; rows missing either input are skipped
    rather than scored as zero, so the ranking never invents evidence.

    Args:
        rows: per-layer rows from :func:`layer_rows`.
        top: how many rows to return; ``0`` returns all ranked rows.

    Returns:
        Rows with an added ``hotspot`` score, highest first, tie-broken by
        layer index.
    """
    scored: list[dict[str, Any]] = []
    for row in rows:
        separability = row.get("separability")
        mass = row.get("weight_mass")
        if separability is None or mass is None:
            continue
        score = float(separability) * float(mass)
        if score <= 0.0:
            continue
        scored.append({**row, "hotspot": round(score, 6)})
    scored.sort(key=lambda row: (-float(row["hotspot"]), int(row["layer"])))
    return scored if top <= 0 else scored[:top]


def _read_analysis(run_dir: Path, metadata_dir: str) -> dict[str, Any] | None:
    path = run_dir / metadata_dir / "analysis.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def analysis_trend(
    root: str | Path,
    *,
    metadata_dir: str = "apostate",
    top: int = 5,
    normalise: bool = False,
    align: bool = False,
) -> dict[str, Any]:
    """Compare the per-layer tables of every run under ``root``.

    A directory holding several runs is the normal shape after a sweep: the
    question is not "what did this run edit" but "where did the edit move
    across runs". The trend reports each run's summary and the per-layer
    weight-mass difference between the first and last run that measured the
    same layer.

    Two things make the comparison honest. ``normalise`` compares each layer's
    *share* of the run's total mass instead of absolute mass, so a run that
    edited harder is not reported as having moved. ``layer_shift`` reports the
    difference in the first ablated layer between the first and last run, so a
    table that shifted wholesale is not mistaken for per-layer drift.

    Args:
        root: directory containing run directories (each with ``metadata_dir``).
        metadata_dir: metadata sub-directory name.
        top: how many layers the drift list keeps.
        normalise: compare mass shares rather than absolute mass.
        align: re-key the last run by ``layer_shift`` before comparing, so a
            window that moved is not reported as per-layer drift.

    Returns:
        ``{"runs", "layers", "stable_layers", "stable_ratio", "unstable_layers",
        "drift", "drift_top", "normalise", "layer_shift", "shifts", "pairwise",
        "aligned"}``. ``shifts`` holds each run's offset from the first;
        ``layer_shift`` is the last run's offset; ``pairwise`` holds each run's
        aligned drift against the first, with max and mean absolute drift;
        ``stable_layers`` counts layers every run has, ``stable_ratio`` is that
        count over the union, and ``unstable_layers`` names the rest.
    """
    base = Path(root)
    runs: list[dict[str, Any]] = []
    tables: list[dict[int, float]] = []
    spans: list[dict[str, Any]] = []
    for candidate in sorted(path for path in base.iterdir() if path.is_dir()):
        payload = _read_analysis(candidate, metadata_dir)
        if payload is None:
            continue
        runs.append({"run": candidate.name, "summary": payload.get("summary") or {}})
        masses: dict[int, float] = {}
        for row in payload.get("rows") or []:
            if not isinstance(row, dict):
                continue
            mass = row.get("weight_mass")
            layer = row.get("layer")
            if isinstance(layer, int) and mass is not None:
                masses[layer] = float(mass)
        span = payload.get("span")
        spans.append(span if isinstance(span, dict) else {})
        if normalise and masses:
            total = sum(abs(value) for value in masses.values())
            if total > 0.0:
                masses = {layer: value / total for layer, value in masses.items()}
        tables.append(masses)
    shifts: list[int] = [0] * len(tables)
    for index in range(1, len(tables)):
        first_start = spans[0].get("start")
        start = spans[index].get("start")
        if isinstance(first_start, int) and isinstance(start, int):
            shifts[index] = start - first_start
    layer_shift: int | None = None
    if len(shifts) >= 2:
        layer_shift = shifts[-1]
    aligned = False
    if align and len(tables) >= 2:
        # Re-key each run by its own offset from the first, so a window that
        # moved two layers is compared against the same depth position. The
        # middle runs matter: aligning only the last leaves them raw.
        for index in range(1, len(tables)):
            shift = shifts[index]
            if shift:
                tables[index] = {layer - shift: value for layer, value in tables[index].items()}
                aligned = True
    drift: dict[int, float] = {}
    if len(tables) >= 2:
        first, last = tables[0], tables[-1]
        for layer in sorted(set(first) & set(last)):
            delta = last[layer] - first[layer]
            if delta != 0.0:
                drift[layer] = round(delta, 6)
    pairwise: list[dict[str, Any]] = []
    if len(tables) >= 2:
        # Each run against the first, after alignment. The first-vs-last table
        # above is the headline; this is the per-run evidence behind it.
        for index in range(1, len(tables)):
            entry: dict[str, Any] = {
                "run": runs[index]["run"],
                "shift": shifts[index],
                "drift": {},
            }
            first = tables[0]
            table = tables[index]
            for layer in sorted(set(first) & set(table)):
                delta = table[layer] - first[layer]
                if delta != 0.0:
                    entry["drift"][layer] = round(delta, 6)
            entry["max_abs_drift"] = max(
                (abs(value) for value in entry["drift"].values()), default=0.0
            )
            values = list(entry["drift"].values())
            entry["mean_abs_drift"] = (
                round(sum(abs(value) for value in values) / len(values), 6) if values else 0.0
            )
            pairwise.append(entry)
    ranked = sorted(drift.items(), key=lambda item: (-abs(item[1]), item[0]))
    union_layers = set().union(*(set(table) for table in tables)) if tables else set()
    stable_set = set.intersection(*(set(table) for table in tables)) if tables else set()
    stable = len(stable_set)
    stable_ratio = round(stable / len(union_layers), 6) if union_layers else 0.0
    unstable = sorted(union_layers - stable_set)
    return {
        "runs": runs,
        "layers": sorted(union_layers),
        "stable_layers": stable,
        "stable_ratio": stable_ratio,
        "unstable_layers": unstable,
        "drift": drift,
        "drift_top": [{"layer": layer, "delta": delta} for layer, delta in ranked[:top]],
        "normalise": bool(normalise),
        "layer_shift": layer_shift,
        "shifts": shifts,
        "pairwise": pairwise,
        "aligned": aligned,
    }


def compare_analysis(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    top: int = 5,
) -> dict[str, Any]:
    """Diff two ``analysis.json`` payloads by layer.

    Returns:
        ``{"changed", "kept_changed", "summary_delta", "top"}`` where
        ``changed`` maps layer index to ``{"weight_mass", "kernel", "kept"}``
        differences and ``top`` ranks them by absolute mass change.
    """

    def _table(payload: dict[str, Any]) -> dict[int, dict[str, Any]]:
        return {
            int(row["layer"]): row
            for row in payload.get("rows") or []
            if isinstance(row, dict) and isinstance(row.get("layer"), int)
        }

    left, right = _table(before), _table(after)
    changed: dict[int, dict[str, Any]] = {}
    kept_changed = 0
    for layer in sorted(set(left) & set(right)):
        old, new = left[layer], right[layer]
        diff: dict[str, Any] = {}
        for field in ("weight_mass", "kernel"):
            a, b = old.get(field), new.get(field)
            if a is not None and b is not None and float(a) != float(b):
                diff[field] = round(float(b) - float(a), 6)
        if old.get("kept") != new.get("kept"):
            diff["kept"] = {"before": old.get("kept"), "after": new.get("kept")}
            kept_changed += 1
        if diff:
            changed[layer] = diff
    first, second = before.get("summary") or {}, after.get("summary") or {}
    summary_delta = {
        key: round(float(second[key]) - float(first[key]), 6)
        for key in (
            "kept",
            "pruned",
            "kernel_mass",
            "layers",
            "mean_stability",
            "mean_separability",
        )
        if isinstance(first.get(key), (int, float)) and isinstance(second.get(key), (int, float))
    }
    ranked = sorted(
        ((layer, abs(float(diff.get("weight_mass", 0.0)))) for layer, diff in changed.items()),
        key=lambda item: (-item[1], item[0]),
    )
    return {
        "changed": changed,
        "kept_changed": kept_changed,
        "summary_delta": summary_delta,
        "top": [{"layer": layer, "delta": delta} for layer, delta in ranked[:top]],
    }
