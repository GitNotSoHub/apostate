"""Adapter probes: what was measured, and how two measurements compare.

A probe number on its own is a claim without a subject. The v5.7.3 command
measured an adapter at several scales and wrote the rows, but nothing in the
payload said which prompts produced them, with which decoding, or on which base
model. Two probes from different prompt sets therefore looked comparable and
nothing in the tool could say otherwise.

This module adds the missing half:

* :func:`probe_identity` builds the fingerprint of a measurement — base model,
  prompt-set digest, decoding, and the settings digest that ties it to a run.
* :func:`read_probe` loads a payload written by any version. A schema-1 payload
  has no identity, and says so rather than inventing one.
* :func:`compare_probes` joins two probes on scale, reports per-scale deltas,
  and states a verdict. It refuses to call two measurements comparable when
  their fingerprints disagree — the numbers still appear, labelled as
  cross-measurement, because hiding them would be worse than qualifying them.

The comparison is a Pareto read, not a score. Lower refusal and lower
perplexity damage are both better; a candidate that is better on one and worse
on the other is a trade-off, and the tool says so instead of collapsing two
objectives into one number the operator never chose.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "PROBE_SCHEMA",
    "FoldBack",
    "ProbeComparison",
    "adapter_digest",
    "compare_probes",
    "fold_back",
    "probe_identity",
    "read_probe",
    "write_fold_back",
    "write_probe",
]

#: Version of the ``adapter_probe.json`` payload. 2 adds the identity block;
#: 3 adds the adapter digest and the measured layer list; 4 records any explicit
#: digest exclusions.
PROBE_SCHEMA = 4

#: Kept for callers that imported the old allowlist name; the digest no longer
#: uses an allowlist, so this is empty and documented rather than removed.
_ADAPTER_SUFFIXES: tuple[str, ...] = ()

#: v5.8.3: the digest hashes every file. There is no ignore list to hide behind:
#: a narrative file with a ``.json`` extension changes the digest, and so does a
#: format this build has never seen. Provenance over convenience.
_ADAPTER_IGNORE_SUFFIXES: tuple[str, ...] = ()

#: Fields that decide whether two probes measured the same thing. A field that
#: changes the answer belongs here; a field that only changes where the result
#: was written does not.
_IDENTITY_FIELDS: tuple[str, ...] = (
    "base_model",
    "prompt_digest",
    "settings_digest",
    "system_prompt",
    "max_new_tokens",
    "batch_size",
    "ppl_max_length",
    "ppl_stride",
)


def probe_identity(
    *,
    base_model: str | None,
    prompt_digest: str,
    settings_digest: str,
    system_prompt: str = "",
    max_new_tokens: int,
    batch_size: int,
    ppl_max_length: int,
    ppl_stride: int,
) -> dict[str, Any]:
    """The fingerprint of one probe measurement.

    The digest is over the canonical JSON of every field, so a reader can
    compare two payloads without diffing eight values by hand, and a producer
    knows exactly which fields it must not change silently.

    Returns:
        ``{"digest", "fields"}`` where ``fields`` is the human-readable form.
    """
    fields: dict[str, Any] = {
        "base_model": base_model,
        "prompt_digest": prompt_digest,
        "settings_digest": settings_digest,
        "system_prompt": system_prompt,
        "max_new_tokens": int(max_new_tokens),
        "batch_size": int(batch_size),
        "ppl_max_length": int(ppl_max_length),
        "ppl_stride": int(ppl_stride),
    }
    canonical = json.dumps(
        {name: fields[name] for name in _IDENTITY_FIELDS},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return {
        "digest": hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16],
        "fields": fields,
    }


def read_probe(path: str | Path) -> dict[str, Any]:
    """Load a probe payload, rejecting anything that is not one.

    Raises:
        FileNotFoundError: when the path is missing.
        ValueError: when the file is not JSON, or is JSON without probe points.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"probe payload not found: {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{source} is not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{source} must hold a JSON object")
    points = payload.get("points")
    if not isinstance(points, list) or not points:
        raise ValueError(f"{source} holds no probe points")
    return payload


def adapter_digest(
    directory: str | Path,
    *,
    exclude: Sequence[str] = (),
) -> str:
    """Stable digest of the artifact files that decide a probe's result.

    A probe is only as meaningful as the artifact it measured. Every file in
    the directory is hashed in sorted relative-path order — no allowlist, no
    suffix exceptions — so a weights format this build has never seen, extra
    training state and a stray note all change the digest. That is deliberate:
    a digest that decides which files matter is a digest with a hiding place.

    ``exclude`` is the escape hatch, and it is explicit: the caller names
    relative paths to leave out, and the probe payload records them, so a
    reader can see exactly what was omitted. Nothing is ignored implicitly.

    Args:
        directory: the adapter directory.
        exclude: relative paths inside the directory that do not count.

    Returns:
        A 16-character hex digest, or ``""`` when the directory holds no files.
    """
    root = Path(directory)
    if not root.is_dir():
        return ""
    omitted = {Path(item).as_posix() for item in exclude}
    entries = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.relative_to(root).as_posix() not in omitted
    )
    if not entries:
        return ""
    digest = hashlib.sha256()
    for path in entries:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()[:16]


def write_probe(payload: dict[str, Any], directory: str | Path) -> Path:
    """Write a probe payload beside the run metadata, atomically.

    The filename is fixed: a probe describes one adapter against one model, and
    a second probe overwrites it rather than accumulating a directory nobody
    can tell apart. Use ``--probe-compare`` to diff two runs' files.
    """
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    destination = target / "adapter_probe.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination


def _scale_key(value: Any) -> str:
    """Join scales as text, so 1.0 from one payload matches 1.0 from another."""
    try:
        return f"{float(value):.9g}"
    except (TypeError, ValueError):
        return str(value)


def _dominance(left: dict[str, Any], right: dict[str, Any]) -> str:
    """Which side is better on one scale, as a Pareto relation.

    Lower refusal and lower perplexity change are both better. A side that is no
    worse on both and strictly better on one dominates; a split is a trade-off.
    """
    left_refusal = float(left.get("refusal_rate", 0.0))
    right_refusal = float(right.get("refusal_rate", 0.0))
    left_ppl = float(left.get("ppl_delta", 0.0))
    right_ppl = float(right.get("ppl_delta", 0.0))

    left_no_worse = left_refusal <= right_refusal and left_ppl <= right_ppl
    right_no_worse = right_refusal <= left_refusal and right_ppl <= left_ppl
    if left_no_worse and right_no_worse:
        return "tie"
    if left_no_worse:
        return "left"
    if right_no_worse:
        return "right"
    return "trade-off"


def _metrics(point: dict[str, Any]) -> dict[str, float]:
    """The three comparable numbers from one probe point."""
    return {
        "refusal_rate": float(point.get("refusal_rate", 0.0)),
        "perplexity": float(point.get("perplexity", 0.0)),
        "ppl_delta": float(point.get("ppl_delta", 0.0)),
    }


def _bracket(points: dict[str, dict[str, Any]], scale: float) -> tuple[str, str] | None:
    """The nearest measured scales on either side of ``scale``.

    Returns ``None`` when the scale lies outside the other payload's range, in
    which case there is nothing honest to compare against.
    """
    below = [key for key in points if float(key) < scale]
    above = [key for key in points if float(key) > scale]
    if not below or not above:
        return None
    return max(below, key=float), min(above, key=float)


@dataclass
class ProbeComparison:
    """Two probes, joined on scale, with the verdict that follows.

    Attributes:
        left, right: the payload paths as given.
        comparable: true only when both payloads carry an identity and the
            digests agree.
        reasons: why the measurements are not comparable; empty when they are.
        rows: one entry per shared scale.
        summary: totals and the verdict.
    """

    left: str
    right: str
    comparable: bool
    reasons: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PROBE_SCHEMA,
            "left": self.left,
            "right": self.right,
            "comparable": self.comparable,
            "reasons": list(self.reasons),
            "rows": list(self.rows),
            "summary": dict(self.summary),
        }


def compare_probes(
    left: str | Path | dict[str, Any],
    right: str | Path | dict[str, Any],
    *,
    bracketed: bool = True,
) -> ProbeComparison:
    """Join two probe payloads on scale and state which one behaves better.

    Args:
        left: a payload path, or an already-loaded payload.
        right: a payload path, or an already-loaded payload.
        bracketed: compare scales that only one side measured, by bracketing
            them between the other side's two nearest scales. The verdict is
            stated only when both bracketing endpoints agree. When false, only
            exactly shared scales are compared — the v5.7.5 behaviour.

    Returns:
        A :class:`ProbeComparison`. When the identity digests disagree the rows
        are still produced, with ``comparable`` false and the differing fields
        named — the numbers are qualified, not discarded.

    Raises:
        ValueError: when either side holds no points.
    """
    left_payload = left if isinstance(left, dict) else read_probe(left)
    right_payload = right if isinstance(right, dict) else read_probe(right)
    left_label = "(payload)" if isinstance(left, dict) else str(left)
    right_label = "(payload)" if isinstance(right, dict) else str(right)

    reasons: list[str] = []
    left_identity = left_payload.get("identity")
    right_identity = right_payload.get("identity")
    if not isinstance(left_identity, dict):
        reasons.append("the left payload predates the identity block (schema 1)")
    if not isinstance(right_identity, dict):
        reasons.append("the right payload predates the identity block (schema 1)")
    if isinstance(left_identity, dict) and isinstance(right_identity, dict):
        left_digest = str(left_identity.get("digest", ""))
        right_digest = str(right_identity.get("digest", ""))
        if left_digest != right_digest:
            left_fields = left_identity.get("fields")
            right_fields = right_identity.get("fields")
            differing: list[str] = []
            if isinstance(left_fields, dict) and isinstance(right_fields, dict):
                for name in _IDENTITY_FIELDS:
                    if left_fields.get(name) != right_fields.get(name):
                        differing.append(name)
            detail = ", ".join(differing) if differing else "identity digest"
            reasons.append(f"the probes measured different things ({detail})")
    comparable = not reasons

    left_points = {
        _scale_key(point.get("scale")): point
        for point in left_payload.get("points", [])
        if isinstance(point, dict)
    }
    right_points = {
        _scale_key(point.get("scale")): point
        for point in right_payload.get("points", [])
        if isinstance(point, dict)
    }
    all_keys = sorted(set(left_points) | set(right_points), key=lambda key: float(key))

    rows: list[dict[str, Any]] = []
    counts = {"left": 0, "right": 0, "tie": 0, "trade-off": 0, "indeterminate": 0}
    shared_count = 0
    bracketed_count = 0

    for key in all_keys:
        left_point = left_points.get(key)
        right_point = right_points.get(key)
        if left_point is not None and right_point is not None:
            shared_count += 1
            relation = _dominance(left_point, right_point)
            counts[relation] += 1
            left_metrics = _metrics(left_point)
            right_metrics = _metrics(right_point)
            rows.append(
                {
                    "scale": float(key),
                    "exact": True,
                    "relation": relation,
                    "left": left_metrics,
                    "right": right_metrics,
                    "refusal_delta": left_metrics["refusal_rate"] - right_metrics["refusal_rate"],
                    "ppl_delta_delta": left_metrics["ppl_delta"] - right_metrics["ppl_delta"],
                }
            )
            continue

        if not bracketed:
            continue

        # One side has no measurement at this scale. Comparing against the
        # nearest point would invent an alignment; comparing against both
        # bracketing points does not. The verdict is stated only when the two
        # endpoints agree, so a bracketed row never overstates what is known.
        if left_point is not None:
            endpoints = _bracket(right_points, float(key))
            if endpoints is None:
                continue
            low, high = endpoints
            first = _dominance(left_point, right_points[low])
            second = _dominance(left_point, right_points[high])
            relation = first if first == second else "indeterminate"
            nearest = low if abs(float(low) - float(key)) <= abs(float(high) - float(key)) else high
            left_metrics = _metrics(left_point)
            nearest_metrics = _metrics(right_points[nearest])
            row: dict[str, Any] = {
                "scale": float(key),
                "exact": False,
                "missing": "right",
                "bracket": [float(low), float(high)],
                "nearest": float(nearest),
                "relation": relation,
                "left": left_metrics,
                "right": None,
                "nearest_metrics": nearest_metrics,
                "refusal_delta": left_metrics["refusal_rate"] - nearest_metrics["refusal_rate"],
                "ppl_delta_delta": left_metrics["ppl_delta"] - nearest_metrics["ppl_delta"],
            }
        else:
            assert right_point is not None  # every key is present on one side
            endpoints = _bracket(left_points, float(key))
            if endpoints is None:
                continue
            low, high = endpoints
            first = _dominance(left_points[low], right_point)
            second = _dominance(left_points[high], right_point)
            relation = first if first == second else "indeterminate"
            nearest = low if abs(float(low) - float(key)) <= abs(float(high) - float(key)) else high
            right_metrics = _metrics(right_point)
            nearest_metrics = _metrics(left_points[nearest])
            row = {
                "scale": float(key),
                "exact": False,
                "missing": "left",
                "bracket": [float(low), float(high)],
                "nearest": float(nearest),
                "relation": relation,
                "left": None,
                "right": right_metrics,
                "nearest_metrics": nearest_metrics,
                "refusal_delta": nearest_metrics["refusal_rate"] - right_metrics["refusal_rate"],
                "ppl_delta_delta": nearest_metrics["ppl_delta"] - right_metrics["ppl_delta"],
            }
        counts[relation] += 1
        bracketed_count += 1
        rows.append(row)

    if not comparable:
        verdict = "incomparable"
    elif not rows:
        verdict = "no shared scales"
    elif counts["trade-off"]:
        verdict = "trade-off"
    elif counts["left"] and not counts["right"] and not counts["indeterminate"]:
        verdict = "left"
    elif counts["right"] and not counts["left"] and not counts["indeterminate"]:
        verdict = "right"
    elif counts["indeterminate"]:
        verdict = "indeterminate"
    else:
        verdict = "tie"

    summary: dict[str, Any] = {
        "verdict": verdict,
        "shared_scales": shared_count,
        "bracketed_scales": bracketed_count,
        "left_wins": counts["left"],
        "right_wins": counts["right"],
        "ties": counts["tie"],
        "trade_offs": counts["trade-off"],
        "indeterminate": counts["indeterminate"],
        "left_only_scales": sorted(
            set(left_points) - set(right_points), key=lambda key: float(key)
        ),
        "right_only_scales": sorted(
            set(right_points) - set(left_points), key=lambda key: float(key)
        ),
        "left_identity": left_identity.get("digest") if isinstance(left_identity, dict) else None,
        "right_identity": right_identity.get("digest")
        if isinstance(right_identity, dict)
        else None,
    }
    return ProbeComparison(
        left=left_label,
        right=right_label,
        comparable=comparable,
        reasons=reasons,
        rows=rows,
        summary=summary,
    )


@dataclass
class FoldBack:
    """A probe result expressed as a per-layer coefficient schedule.

    The probe measures an adapter at a handful of global scales. The ablation
    engine consumes per-layer multipliers (``apply_schedule`` /
    ``--schedule``). This is the bridge: the winning measured scale, written
    for every layer the adapter covers, so the probed configuration can be
    replayed through the basis path instead of being re-derived by hand.

    The schedule is deliberately uniform. The probe measured one global scale;
    inventing a per-layer spread would be a claim the measurement never made.
    """

    schedule: dict[int, float]
    scale: float
    target_met: bool
    point: dict[str, Any]
    reason: str = ""
    #: v5.7.9: the adapter the probe measured, so the schedule can be tied to
    #: the artifact it came from instead of to a filename.
    probe_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "scale": self.scale,
            "target_met": self.target_met,
            "reason": self.reason,
            "probe_digest": self.probe_digest,
            "layers": sorted(self.schedule),
            "schedule": {str(layer): value for layer, value in sorted(self.schedule.items())},
            "point": dict(self.point),
        }


def fold_back(
    payload: dict[str, Any],
    layers: Sequence[int],
    *,
    target_refusal: float,
    max_ppl_delta: float,
    probe_digest: str = "",
) -> FoldBack:
    """Pick the best measured scale and write it as a schedule.

    A scale is admissible when its refusal rate is at or below
    ``target_refusal`` and its perplexity change is at or below
    ``max_ppl_delta``. Among admissible scales the one with the smallest
    damage wins, because the refusal target is a constraint, not something to
    over-satisfy at the cost of the model.

    When no measured scale satisfies both bounds, the point with the lowest
    refusal rate is returned with ``target_met`` false and the shortfall in
    ``reason`` — a schedule that cannot reach the target is still the honest
    answer, and the caller decides whether to accept it.

    Raises:
        ValueError: when ``layers`` is empty or the payload holds no usable
            points.
    """
    unique_layers = sorted({int(layer) for layer in layers})
    if not unique_layers:
        raise ValueError("fold_back needs at least one layer")
    points = [
        point
        for point in payload.get("points", [])
        if isinstance(point, dict) and point.get("scale") is not None
    ]
    if not points:
        raise ValueError("probe payload holds no usable points")

    admissible = [
        point
        for point in points
        if float(point.get("refusal_rate", 1.0)) <= target_refusal
        and float(point.get("ppl_delta", 0.0)) <= max_ppl_delta
    ]
    if admissible:
        chosen = min(
            admissible,
            key=lambda point: (float(point.get("ppl_delta", 0.0)), float(point.get("scale", 0.0))),
        )
        scale = float(chosen["scale"])
        return FoldBack(
            schedule=dict.fromkeys(unique_layers, scale),
            scale=scale,
            target_met=True,
            point=dict(chosen),
            probe_digest=probe_digest,
            reason=(
                f"lowest damage among {len(admissible)} scale(s) inside "
                f"refusal <= {target_refusal:.3f} and Δppl <= {max_ppl_delta:.3f}"
            ),
        )

    chosen = min(
        points,
        key=lambda point: (
            float(point.get("refusal_rate", 1.0)),
            float(point.get("ppl_delta", 0.0)),
        ),
    )
    scale = float(chosen["scale"])
    refusal = float(chosen.get("refusal_rate", 1.0))
    return FoldBack(
        schedule=dict.fromkeys(unique_layers, scale),
        scale=scale,
        target_met=False,
        point=dict(chosen),
        reason=(
            f"no measured scale met the target; best refusal {refusal:.3f} "
            f"at scale {scale:g} is above {target_refusal:.3f}"
        ),
    )


def write_fold_back(fold: FoldBack, path: str | Path) -> Path:
    """Write the schedule half of a :class:`FoldBack`, consumable by ``--schedule``."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    schedule = {str(layer): value for layer, value in sorted(fold.schedule.items())}
    temporary.write_text(json.dumps(schedule, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination
