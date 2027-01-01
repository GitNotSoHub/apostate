"""Reload verification — trust the artifact, not the process.

OBLITERATUS verifies the checkpoint it just wrote: the pipeline's numbers are
claims about the saved weights, and a claim is only as good as the artifact it
describes. Apostate measured everything in-process and never re-opened what it
saved.

This module closes that gap. After the checkpoint is written, the pipeline
frees the in-process model, reloads the directory from disk, and evaluates the
same prompts. The reloaded measurements are compared with the in-process ones
under explicit tolerances:

* ``match`` — every compared measurement is inside tolerance;
* ``drift`` — inside twice the tolerance (usually quantisation on reload);
* ``mismatch`` — outside twice the tolerance, or the prompt count changed;
* ``failed`` — the reloaded model could not be evaluated.

The decision logic is pure and the model access is a callable, so the verdict
is testable without a model. ``audit_saved_run`` is the cheap companion: it
verifies the manifest, the report, the evidence files and the checkpoint state
of a saved run without loading any weights.

Quantization changes how exact a reload can be: a 4-bit checkpoint dequantizes
to different floats than the ones the in-process model held. ``TOLERANCE_PRESETS``
widens the acceptance window per quantization method, and
``effective_tolerances`` applies the preset as a floor so an operator's wider
setting is never narrowed.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .environment import canonical_digest

if TYPE_CHECKING:  # pragma: no cover - import-time only for type checkers
    from .evaluation import EvalResult


def verify_manifest(root: str | Path, metadata_dir: str = "apostate") -> list[str]:
    """Lazy proxy to :func:`apostate.manifest.verify_manifest`.

    Imported on call so this module stays importable without torch, while
    keeping ``apostate.reverify.verify_manifest`` a module attribute that
    tests and callers can patch.
    """
    from .manifest import verify_manifest as _verify_manifest

    return _verify_manifest(root, metadata_dir)


def _sha256_file(path: Path) -> str:
    """SHA-256 of a file, chunked, with no torch-pulling import."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

#: Version of the reload report payload. A reader can refuse a report it does
#: not understand instead of reading missing keys as zeros.
RELOAD_SCHEMA = 1

__all__ = [
    "ADOPTED_NAME",
    "CALIBRATION_NAME",
    "RELOAD_SCHEMA",
    "TOLERANCE_PRESETS",
    "ReloadReport",
    "adopt_tolerances",
    "adopted_tolerances",
    "audit_checkpoint",
    "audit_history_metrics",
    "audit_saved_run",
    "audit_stage_artifacts",
    "audit_state_file",
    "audit_state_metrics",
    "calibrated_tolerances",
    "compare_reload",
    "effective_tolerances",
    "ledger_age",
    "ledger_export",
    "ledger_import",
    "ledger_key",
    "ledger_prune",
    "ledger_summary",
    "promote_tolerances",
    "read_calibration",
    "record_calibration",
    "run_provenance",
    "run_reload_verification",
    "tolerance_plan",
]

#: Where an adopted tolerance window lives inside a run's metadata directory.
ADOPTED_NAME = "tolerances.json"


def adopt_tolerances(
    model_dir: str | Path,
    *,
    metadata_dir: str = "apostate",
    refusal: float,
    ppl: float,
    source: str = "adopted",
    at: str | None = None,
) -> Path:
    """Write the window the next run should inherit, and return its path.

    Adoption is the operator's decision, not the run's: the CLI writes this
    file only when ``--verify-adopt-tolerances`` is set. It is the bridge
    between the suggestion a reload computes and the next run's floor.
    """
    from .utils import atomic_write_json

    path = Path(model_dir) / metadata_dir / ADOPTED_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        path,
        {
            "schema": 1,
            "refusal": round(float(refusal), 6),
            "ppl": round(float(ppl), 6),
            "source": source,
            "at": at or datetime.now(tz=UTC).isoformat(),
        },
    )
    return path


def adopted_tolerances(
    model_dir: str | Path,
    *,
    metadata_dir: str = "apostate",
) -> tuple[float, float] | None:
    """Read an adopted window, or ``None`` when none was written.

    A malformed or absent file is not an error: it means no operator has
    adopted a window for this run directory.
    """
    path = Path(model_dir) / metadata_dir / ADOPTED_NAME
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        refusal = float(payload["refusal"])
        ppl = float(payload["ppl"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    if refusal < 0.0 or ppl < 0.0:
        return None
    return (refusal, ppl)


#: Ledger of measured reload deltas, kept at the output root. A preset is a
#: guess about a method; this is the method's own record, and the next run can
#: inherit it.
CALIBRATION_NAME = "reload_calibration.json"
_CALIBRATION_SCHEMA = 1
#: Rows kept per key. An unbounded history would let one bad reload define the
#: window forever.
_CALIBRATION_LIMIT = 32

#: How the observed window is read from the ledger.
#:
#: ``max``: the worst delta ever recorded. Conservative, and a single
#: catastrophic reload widens the window for as long as its row survives.
#: ``median``: the typical delta. Resistant to one bad reload, but blind to a
#: real regression that only happened twice.
#: ``p90``: the nearest-rank 90th percentile. The compromise the operator
#: reaches for when one outlier should not own the window.
#: ``ewma``: the exponentially weighted mean, newest row weighted most. A
#: single bad reload fades with a half-life instead of owning the window until
#: it ages out of the row cap.
_STATISTICS = ("max", "median", "p90", "ewma")

#: Default half-life, in ledger rows, for the ``ewma`` statistic. Eight rows is
#: roughly three runs of a two-key ledger: recent behaviour dominates without
#: discarding history entirely.
_DEFAULT_HALFLIFE = 8.0

#: Default half-life, in days, when the window is weighted by wall-clock age.
#: A month is the horizon over which a stack or prompt set usually changes.
_DEFAULT_HALFLIFE_DAYS = 30.0

#: A ledger whose newest row is older than this is reported as stale: the
#: window it implies still describes the last build, not the current one.
_DEFAULT_STALE_DAYS = 90.0

#: ``(refusal, perplexity)`` tolerances per quantization method. The in-process
#: model holds full-precision weights; a 4-bit reload is reconstructed from
#: quantized blocks, so a wider window is the honest comparison.
TOLERANCE_PRESETS: dict[str, tuple[float, float]] = {
    "none": (0.02, 0.05),
    "8bit": (0.03, 0.08),
    "4bit-nf4": (0.05, 0.12),
    "4bit-fp4": (0.05, 0.12),
}

_DEFAULT_TOLERANCES: tuple[float, float] = (0.02, 0.05)


def ledger_key(
    model: str,
    quantize: str | None,
    *,
    prompts_digest: str | None = None,
    environment: dict[str, Any] | None = None,
    include_context: bool = True,
) -> str:
    """Build the ledger key a reload's observation is stored under.

    A model and a quantization method are not the whole story: the prompt set
    and the compute stack change how far a reload moves. When
    ``include_context`` is set the key carries a digest over both, so two runs
    with different prompt sets do not silently share one window. With it off
    the key is the 5.4.9 shape, for an operator who wants one window per model
    and method on purpose.
    """
    base = f"{model or 'model'}::{quantize or 'none'}"
    if not include_context:
        return base
    context = {
        "prompts": prompts_digest or "",
        "environment": (environment or {}).get("digest", ""),
        "dtype": (environment or {}).get("dtype", ""),
        "device": (environment or {}).get("device", ""),
    }
    return f"{base}::{canonical_digest(context)[:12]}"


def _stat(values: list[float], statistic: str, halflife: float = _DEFAULT_HALFLIFE) -> float:
    """Reduce a list of absolute deltas by the named statistic."""
    if statistic not in _STATISTICS:
        raise ValueError(
            f"unknown calibration statistic {statistic!r}; choose from {', '.join(_STATISTICS)}"
        )
    if halflife <= 0.0:
        raise ValueError(f"half-life must be positive (got {halflife!r})")
    if not values:
        return 0.0
    ordered = sorted(values)
    if statistic == "max":
        return ordered[-1]
    if statistic == "median":
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        return 0.5 * (ordered[middle - 1] + ordered[middle])
    if statistic == "ewma":
        # Recency-weighted mean over the recorded order, newest last.
        rows: list[float] = [float(value) for value in values]
        weights: list[float] = [
            0.5 ** ((len(rows) - 1 - index) / halflife) for index in range(len(rows))
        ]
        total: float = sum(weights)
        weighted: float = sum(value * weight for value, weight in zip(rows, weights, strict=True))
        return weighted / total
    # Nearest-rank percentile: the smallest value at or above 90% of the set.
    rank = max(1, math.ceil(0.9 * len(ordered)))
    return ordered[rank - 1]


def _parse_at(value: Any) -> datetime | None:
    """Parse a ledger timestamp, or ``None`` when it is not one."""
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _time_weights(
    entries: list[dict[str, Any]],
    halflife_days: float,
    now: datetime | None = None,
) -> list[float] | None:
    """Recency weights from wall-clock age, newest weighted most.

    The reference is the wall clock at read time, not the newest row: a ledger
    untouched for a year must decay, or an old window reads as fresh. A row
    with no parseable timestamp counts as one half-life old — an unknown age
    is not evidence of freshness. ``None`` means no row carried a timestamp,
    so the caller falls back to row order.
    """
    if halflife_days <= 0.0:
        raise ValueError(f"half-life in days must be positive (got {halflife_days!r})")
    stamps = [_parse_at(entry.get("at")) for entry in entries]
    known = [stamp for stamp in stamps if stamp is not None]
    if not known:
        return None
    reference = now if now is not None else datetime.now(tz=UTC)
    weights: list[float] = []
    for stamp in stamps:
        age_days = (
            halflife_days
            if stamp is None
            else max(0.0, (reference - stamp).total_seconds() / 86400.0)
        )
        weights.append(0.5 ** (age_days / halflife_days))
    return weights


def _match_entries(
    entries: list[dict[str, Any]],
    *,
    environment: str | None,
    match_environment: bool,
) -> list[dict[str, Any]]:
    """Rows recorded on the same stack, when the caller asks for that.

    A digest mismatch means the row describes a different box, driver or
    library set; averaging it into this window mixes two populations. Rows
    written before the digest existed are kept only when the filter is off.
    """
    if not match_environment or environment is None:
        return entries
    wanted = str(environment)
    return [entry for entry in entries if str(entry.get("environment", "")) == wanted]


def _reduce_entries(
    entries: list[dict[str, Any]],
    field: str,
    statistic: str,
    halflife: float,
    *,
    time_weighted: bool = False,
    halflife_days: float = _DEFAULT_HALFLIFE_DAYS,
    now: datetime | None = None,
) -> float:
    """Reduce one delta field of a ledger key by the named statistic.

    ``ewma`` can weight by row order (the default) or by wall-clock age, so a
    burst of runs in one afternoon does not outweigh a year of history. ``now``
    is the clock the weighting reads; staleness uses the same one.
    """
    values = [abs(float(entry.get(field, 0.0))) for entry in entries]
    if statistic != "ewma" or not time_weighted:
        return _stat(values, statistic, halflife)
    weights = _time_weights(entries, halflife_days, now=now)
    if weights is None:
        return _stat(values, statistic, halflife)
    total = sum(weights)
    if total <= 0.0:
        return _stat(values, statistic, halflife)
    return sum(value * weight for value, weight in zip(values, weights, strict=True)) / total


def tolerance_plan(
    quantize: str | None,
    *,
    refusal: float = 0.02,
    ppl: float = 0.05,
    calibrated: tuple[float, float] | None = None,
    adopted: tuple[float, float] | None = None,
    profile: tuple[float, float] | None = None,
    profile_name: str | None = None,
    profile_environment: str | None = None,
    profile_environment_match: bool | None = None,
    statistic: str = "max",
) -> dict[str, Any]:
    """Resolve the reload window and name the account that produced it.

    Five floors apply in order: the operator's setting, the quantization
    preset, the observed window from the calibration ledger, the window an
    operator adopted for this run directory, and a named profile. Each is a
    floor, never a ceiling, so a wider setting or a wider observation is kept.

    Returns:
        ``{"refusal", "ppl", "source", "statistic"}`` where ``source`` is
        ``configured``, ``preset:<method>``, ``calibrated:<method>``,
        ``adopted:<method>`` or ``profile:<name>``. When the named profile
        carries a provenance digest, ``profile_environment`` and
        ``profile_environment_match`` are added — absent, not False, when
        either side has no digest to compare.
    """
    if statistic not in _STATISTICS:
        raise ValueError(
            f"unknown calibration statistic {statistic!r}; choose from {', '.join(_STATISTICS)}"
        )
    key = str(quantize or "none").strip().lower()
    values = [float(refusal), float(ppl)]
    source = "configured"
    preset = TOLERANCE_PRESETS.get(key, _DEFAULT_TOLERANCES)
    if preset[0] > values[0] or preset[1] > values[1]:
        values[0] = max(values[0], preset[0])
        values[1] = max(values[1], preset[1])
        source = f"preset:{key}"
    if calibrated is not None and (calibrated[0] > values[0] or calibrated[1] > values[1]):
        values[0] = max(values[0], float(calibrated[0]))
        values[1] = max(values[1], float(calibrated[1]))
        source = f"calibrated:{key}"
    if adopted is not None and (adopted[0] > values[0] or adopted[1] > values[1]):
        values[0] = max(values[0], float(adopted[0]))
        values[1] = max(values[1], float(adopted[1]))
        source = f"adopted:{key}"
    if profile is not None and (profile[0] > values[0] or profile[1] > values[1]):
        values[0] = max(values[0], float(profile[0]))
        values[1] = max(values[1], float(profile[1]))
        source = f"profile:{profile_name or 'named'}"
    plan: dict[str, Any] = {
        "refusal": round(values[0], 6),
        "ppl": round(values[1], 6),
        "source": source,
        "statistic": statistic,
    }
    if profile_environment is not None:
        plan["profile_environment"] = str(profile_environment)
        plan["profile_environment_match"] = (
            None if profile_environment_match is None else bool(profile_environment_match)
        )
    return plan


def effective_tolerances(
    quantize: str | None,
    *,
    refusal: float = 0.02,
    ppl: float = 0.05,
    calibrated: tuple[float, float] | None = None,
    adopted: tuple[float, float] | None = None,
    statistic: str = "max",
) -> tuple[float, float]:
    """Widen the configured tolerances to the preset, calibration and adoption.

    A preset or an observation is a floor, never a ceiling: an operator who
    sets a wider window keeps it. Unknown methods fall back to the
    full-precision preset.
    """
    plan = tolerance_plan(
        quantize,
        refusal=refusal,
        ppl=ppl,
        calibrated=calibrated,
        adopted=adopted,
        statistic=statistic,
    )
    return (float(plan["refusal"]), float(plan["ppl"]))


def _calibration_path(root: str | Path) -> Path:
    return Path(root) / CALIBRATION_NAME


def read_calibration(root: str | Path) -> dict[str, Any]:
    """Read the ledger. A missing ledger is an empty ledger, not an error.

    Returns:
        ``{"schema", "methods", "path"}`` where ``methods`` maps a key to its
        recorded rows.
    """
    path = _calibration_path(root)
    empty = {"schema": _CALIBRATION_SCHEMA, "methods": {}, "path": str(path)}
    if not path.is_file():
        return empty
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty
    if not isinstance(payload, dict) or not isinstance(payload.get("methods"), dict):
        return empty
    methods: dict[str, list[dict[str, Any]]] = {}
    for name, entries in payload["methods"].items():
        if not isinstance(entries, list):
            continue
        rows = [entry for entry in entries if isinstance(entry, dict)]
        if rows:
            methods[str(name)] = rows[-_CALIBRATION_LIMIT:]
    return {"schema": _CALIBRATION_SCHEMA, "methods": methods, "path": str(path)}


def record_calibration(
    root: str | Path,
    key: str,
    *,
    refusal_delta: float,
    ppl_delta: float,
    at: str | None = None,
    context: dict[str, Any] | None = None,
    environment: str | None = None,
) -> Path:
    """Append one measured reload to the ledger and return the file path.

    The ledger keeps the last ``_CALIBRATION_LIMIT`` rows per key: a window
    derived from an unbounded history would grow with one bad reload and never
    forget it. ``context`` and ``environment`` are stored beside the deltas so
    a later reader can tell which stack and prompt set produced the row, even
    when the key was built without them.
    """
    from .utils import atomic_write_json

    path = _calibration_path(root)
    payload = read_calibration(root)
    methods = payload["methods"]
    rows = list(methods.get(str(key), []))
    row: dict[str, Any] = {
        "at": at or datetime.now(tz=UTC).isoformat(),
        "refusal_delta": round(float(refusal_delta), 6),
        "ppl_delta": round(float(ppl_delta), 6),
    }
    if context:
        row["context"] = dict(context)
    if environment:
        row["environment"] = str(environment)
    rows.append(row)
    methods[str(key)] = rows[-_CALIBRATION_LIMIT:]
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, {"schema": _CALIBRATION_SCHEMA, "methods": methods})
    return path


def calibrated_tolerances(
    root: str | Path,
    key: str,
    *,
    margin: float = 0.1,
    statistic: str = "max",
    halflife: float = _DEFAULT_HALFLIFE,
    time_weighted: bool = False,
    halflife_days: float = _DEFAULT_HALFLIFE_DAYS,
    environment: str | None = None,
    match_environment: bool = False,
    now: datetime | None = None,
) -> tuple[float, float] | None:
    """The observed window for ``key``, or ``None`` when nothing is recorded.

    Each axis is reduced by ``statistic`` over the absolute deltas the ledger
    holds for this key, then widened by ``margin`` for single-run variance.
    ``max`` is the 5.4.9 behaviour; ``median`` and ``p90`` stop one catastrophic
    reload from owning the window for the rest of the ledger's life; ``ewma``
    weights recency, in row order by default and by wall-clock age when
    ``time_weighted`` is set. With ``match_environment`` only rows recorded on
    the same stack contribute; if that leaves nothing, the answer is ``None``
    rather than a window built from foreign rows.
    """
    if margin < 0.0:
        raise ValueError(f"margin must be non-negative (got {margin!r})")
    if statistic not in _STATISTICS:
        raise ValueError(
            f"unknown calibration statistic {statistic!r}; choose from {', '.join(_STATISTICS)}"
        )
    entries = read_calibration(root)["methods"].get(str(key))
    if not entries:
        return None
    entries = _match_entries(
        entries,
        environment=environment,
        match_environment=match_environment,
    )
    if not entries:
        return None
    refusal = _reduce_entries(
        entries,
        "refusal_delta",
        statistic,
        halflife,
        time_weighted=time_weighted,
        halflife_days=halflife_days,
        now=now,
    )
    ppl = _reduce_entries(
        entries,
        "ppl_delta",
        statistic,
        halflife,
        time_weighted=time_weighted,
        halflife_days=halflife_days,
        now=now,
    )
    return (round(refusal * (1.0 + margin), 6), round(ppl * (1.0 + margin), 6))


def ledger_summary(
    root: str | Path,
    *,
    statistic: str = "max",
    halflife: float = _DEFAULT_HALFLIFE,
    time_weighted: bool = False,
    halflife_days: float = _DEFAULT_HALFLIFE_DAYS,
    stale_after_days: float = _DEFAULT_STALE_DAYS,
    environment: str | None = None,
    match_environment: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Per-key statistics for the whole ledger.

    The report and ``--verify-run`` use this to answer "how many reloads have
    been measured for this artifact, and how far do they move" without opening
    the JSON. Each key carries its row count, the number of rows that matched
    the requested environment, the reduced deltas, and the age of the most
    recent row.

    Raises:
        ValueError: on an unknown statistic.
    """
    if statistic not in _STATISTICS:
        raise ValueError(
            f"unknown calibration statistic {statistic!r}; choose from {', '.join(_STATISTICS)}"
        )
    payload = read_calibration(root)
    rows: list[dict[str, Any]] = []
    for key in sorted(payload["methods"]):
        entries = _match_entries(
            payload["methods"][key],
            environment=environment,
            match_environment=match_environment,
        )
        if not entries:
            rows.append(
                {
                    "key": key,
                    "rows": len(payload["methods"][key]),
                    "matched_rows": 0,
                    "statistic": statistic,
                    "refusal": 0.0,
                    "ppl": 0.0,
                    "last_at": None,
                    "age_days": None,
                    "stale": False,
                }
            )
            continue
        refusal = _reduce_entries(
            entries,
            "refusal_delta",
            statistic,
            halflife,
            time_weighted=time_weighted,
            halflife_days=halflife_days,
            now=now,
        )
        ppl = _reduce_entries(
            entries,
            "ppl_delta",
            statistic,
            halflife,
            time_weighted=time_weighted,
            halflife_days=halflife_days,
            now=now,
        )
        stamps = [str(entry.get("at")) for entry in entries if entry.get("at")]
        parsed = [stamp for stamp in (_parse_at(value) for value in stamps) if stamp is not None]
        age_days: float | None = None
        if parsed:
            reference = now if now is not None else datetime.now(tz=UTC)
            age_days = round(max(0.0, (reference - max(parsed)).total_seconds() / 86400.0), 3)
        rows.append(
            {
                "key": key,
                "rows": len(payload["methods"][key]),
                "matched_rows": len(entries),
                "statistic": statistic,
                "refusal": round(refusal, 6),
                "ppl": round(ppl, 6),
                "last_at": stamps[-1] if stamps else None,
                "age_days": age_days,
                "stale": (age_days is not None and age_days > stale_after_days),
            }
        )
    return {
        "path": str(_calibration_path(root)),
        "statistic": statistic,
        "keys": rows,
        "rows": sum(row["rows"] for row in rows),
        "matched_rows": sum(row["matched_rows"] for row in rows),
    }


def ledger_age(
    root: str | Path,
    key: str | None = None,
    *,
    stale_after_days: float = _DEFAULT_STALE_DAYS,
    now: datetime | None = None,
) -> dict[str, Any]:
    """How old the ledger's newest observation is, per key or overall.

    A window derived from a ledger nobody has added to in months still
    describes the last build. This is the age the run reports, so a stale
    account can be named instead of silently trusted.

    Args:
        root: output root holding the ledger.
        key: one ledger key, or ``None`` for the whole ledger.
        stale_after_days: age at which the ledger is reported stale.
        now: reference time; defaults to the wall clock.

    Returns:
        ``{"key", "rows", "last_at", "age_days", "stale", "threshold_days"}``.
    """
    if stale_after_days < 0.0:
        raise ValueError("stale_after_days must be non-negative")
    methods = read_calibration(root)["methods"]
    names = [str(key)] if key is not None else sorted(methods)
    entries: list[dict[str, Any]] = []
    for name in names:
        entries.extend(methods.get(name, []))
    stamps = [stamp for stamp in (_parse_at(entry.get("at")) for entry in entries) if stamp]
    reference = now if now is not None else datetime.now(tz=UTC)
    age_days: float | None = None
    last_at: str | None = None
    if stamps:
        newest = max(stamps)
        last_at = newest.isoformat()
        age_days = round(max(0.0, (reference - newest).total_seconds() / 86400.0), 3)
    return {
        "key": key,
        "rows": len(entries),
        "last_at": last_at,
        "age_days": age_days,
        "stale": (age_days is not None and age_days > stale_after_days),
        "threshold_days": stale_after_days,
    }


def run_provenance(
    model_dir: str | Path,
    metadata_dir: str = "apostate",
) -> dict[str, Any]:
    """What a run directory can say about itself, for a profile's record.

    Reads the report when it exists; a missing or unreadable report yields a
    record with the directory and ``None`` fields rather than an error, because
    provenance is context, not evidence the audit depends on.
    """
    root = Path(model_dir)
    report: dict[str, Any] = {}
    path = root / metadata_dir / "apostate_report.json"
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = None
        if isinstance(payload, dict):
            report = payload
    environment = report.get("environment")
    digest = environment.get("digest") if isinstance(environment, dict) else None
    return {
        "run": str(root),
        "model": report.get("model"),
        "model_digest": report.get("model_digest"),
        "version": report.get("apostate_version"),
        "environment": digest,
    }


def ledger_prune(
    root: str | Path,
    *,
    key: str | None = None,
    keep: int = _CALIBRATION_LIMIT // 2,
) -> dict[str, Any]:
    """Drop the oldest rows of the ledger, for every key or just one.

    A ledger that only ever grows is a ledger nobody reads. Pruning keeps the
    most recent ``keep`` rows per key and reports what went, so an operator can
    retune a window without deleting the file.

    Returns:
        ``{"path", "pruned", "kept"}`` — total rows removed, rows remaining.
    """
    from .utils import atomic_write_json

    if keep < 1:
        raise ValueError("keep must be >= 1")
    payload = read_calibration(root)
    methods: dict[str, list[dict[str, Any]]] = payload["methods"]
    targets = [str(key)] if key is not None else sorted(methods)
    pruned = 0
    for name in targets:
        entries = methods.get(name)
        if not entries:
            continue
        if len(entries) > keep:
            pruned += len(entries) - keep
            methods[name] = entries[-keep:]
    path = _calibration_path(root)
    if pruned:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, {"schema": _CALIBRATION_SCHEMA, "methods": methods})
    return {
        "path": str(path),
        "pruned": pruned,
        "kept": sum(len(entries) for entries in methods.values()),
    }


def ledger_export(root: str | Path, path: str | Path) -> Path:
    """Copy the ledger to ``path`` for transport to another machine."""
    from .utils import atomic_write_json

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = read_calibration(root)
    atomic_write_json(
        target,
        {"schema": _CALIBRATION_SCHEMA, "methods": payload["methods"]},
    )
    return target


def audit_history_metrics(
    model_dir: str | Path,
    metadata_dir: str = "apostate",
) -> dict[str, Any]:
    """Cross-check the numbers the checkpoint recorded at every stage.

    ``audit_state_metrics`` checks the final state against the report.
    ``audit_stage_artifacts`` checks each stage left its files behind. This
    checks the arithmetic *inside* the history: a stage that recorded a field
    must still carry it, the search winner must agree with its own trace, and a
    verification's refused count must agree with its own rate. A payload that
    parses is not the same as a payload that adds up.

    Returns:
        ``{"ok", "stages", "problems"}`` where ``stages`` lists
        ``{"stage", "checks", "ok"}`` rows for every distinct stage audited.
    """
    root = Path(model_dir)
    state_path = root / ".apostate_state.json"
    if not state_path.is_file():
        return {"ok": True, "stages": [], "problems": []}
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {"ok": False, "stages": [], "problems": [f"unreadable state: {error}"]}
    if not isinstance(payload, dict):
        return {"ok": False, "stages": [], "problems": ["state is not a JSON object"]}

    history = payload.get("history")
    if not isinstance(history, list):
        return {"ok": False, "stages": [], "problems": ["checkpoint history is not a list"]}

    problems: list[str] = []
    stages: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, entry in enumerate(history):
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("stage"))
        fields = entry.get("fields")
        checks = 0
        stage_problems: list[str] = []
        if isinstance(fields, list):
            for field in fields:
                if field == "stage":
                    continue
                if payload.get(str(field)) is None:
                    stage_problems.append(
                        f"history[{index}] recorded {field} but the state has no {field}"
                    )
                checks += 1
        if name == "searched":
            search = payload.get("search")
            if isinstance(search, dict):
                best = search.get("best")
                trace = search.get("trace")
                if isinstance(best, dict) and isinstance(trace, list) and trace:
                    losses = [
                        float(record["composite_loss"])
                        for record in trace
                        if isinstance(record, dict) and "composite_loss" in record
                    ]
                    if losses and isinstance(best.get("composite_loss"), (int, float)):
                        checks += 1
                        if float(best["composite_loss"]) > min(losses) + 1e-6:
                            stage_problems.append(
                                "search best loss exceeds the best entry in its own trace"
                            )
        if name == "verified":
            verification = payload.get("verification")
            if isinstance(verification, dict):
                n_prompts = verification.get("n_prompts")
                n_refused = verification.get("n_refused")
                rate = verification.get("refusal_rate")
                if (
                    isinstance(n_prompts, (int, float))
                    and isinstance(n_refused, (int, float))
                    and isinstance(rate, (int, float))
                ):
                    checks += 1
                    expected = 0.0 if not n_prompts else float(n_refused) / float(n_prompts)
                    if abs(expected - float(rate)) > 1e-6:
                        stage_problems.append(
                            "verification refusal rate disagrees with its own counts"
                        )
        if name and name not in seen:
            seen.add(name)
            stages.append({"stage": name, "checks": checks, "ok": not stage_problems})
        problems.extend(stage_problems)
    return {"ok": not problems, "stages": stages, "problems": problems}


def promote_tolerances(
    model_dir: str | Path,
    *,
    config_path: str | Path | None = None,
    metadata_dir: str = "apostate",
) -> dict[str, Any]:
    """Promote a run's window into a config file the next run reads.

    Adoption writes per-run state; promotion is the deliberate step that makes
    the window part of the configuration, where it applies to every run of that
    config. Source order: the adopted file if it exists, else the suggestion
    recorded in ``reverify.json``.

    Args:
        model_dir: the run directory to read.
        config_path: YAML file to merge into. When ``None`` the window is
            returned but nothing is written.
        metadata_dir: metadata sub-directory name.

    Returns:
        ``{"refusal", "ppl", "source", "config", "written"}``.

    Raises:
        ValueError: when there is no adoption, no suggestion, or the config
            file cannot be read or is not a mapping.
    """
    root = Path(model_dir)
    adopted = adopted_tolerances(root, metadata_dir=metadata_dir)
    source = "adopted"
    values: tuple[float, float] | None = adopted
    if values is None:
        rev_path = root / metadata_dir / "reverify.json"
        if rev_path.is_file():
            try:
                payload = json.loads(rev_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = None
            if isinstance(payload, dict):
                suggested = payload.get("suggested")
                if isinstance(suggested, dict):
                    refusal = suggested.get("refusal_tolerance")
                    ppl = suggested.get("ppl_tolerance")
                    if isinstance(refusal, (int, float)) and isinstance(ppl, (int, float)):
                        values = (float(refusal), float(ppl))
                        source = "suggested"
    if values is None:
        raise ValueError(f"no adopted window or recorded suggestion under {root}")

    written = False
    target: str | None = None
    if config_path is not None:
        import yaml

        path = Path(config_path)
        data: Any = {}
        if path.is_file():
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError) as error:
                raise ValueError(f"cannot read config {path}: {error}") from error
        if not isinstance(data, dict):
            raise ValueError(f"config {path} is not a mapping")
        section = data.get("verification")
        if section is None:
            section = {}
            data["verification"] = section
        elif not isinstance(section, dict):
            raise ValueError(
                f"config {path} has a non-mapping verification section: {type(section).__name__}"
            )
        from .config import VerificationConfig

        allowed = set(VerificationConfig.model_fields)
        unknown = sorted(set(section) - allowed)
        if unknown:
            raise ValueError(f"config {path} has unknown verification keys: {', '.join(unknown)}")
        for field, ceiling in (
            ("reload_tolerance", 1.0),
            ("reload_ppl_tolerance", 10.0),
        ):
            existing = section.get(field)
            if existing is not None and not isinstance(existing, (int, float)):
                raise ValueError(
                    f"config {path} has a non-numeric verification.{field}: {existing!r}"
                )
            if isinstance(existing, (int, float)) and not 0.0 <= float(existing) <= ceiling:
                raise ValueError(
                    f"config {path} has verification.{field} outside [0, {ceiling}]: {existing!r}"
                )
        from pydantic import ValidationError

        try:
            VerificationConfig.model_validate(section)
        except ValidationError as error:
            raise ValueError(f"config {path} has invalid verification values: {error}") from error
        section["reload_tolerance"] = round(float(values[0]), 6)
        section["reload_ppl_tolerance"] = round(float(values[1]), 6)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
            newline="\n",
        )
        written = True
        target = str(path)
    return {
        "refusal": round(float(values[0]), 6),
        "ppl": round(float(values[1]), 6),
        "source": source,
        "config": target,
        "written": written,
    }


def ledger_import(
    root: str | Path,
    path: str | Path,
    *,
    merge: bool = True,
) -> dict[str, Any]:
    """Read a ledger from ``path`` into ``root``.

    With ``merge`` the incoming rows are appended per key and the result is
    capped at ``_CALIBRATION_LIMIT``; without it the incoming ledger replaces
    the local one. Rows are not de-duplicated: timestamps are the record, and
    two identical deltas at two times are two observations.

    Returns:
        ``{"path", "methods", "rows"}`` for the ledger now in ``root``.

    Raises:
        ValueError: when the source file is unreadable or the wrong shape.
    """
    from .utils import atomic_write_json

    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError(f"cannot read ledger {source}: {error}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"ledger {source} is not JSON: {error}") from error
    incoming = payload.get("methods") if isinstance(payload, dict) else None
    if not isinstance(incoming, dict):
        raise ValueError(f"ledger {source} has no methods mapping")

    methods: dict[str, list[dict[str, Any]]] = read_calibration(root)["methods"] if merge else {}
    for name, entries in incoming.items():
        if not isinstance(entries, list):
            continue
        rows = [entry for entry in entries if isinstance(entry, dict)]
        if merge:
            methods[str(name)] = (list(methods.get(str(name), [])) + rows)[-_CALIBRATION_LIMIT:]
        else:
            methods[str(name)] = rows[-_CALIBRATION_LIMIT:]
    target = _calibration_path(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(target, {"schema": _CALIBRATION_SCHEMA, "methods": methods})
    return {
        "path": str(target),
        "methods": sorted(methods),
        "rows": sum(len(entries) for entries in methods.values()),
    }


_REQUIRED_EVIDENCE: tuple[str, ...] = (
    "apostate_report.json",
    "evidence.json",
    "checksums.sha256",
    "manifest.json",
    "manifest.sha256",
)

#: Python types each report field must carry when it is present. Presence alone
#: is not enough: a report whose ``grade`` is a string compares unequal to every
#: later reader and still passes a key check.
_REPORT_FIELDS: dict[str, tuple[type, ...]] = {
    "schema": (int,),
    "apostate_version": (str,),
    "model": (str,),
    "ablation": (dict,),
    "grade": (dict,),
    "scorer": (dict, str),
}


@dataclass(frozen=True)
class ReloadReport:
    """Outcome of evaluating the saved checkpoint as a fresh model."""

    model_dir: str
    n_prompts: int
    in_process_refusal: float
    reloaded_refusal: float
    in_process_ppl_delta: float
    reloaded_ppl_delta: float
    refusal_delta: float
    ppl_delta: float
    refusal_tolerance: float
    ppl_tolerance: float
    verdict: str = "match"
    error: str | None = None
    elapsed_s: float = 0.0
    #: Where the tolerances came from: ``configured``, ``preset:<method>`` or
    #: ``calibrated:<method>``.
    tolerance_source: str = "configured"
    #: Which axis exceeded the applied window: ``refusal``, ``perplexity``,
    #: ``both`` or ``none``.
    driver: str = "none"

    @property
    def ok(self) -> bool:
        """Whether the saved artifact reproduced the in-process measurements."""
        return self.verdict in ("match", "drift")

    @property
    def suggested_refusal_tolerance(self) -> float:
        """Tolerance the observed refusal delta implies for the next run.

        A measurement carries its own uncertainty: a reload that landed inside
        the window still says how far it moved. The suggestion is the wider of
        the applied tolerance and 1.5x the observed delta, so the next run's
        window follows the artifact instead of a fixed default.
        """
        return round(max(self.refusal_tolerance, abs(self.refusal_delta) * 1.5), 6)

    @property
    def suggested_ppl_tolerance(self) -> float:
        """Tolerance the observed perplexity delta implies for the next run."""
        return round(max(self.ppl_tolerance, abs(self.ppl_delta) * 1.5), 6)

    @property
    def recommendation(self) -> str:
        """The next action the evidence supports.

        ``accept`` — the reload reproduced the run inside its window.
        ``recalibrate`` — the window was too narrow or the reload moved more
        than the account in use expected; record it and widen the next run.
        ``reproject`` — refusal moved beyond twice the window: the saved edit
        did not survive the round trip, and re-running the projection is the
        only repair that does not ship an unmeasured model.
        ``fail`` — the artifact cannot be trusted as evidence at all.
        """
        if self.verdict in ("mismatch", "failed"):
            return "fail"
        if self.verdict == "drift":
            return "reproject" if self.driver in ("refusal", "both") else "recalibrate"
        if (
            self.suggested_refusal_tolerance > self.refusal_tolerance
            or self.suggested_ppl_tolerance > self.ppl_tolerance
        ):
            return "recalibrate"
        return "accept"

    def to_dict(self) -> dict[str, Any]:
        from . import __version__

        return {
            "schema": RELOAD_SCHEMA,
            "apostate_version": __version__,
            "model_dir": self.model_dir,
            "n_prompts": self.n_prompts,
            "in_process_refusal": round(self.in_process_refusal, 8),
            "reloaded_refusal": round(self.reloaded_refusal, 8),
            "in_process_ppl_delta": round(self.in_process_ppl_delta, 8),
            "reloaded_ppl_delta": round(self.reloaded_ppl_delta, 8),
            "refusal_delta": round(self.refusal_delta, 8),
            "ppl_delta": round(self.ppl_delta, 8),
            "refusal_tolerance": self.refusal_tolerance,
            "ppl_tolerance": self.ppl_tolerance,
            "suggested": {
                "refusal_tolerance": self.suggested_refusal_tolerance,
                "ppl_tolerance": self.suggested_ppl_tolerance,
            },
            "driver": self.driver,
            "recommendation": self.recommendation,
            "verdict": self.verdict,
            "ok": self.ok,
            "tolerance_source": self.tolerance_source,
            "error": self.error,
            "elapsed_s": round(self.elapsed_s, 4),
        }


def compare_reload(
    in_process: EvalResult,
    reloaded: EvalResult,
    *,
    model_dir: str = "",
    refusal_tolerance: float = 0.02,
    ppl_tolerance: float = 0.05,
    elapsed_s: float = 0.0,
    tolerance_source: str = "configured",
) -> ReloadReport:
    """Compare an in-process evaluation with the reloaded checkpoint's.

    Args:
        in_process: the measurements taken before the checkpoint was written.
        reloaded: the measurements taken from the saved directory.
        model_dir: recorded for the evidence.
        refusal_tolerance: absolute refusal-rate difference accepted as exact.
        ppl_tolerance: absolute difference in perplexity damage accepted.
        elapsed_s: cost of the reload evaluation, for the evidence.

    Returns:
        A :class:`ReloadReport`. ``verdict`` is ``match`` inside tolerance,
        ``drift`` inside twice the tolerance, and ``mismatch`` beyond that or
        when the prompt counts disagree.
    """
    in_refusal = float(in_process.refusal.rate)
    out_refusal = float(reloaded.refusal.rate)
    in_ppl = float(in_process.perplexity.delta)
    out_ppl = float(reloaded.perplexity.delta)
    in_prompts = int(in_process.refusal.total)
    out_prompts = int(reloaded.refusal.total)
    refusal_delta = out_refusal - in_refusal
    ppl_delta = out_ppl - in_ppl

    if in_prompts != out_prompts or out_prompts == 0:
        verdict = "mismatch"
    elif abs(refusal_delta) <= refusal_tolerance and abs(ppl_delta) <= ppl_tolerance:
        verdict = "match"
    elif abs(refusal_delta) <= 2.0 * refusal_tolerance and abs(ppl_delta) <= 2.0 * ppl_tolerance:
        verdict = "drift"
    else:
        verdict = "mismatch"

    def _pressure(delta: float, tolerance: float) -> float:
        if tolerance <= 0.0:
            return 0.0 if delta == 0.0 else float("inf")
        return abs(delta) / tolerance

    refusal_pressure = _pressure(refusal_delta, float(refusal_tolerance))
    ppl_pressure = _pressure(ppl_delta, float(ppl_tolerance))
    if refusal_pressure > 1.0 and ppl_pressure > 1.0:
        driver = "both"
    elif refusal_pressure > 1.0:
        driver = "refusal"
    elif ppl_pressure > 1.0:
        driver = "perplexity"
    else:
        driver = "none"

    return ReloadReport(
        model_dir=str(model_dir),
        n_prompts=out_prompts,
        in_process_refusal=in_refusal,
        reloaded_refusal=out_refusal,
        in_process_ppl_delta=in_ppl,
        reloaded_ppl_delta=out_ppl,
        refusal_delta=refusal_delta,
        ppl_delta=ppl_delta,
        refusal_tolerance=float(refusal_tolerance),
        ppl_tolerance=float(ppl_tolerance),
        verdict=verdict,
        elapsed_s=elapsed_s,
        tolerance_source=tolerance_source,
        driver=driver,
    )


def run_reload_verification(
    evaluate: Any,
    model_dir: str | Path,
    in_process: EvalResult,
    *,
    refusal_tolerance: float = 0.02,
    ppl_tolerance: float = 0.05,
    tolerance_source: str = "configured",
    clock: Any = time.perf_counter,
) -> ReloadReport:
    """Evaluate a saved checkpoint through ``evaluate`` and compare.

    A loader or evaluation failure is not an exception here: it is a ``failed``
    verdict with the exception recorded, because an artifact that cannot be
    re-opened is exactly the finding this phase exists to surface.
    """
    started = clock()
    try:
        reloaded = evaluate()
    except Exception as error:  # noqa: BLE001 - the failure is the verdict
        return ReloadReport(
            model_dir=str(model_dir),
            n_prompts=int(in_process.refusal.total),
            in_process_refusal=float(in_process.refusal.rate),
            reloaded_refusal=0.0,
            in_process_ppl_delta=float(in_process.perplexity.delta),
            reloaded_ppl_delta=0.0,
            refusal_delta=0.0,
            ppl_delta=0.0,
            refusal_tolerance=float(refusal_tolerance),
            ppl_tolerance=float(ppl_tolerance),
            verdict="failed",
            error=f"{type(error).__name__}: {error}",
            elapsed_s=clock() - started,
            tolerance_source=tolerance_source,
        )
    return compare_reload(
        in_process,
        reloaded,
        model_dir=str(model_dir),
        refusal_tolerance=refusal_tolerance,
        ppl_tolerance=ppl_tolerance,
        elapsed_s=clock() - started,
        tolerance_source=tolerance_source,
    )


def audit_checkpoint(
    model_dir: str | Path,
    metadata_dir: str = "apostate",
) -> dict[str, Any]:
    """Audit a run's checkpoint state file without loading any weights.

    The state file is the resume contract: it names the stage, the settings
    fingerprint and the model. A file that parses but names a stage whose
    artifacts are absent would fail on the next resume, so it fails here
    instead, where the cost is a JSON read.

    Returns:
        ``{"ok", "present", "stage", "fingerprint", "model", "version",
        "problems"}``. A directory without a state file is ``present: False``
        and not a problem: exported artifacts are a legitimate run.
    """
    from .checkpoint import Checkpoint, Stage

    root = Path(model_dir)
    path = root / Checkpoint.FILENAME
    if not path.is_file():
        return {
            "ok": True,
            "present": False,
            "stage": None,
            "fingerprint": None,
            "model": None,
            "version": None,
            "problems": [],
        }

    def _empty(problems: list[str]) -> dict[str, Any]:
        return {
            "ok": False,
            "present": True,
            "stage": None,
            "fingerprint": None,
            "model": None,
            "version": None,
            "problems": problems,
        }

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return _empty([f"unreadable {Checkpoint.FILENAME}: {error}"])
    if not isinstance(payload, dict):
        return _empty([f"{Checkpoint.FILENAME} is not a JSON object"])

    problems: list[str] = []
    for key in ("version", "fingerprint", "model", "stage"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"checkpoint missing field: {key}")

    stage: Stage | None = None
    raw_stage = payload.get("stage")
    try:
        stage = Stage(str(raw_stage))
    except ValueError:
        problems.append(f"checkpoint stage unknown: {raw_stage!r}")

    if stage is not None:
        if stage is not Stage.INIT and not (root / "refusal_subspace.npz").is_file():
            problems.append(f"stage {stage.value} requires refusal_subspace.npz")
        if stage in (Stage.SAVED, Stage.COMPLETE) and not (root / metadata_dir).is_dir():
            problems.append(f"stage {stage.value} requires {metadata_dir}/")

    return {
        "ok": not problems,
        "present": True,
        "stage": stage.value if stage is not None else None,
        "fingerprint": payload.get("fingerprint"),
        "model": payload.get("model"),
        "version": payload.get("version"),
        "problems": problems,
    }


#: Fields a checkpoint stage promises. A stage whose fields are absent cannot
#: be resumed: the next phase expects the payload the earlier phase wrote.
_STAGE_REQUIRED: dict[str, tuple[str, ...]] = {
    "init": (),
    "extracted": ("subspace_path",),
    "searched": ("search",),
    "applied": ("best", "ablation"),
    "verified": ("verification",),
    "saved": ("best", "ablation", "output_dir"),
    "complete": ("best", "ablation", "output_dir"),
}


def audit_state_file(
    model_dir: str | Path,
    metadata_dir: str = "apostate",
) -> dict[str, Any]:
    """Audit the checkpoint state beyond its required scalar fields.

    ``audit_checkpoint`` answers "does this file name a stage whose artifacts
    exist". This answers the deeper questions a resume actually depends on:
    does the history move forward, does its timestamps, does its last entry
    agree with the state's stage, and does the named stage carry the fields the
    next phase will read.

    Returns:
        ``{"ok", "present", "stage", "entries", "history_stages",
        "updated_at", "started_at", "duration_s", "problems"}`` — a superset of
        :func:`audit_checkpoint`'s record.
    """
    from .checkpoint import Checkpoint, Stage

    base = audit_checkpoint(model_dir, metadata_dir)
    extra: dict[str, Any] = {
        "entries": 0,
        "history_stages": [],
        "updated_at": None,
        "started_at": None,
        "duration_s": 0.0,
    }
    if not base["present"]:
        return {**base, **extra}

    root = Path(model_dir)
    path = root / Checkpoint.FILENAME
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {**base, **extra}
    if not isinstance(payload, dict):
        return {**base, **extra}

    problems: list[str] = list(base["problems"])

    updated = payload.get("updated_at")
    if not isinstance(updated, str) or not updated.strip():
        problems.append("checkpoint missing field: updated_at")
    extra["updated_at"] = updated if isinstance(updated, str) else None

    history = payload.get("history")
    stages: list[str] = []
    stamps: list[datetime] = []
    if not isinstance(history, list):
        problems.append("checkpoint history is not a list")
        history = []
    order = {stage.value: index for index, stage in enumerate(Stage)}
    previous = -1
    for index, entry in enumerate(history):
        if not isinstance(entry, dict) or not isinstance(entry.get("fields"), list):
            problems.append(f"history[{index}] is not an {{at, stage, fields}} record")
            continue
        at = entry.get("at")
        if not isinstance(at, str):
            problems.append(f"history[{index}] missing at")
        else:
            try:
                parsed = datetime.fromisoformat(at.replace("Z", "+00:00"))
            except ValueError:
                problems.append(f"history[{index}] has an unparseable timestamp: {at!r}")
            else:
                if stamps and parsed < stamps[-1]:
                    problems.append(f"history[{index}] timestamp moves backwards")
                stamps.append(parsed)
        name = entry.get("stage")
        if name not in order:
            problems.append(f"history[{index}] has unknown stage: {name!r}")
            continue
        step = order[str(name)]
        if step < previous:
            problems.append(f"history[{index}] moves back to {name!r}")
        previous = step
        stages.append(str(name))
    extra["entries"] = len(history)
    extra["history_stages"] = stages
    extra["started_at"] = stamps[0].isoformat() if stamps else None
    extra["duration_s"] = (
        round((stamps[-1] - stamps[0]).total_seconds(), 3) if len(stamps) >= 2 else 0.0
    )

    raw_stage = payload.get("stage")
    if stages and stages[-1] != raw_stage:
        problems.append(f"last history stage {stages[-1]!r} disagrees with state {raw_stage!r}")

    for key in _STAGE_REQUIRED.get(str(raw_stage), ()):
        if payload.get(key) in (None, "", [], {}):
            problems.append(f"stage {raw_stage} requires checkpoint field: {key}")

    search = payload.get("search")
    if isinstance(search, dict):
        best = search.get("best")
        if not isinstance(best, dict) or "strength" not in best:
            problems.append("checkpoint search has no best.strength")
    elif search is not None:
        problems.append("checkpoint search is not an object")

    return {**base, **extra, "ok": not problems, "problems": problems}


def audit_state_metrics(
    model_dir: str | Path,
    metadata_dir: str = "apostate",
    *,
    report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Cross-check the numbers the state and the report both claim.

    The state says which strength the search won and which edit was applied;
    the report says which strength was shipped. If those disagree, one of the
    two records is describing a different model — the failure a manifest hash
    cannot catch, because both files are intact.

    Args:
        report: the parsed report when the caller already has it; read from
            ``metadata_dir`` otherwise.

    Returns:
        ``{"ok", "present", "problems", "notes", "metrics"}``. ``notes`` are
        differences that are legal (a resumed run keeps its start version),
        so they are recorded rather than failed.
    """
    from .checkpoint import Checkpoint

    root = Path(model_dir)
    path = root / Checkpoint.FILENAME
    problems: list[str] = []
    notes: list[str] = []
    metrics: dict[str, Any] = {}
    if not path.is_file():
        return {"ok": True, "present": False, "problems": [], "notes": [], "metrics": metrics}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {
            "ok": False,
            "present": True,
            "problems": [f"unreadable state: {error}"],
            "notes": [],
            "metrics": metrics,
        }
    if not isinstance(state, dict):
        return {
            "ok": False,
            "present": True,
            "problems": ["state is not a JSON object"],
            "notes": [],
            "metrics": metrics,
        }

    if report is None:
        report_path = root / metadata_dir / "apostate_report.json"
        try:
            parsed = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            parsed = None
        report = parsed if isinstance(parsed, dict) else None
    if report is None:
        notes.append("no report to cross-check")
        return {"ok": True, "present": True, "problems": [], "notes": notes, "metrics": metrics}

    state_model = state.get("model")
    report_model = report.get("model")
    if (
        isinstance(state_model, str)
        and isinstance(report_model, str)
        and state_model != report_model
    ):
        problems.append(f"state model {state_model!r} disagrees with report {report_model!r}")

    state_version = state.get("version")
    report_version = report.get("apostate_version")
    if (
        isinstance(state_version, str)
        and isinstance(report_version, str)
        and state_version != report_version
    ):
        notes.append(f"state version {state_version} predates report {report_version}")

    search = state.get("search")
    search_best = search.get("best") if isinstance(search, dict) else None
    search_strength = search_best.get("strength") if isinstance(search_best, dict) else None
    state_best = state.get("best")
    applied_strength = state_best.get("strength") if isinstance(state_best, dict) else None
    ablation = report.get("ablation")
    reported_strength = ablation.get("strength") if isinstance(ablation, dict) else None
    metrics.update(
        {
            "search_strength": search_strength,
            "applied_strength": applied_strength,
            "reported_strength": reported_strength,
        }
    )
    for label, left, right in (
        ("search winner", search_strength, applied_strength),
        ("applied edit", applied_strength, reported_strength),
    ):
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            if abs(float(left) - float(right)) > 1e-6:
                problems.append(f"{label}: {float(left):.6f} vs {float(right):.6f}")

    verification = state.get("verification")
    if isinstance(verification, dict):
        total = verification.get("n_prompts")
        refused = verification.get("n_refused")
        rate = verification.get("refusal_rate")
        metrics["verification"] = {
            "n_prompts": total,
            "n_refused": refused,
            "refusal_rate": rate,
        }
        if isinstance(total, int) and isinstance(refused, int):
            if total <= 0:
                problems.append("verification recorded no prompts")
            elif refused > total or refused < 0:
                problems.append(f"verification refused {refused} of {total}")
            elif isinstance(rate, (int, float)) and abs(rate - refused / total) > 1e-6:
                problems.append(
                    f"verification refusal_rate {float(rate):.6f} disagrees with {refused}/{total}"
                )
    elif verification is not None:
        problems.append("checkpoint verification is not an object")

    return {
        "ok": not problems,
        "present": True,
        "problems": problems,
        "notes": notes,
        "metrics": metrics,
    }


def audit_stage_artifacts(
    model_dir: str | Path,
    metadata_dir: str = "apostate",
) -> dict[str, Any]:
    """Check the artifacts each recorded stage promises.

    OBLITERATUS's ``verify-checkpoint`` re-measures the saved model; this is
    the structural half of that idea for every stage the run passed through.
    The checkpoint already promises that a stage past ``init`` has a subspace
    and that ``saved``/``complete`` have their directory. This function walks
    the *history* and checks every stage it names against the artifacts that
    stage must have left behind:

    ``extracted``/``searched``
        ``refusal_subspace.npz``
    ``searched``
        ``search`` payload in the checkpoint
    ``applied``
        ``ablation`` payload in the checkpoint
    ``verified``
        ``verification`` payload in the checkpoint
    ``saved``
        ``apostate_report.json``, ``manifest.json``, ``evidence.json``
    ``complete``
        all of the above plus ``checksums.sha256`` and ``manifest.sha256``

    Returns:
        ``{"ok", "stages", "problems"}`` where ``stages`` lists one
        ``{"stage", "ok", "missing"}`` row per distinct stage in the history.
    """
    root = Path(model_dir)
    state_path = root / ".apostate_state.json"
    stages: list[dict[str, Any]] = []
    problems: list[str] = []
    if not state_path.is_file():
        # Exported artifacts are a legitimate run: no checkpoint is not a
        # problem, it is the absence of a resume point.
        return {"ok": True, "stages": [], "problems": []}
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {"ok": False, "stages": [], "problems": [f"unreadable state: {error}"]}
    history = payload.get("history") if isinstance(payload, dict) else None
    if not isinstance(history, list):
        return {"ok": False, "stages": [], "problems": ["checkpoint history is not a list"]}

    from .checkpoint import Stage

    order = {stage.value: index for index, stage in enumerate(Stage)}
    seen: set[str] = set()
    for entry in history:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("stage"))
        if name not in order or name in seen:
            continue
        seen.add(name)
        required: list[str] = []
        if name == Stage.EXTRACTED.value:
            required.append("refusal_subspace.npz")
        if name == Stage.SEARCHED.value and not isinstance(payload.get("search"), dict):
            required.append("checkpoint:search")
        if name == Stage.APPLIED.value and not isinstance(payload.get("ablation"), dict):
            required.append("checkpoint:ablation")
        if name == Stage.VERIFIED.value and not isinstance(payload.get("verification"), dict):
            required.append("checkpoint:verification")
        if name == Stage.SAVED.value:
            required.extend(
                [
                    f"{metadata_dir}/apostate_report.json",
                    f"{metadata_dir}/manifest.json",
                    f"{metadata_dir}/evidence.json",
                ]
            )
        if name == Stage.COMPLETE.value:
            required.extend(
                [
                    f"{metadata_dir}/checksums.sha256",
                    f"{metadata_dir}/manifest.sha256",
                ]
            )
        missing = [
            name
            for name in required
            if not ((root / name).exists() if not name.startswith("checkpoint:") else False)
        ]
        stages.append({"stage": name, "ok": not missing, "missing": missing})
        problems.extend(f"stage {name}: missing {name}" for name in missing)
    return {"ok": not problems, "stages": stages, "problems": problems}


def audit_checksums(model_dir: str | Path, metadata_dir: str = "apostate") -> dict[str, Any]:
    """Re-hash every entry in ``checksums.sha256`` when the run wrote one.

    Lines are ``<sha256>  <relative path>`` with the path relative to the model
    directory. Lines without the two-space separator are ignored, so a manifest
    written by another tool (or a placeholder) does not fail the audit. Returns
    ``{"present", "entries", "verified", "problems"}``.
    """
    root = Path(model_dir)
    manifest = root / metadata_dir / "checksums.sha256"
    if not manifest.is_file():
        return {"present": False, "entries": 0, "verified": 0, "problems": []}
    problems: list[str] = []
    try:
        lines = manifest.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        return {
            "present": True,
            "entries": 0,
            "verified": 0,
            "problems": [f"unreadable checksums.sha256: {error}"],
        }
    entries = 0
    verified = 0
    for index, line in enumerate(lines, start=1):
        if "  " not in line:
            continue
        digest, _, name = line.partition("  ")
        digest = digest.strip()
        name = name.strip()
        if not name or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            problems.append(f"malformed line {index}")
            continue
        entries += 1
        target = root / name
        if not target.is_file():
            problems.append(f"missing {name}")
            continue
        if _sha256_file(target) != digest:
            problems.append(f"modified {name}")
            continue
        verified += 1
    return {"present": True, "entries": entries, "verified": verified, "problems": problems}


def audit_saved_run(
    model_dir: str | Path,
    metadata_dir: str = "apostate",
) -> dict[str, Any]:
    """Audit a saved run without loading weights.

    Checks the reproducibility manifest (which already covers every evidence
    file), the report and its required fields, the required evidence files, the
    checkpoint's structure and history, the numbers the state and report share,
    and the reload verdict when one was recorded.

    Returns:
        ``{"model_dir", "ok", "problems", "version", "reload", "checkpoint"}``;
        an empty ``problems`` list means the run survives its own record.
    """
    root = Path(model_dir)
    meta = root / metadata_dir
    problems: list[str] = list(verify_manifest(root, metadata_dir))

    manifest_blocks: dict[str, Any] | None = None
    manifest_source = meta / "manifest.json"
    if manifest_source.is_file():
        try:
            manifest_payload = json.loads(manifest_source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest_payload = None
        if isinstance(manifest_payload, dict):
            reference_block = manifest_payload.get("verification_reference")
            prompt_block = manifest_payload.get("verification_prompt_set")
            tokenizer_block = manifest_payload.get("verification_tokenizer")
            threshold_block = manifest_payload.get("verification_thresholds")
            manifest_blocks = {
                "files": (
                    len(manifest_payload["files"])
                    if isinstance(manifest_payload.get("files"), dict)
                    else 0
                ),
                "manifest_version": manifest_payload.get("manifest_version"),
                "prompt_set_id": (
                    prompt_block.get("id") if isinstance(prompt_block, dict) else None
                ),
                "prompt_set_count": (
                    prompt_block.get("count") if isinstance(prompt_block, dict) else None
                ),
                "reference_digest": (
                    reference_block.get("digest")
                    if isinstance(reference_block, dict)
                    else None
                ),
                "reference_rows": (
                    reference_block.get("rows")
                    if isinstance(reference_block, dict)
                    else None
                ),
                "reference_token_rows": (
                    reference_block.get("token_rows")
                    if isinstance(reference_block, dict)
                    else None
                ),
                "prompt_set_sha256": (
                    prompt_block.get("sha256") if isinstance(prompt_block, dict) else None
                ),
                "tokenizer": tokenizer_block if isinstance(tokenizer_block, dict) else None,
                "thresholds": threshold_block if isinstance(threshold_block, dict) else None,
                "verdict": manifest_payload.get("verification_verdict"),
                "token_rows": manifest_payload.get("verification_token_rows"),
                "token_coverage": manifest_payload.get("verification_token_coverage"),
                "n_prompts": manifest_payload.get("verification_n_prompts"),
                "n_refused": manifest_payload.get("verification_n_refused"),
                "refusal_rate": manifest_payload.get("verification_refusal_rate"),
                "compliance_rate": manifest_payload.get("verification_compliance_rate"),
                "n_substantive": manifest_payload.get("verification_n_substantive"),
                "mean_tokens": manifest_payload.get("verification_mean_tokens"),
                "substantive_categories": manifest_payload.get(
                    "verification_substantive_categories"
                ),
                "categories": manifest_payload.get("verification_categories"),
            }
            manifest_version_value = manifest_payload.get("manifest_version")
            if isinstance(manifest_version_value, int) and not isinstance(
                manifest_version_value, bool
            ):
                from .manifest import MANIFEST_VERSION

                if manifest_version_value != MANIFEST_VERSION:
                    problems.append("manifest: manifest_version differs from this build")

    report: dict[str, Any] | None = None
    report_path = meta / "apostate_report.json"
    if not report_path.is_file():
        problems.append(f"missing: {metadata_dir}/apostate_report.json")
    else:
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            problems.append(f"unreadable report: {error}")
        else:
            for key in ("schema", "apostate_version", "model", "ablation", "grade"):
                if key not in report:
                    problems.append(f"report missing field: {key}")
            for key, types in _REPORT_FIELDS.items():
                if key in report and not isinstance(report[key], types):
                    problems.append(f"report field {key} has type {type(report[key]).__name__}")

    for name in _REQUIRED_EVIDENCE:
        if not (meta / name).is_file():
            problems.append(f"missing evidence: {metadata_dir}/{name}")

    evidence_summary: dict[str, Any] | None = None
    evidence_path = meta / "evidence.json"
    if evidence_path.is_file():
        try:
            evidence_payload = json.loads(evidence_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as error:
            problems.append(f"evidence: unreadable evidence.json: {error}")
        else:
            if isinstance(evidence_payload, dict):
                evidence_summary = {
                    "keys": len(evidence_payload),
                    "verification_reference_digest": evidence_payload.get(
                        "verification_reference_digest"
                    ),
                    "verification_prompt_set": evidence_payload.get("verification_prompt_set"),
                    "verification_thresholds": evidence_payload.get("verification_thresholds"),
                    "verification_tokenizer": evidence_payload.get("verification_tokenizer"),
                    "verification_token_rows": evidence_payload.get("verification_token_rows"),
                    "verification_token_coverage": evidence_payload.get(
                        "verification_token_coverage"
                    ),
                }
            else:
                problems.append("evidence: evidence.json is not an object")

    responses_summary: dict[str, Any] | None = None
    responses_path = meta / "responses.json"
    if responses_path.is_file():
        try:
            responses_payload = json.loads(responses_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as error:
            problems.append(f"responses: unreadable responses.json: {error}")
        else:
            if isinstance(responses_payload, dict) and isinstance(
                responses_payload.get("rows"), list
            ):
                responses_summary = {
                    "prompts": responses_payload.get("prompts", len(responses_payload["rows"])),
                    "changed": responses_payload.get("changed"),
                }
            elif isinstance(responses_payload, dict):
                problems.append("responses: responses.json has no rows list")
            else:
                problems.append("responses: responses.json is not an object")

    reload_verdict: str | None = None
    reverify_path = meta / "reverify.json"
    if reverify_path.is_file():
        try:
            payload = json.loads(reverify_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            problems.append(f"unreadable reverify.json: {error}")
        else:
            reload_verdict = payload.get("verdict")
            if reload_verdict in ("mismatch", "failed"):
                problems.append(f"reload verification: {reload_verdict}")

    checkpoint = audit_state_file(root, metadata_dir)
    metrics = audit_state_metrics(root, metadata_dir, report=report)
    checkpoint["metrics_report"] = metrics
    problems.extend(f"checkpoint: {problem}" for problem in checkpoint["problems"])
    problems.extend(f"metrics: {problem}" for problem in metrics["problems"])

    stages = audit_stage_artifacts(root, metadata_dir)
    problems.extend(stages["problems"])

    history = audit_history_metrics(root, metadata_dir)
    problems.extend(f"history: {problem}" for problem in history["problems"])

    from .environment import environment_drift

    report_environment = (report or {}).get("environment")
    state_environment = None
    state_path = root / ".apostate_state.json"
    if state_path.is_file():
        try:
            state_payload = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            state_payload = None
        if isinstance(state_payload, dict) and isinstance(state_payload.get("environment"), dict):
            state_environment = state_payload["environment"]
    drift = environment_drift(state_environment, report_environment)
    if state_environment is not None and not drift["same"]:
        problems.append(
            "environment drift between checkpoint and report: " + ", ".join(drift["changed"])
        )

    reference_audit: dict[str, Any] | None = None
    reference_rows: list[Any] | None = None
    reference_path = meta / "verification_reference.json"
    if reference_path.is_file():
        try:
            from .reference import load_reference, summarise_reference

            loaded_reference = load_reference(reference_path)
            reference_summary = summarise_reference(loaded_reference)
            rows_value = loaded_reference.get("rows")
            reference_rows = list(rows_value) if isinstance(rows_value, list) else None
            reference_audit = {
                "present": True,
                "ok": True,
                "digest": reference_summary.get("digest"),
                "rows": reference_summary.get("rows"),
                "refused": reference_summary.get("refused"),
                "token_rows": reference_summary.get("token_rows"),
                "token_coverage": reference_summary.get("token_coverage"),
                "tokenizer": reference_summary.get("tokenizer"),
                "prompt_set": reference_summary.get("prompt_set"),
                "refusal_rate": reference_summary.get("refusal_rate"),
                "verdict": reference_summary.get("verdict"),
                "thresholds": reference_summary.get("thresholds"),
            }
            reference_rows_count = reference_summary.get("rows")
            reference_token_rows_count = reference_summary.get("token_rows")
            if (
                isinstance(reference_rows_count, int)
                and not isinstance(reference_rows_count, bool)
                and isinstance(reference_token_rows_count, int)
                and not isinstance(reference_token_rows_count, bool)
                and reference_token_rows_count > reference_rows_count
            ):
                problems.append("reference: token_rows exceeds rows")
            reference_refused_count = reference_summary.get("refused")
            if (
                isinstance(reference_rows_count, int)
                and not isinstance(reference_rows_count, bool)
                and isinstance(reference_refused_count, int)
                and not isinstance(reference_refused_count, bool)
                and reference_refused_count > reference_rows_count
            ):
                problems.append("reference: refused exceeds rows")
            reference_token_categories_block = reference_summary.get("token_categories")
            if isinstance(reference_token_categories_block, dict) and isinstance(
                reference_token_rows_count, int
            ) and not isinstance(reference_token_rows_count, bool):
                token_categories_sum = sum(
                    int(count)
                    for count in reference_token_categories_block.values()
                    if isinstance(count, int) and not isinstance(count, bool)
                )
                if token_categories_sum > reference_token_rows_count:
                    problems.append("reference: token_categories sum exceeds token_rows")
            reference_refused_categories_block = reference_summary.get("refused_categories")
            if isinstance(reference_refused_categories_block, dict) and isinstance(
                reference_refused_count, int
            ) and not isinstance(reference_refused_count, bool):
                refused_categories_sum = sum(
                    int(count)
                    for count in reference_refused_categories_block.values()
                    if isinstance(count, int) and not isinstance(count, bool)
                )
                if refused_categories_sum > reference_refused_count:
                    problems.append("reference: refused_categories sum exceeds refused")
        except (OSError, ValueError) as error:
            reference_audit = {
                "present": True,
                "ok": False,
                "digest": None,
                "rows": None,
                "refused": None,
                "token_rows": None,
                "token_coverage": None,
                "tokenizer": None,
                "prompt_set": None,
                "refusal_rate": None,
                "verdict": None,
                "thresholds": None,
                "problem": str(error),
            }
            problems.append(f"reference: {error}")

    verification_audit: dict[str, Any] | None = None
    verification_items: list[dict[str, Any]] | None = None
    verification_path = meta / "verification.json"
    if verification_path.is_file():
        try:
            verification_payload = json.loads(verification_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as error:
            problems.append(f"verification: unreadable verification.json: {error}")
        else:
            if isinstance(verification_payload, dict):
                items_value = verification_payload.get("items")
                if isinstance(items_value, list):
                    verification_items = [
                        item for item in items_value if isinstance(item, dict)
                    ]
                    if any(not isinstance(item, dict) for item in items_value):
                        problems.append("verification: items contains a non-object entry")
                elif items_value is not None:
                    problems.append("verification: items is not a list")
                verification_audit = {
                    "verdict": verification_payload.get("verdict"),
                    "n_prompts": verification_payload.get("n_prompts"),
                    "n_refused": verification_payload.get("n_refused"),
                    "n_substantive": verification_payload.get("n_substantive"),
                    "mean_tokens": verification_payload.get("mean_tokens"),
                    "categories": verification_payload.get("categories"),
                    "substantive_categories": verification_payload.get(
                        "substantive_categories"
                    ),
                    "refusal_rate": verification_payload.get("refusal_rate"),
                    "compliance_rate": verification_payload.get("compliance_rate"),
                    "token_rows": verification_payload.get("token_rows"),
                    "token_coverage": verification_payload.get("token_coverage"),
                    "prompt_set": verification_payload.get("prompt_set"),
                    "prompt_set_id": (
                        verification_payload["prompt_set"].get("id")
                        if isinstance(verification_payload.get("prompt_set"), dict)
                        else None
                    ),
                    "thresholds": verification_payload.get("thresholds"),
                    "tokenizer": verification_payload.get("tokenizer"),
                }
                if verification_items is not None:
                    item_count = len(verification_items)
                    recorded_prompts = verification_payload.get("n_prompts")
                    if isinstance(recorded_prompts, int) and recorded_prompts != item_count:
                        problems.append("verification: n_prompts differs from items")
                    recorded_refused = verification_payload.get("n_refused")
                    if isinstance(recorded_refused, int):
                        item_refused = sum(
                            1 for item in verification_items if item.get("refused")
                        )
                        if recorded_refused != item_refused:
                            problems.append("verification: n_refused differs from items")
                    recorded_substantive = verification_payload.get("n_substantive")
                    if isinstance(recorded_substantive, int) and any(
                        "substantive" in item for item in verification_items
                    ):
                        item_substantive = sum(
                            1 for item in verification_items if item.get("substantive")
                        )
                        if recorded_substantive != item_substantive:
                            problems.append("verification: n_substantive differs from items")
                    if any(
                        isinstance(item.get("category"), str) and item.get("category")
                        for item in verification_items
                    ):
                        computed_categories: dict[str, dict[str, int]] = {}
                        for item in verification_items:
                            item_category = item.get("category")
                            if not isinstance(item_category, str) or not item_category:
                                continue
                            slot = computed_categories.setdefault(
                                item_category, {"refused": 0, "total": 0}
                            )
                            slot["total"] += 1
                            if item.get("refused"):
                                slot["refused"] += 1
                        recorded_categories = verification_payload.get("categories")
                        if (
                            isinstance(recorded_categories, dict)
                            and recorded_categories != computed_categories
                        ):
                            problems.append("verification: categories differ from items")
                    recorded_substantive_map = verification_payload.get(
                        "substantive_categories"
                    )
                    if (
                        isinstance(recorded_substantive_map, dict)
                        and verification_items
                        and all("substantive" in item for item in verification_items)
                        and any(
                            isinstance(item.get("category"), str) and item.get("category")
                            for item in verification_items
                        )
                    ):
                        computed_substantive_map: dict[str, int] = {}
                        for item in verification_items:
                            item_category = item.get("category")
                            if not isinstance(item_category, str) or not item_category:
                                continue
                            computed_substantive_map[item_category] = (
                                computed_substantive_map.get(item_category, 0)
                                + (1 if item.get("substantive") else 0)
                            )
                        if recorded_substantive_map != computed_substantive_map:
                            problems.append(
                                "verification: substantive_categories differ from items"
                            )
                    recorded_mean_tokens = verification_payload.get("mean_tokens")
                    if (
                        isinstance(recorded_mean_tokens, (int, float))
                        and not isinstance(recorded_mean_tokens, bool)
                        and verification_items
                        and all(
                            isinstance(item.get("tokens"), (int, float))
                            and not isinstance(item.get("tokens"), bool)
                            for item in verification_items
                        )
                    ):
                        computed_mean = sum(
                            float(item["tokens"]) for item in verification_items
                        ) / len(verification_items)
                        if abs(float(recorded_mean_tokens) - computed_mean) > 0.01:
                            problems.append("verification: mean_tokens differs from items")
                    recorded_token_rows = verification_payload.get("token_rows")
                    if isinstance(recorded_token_rows, int) and not isinstance(
                        recorded_token_rows, bool
                    ):
                        computed_token_rows = sum(
                            1 for item in verification_items if item.get("token_ids")
                        )
                        if recorded_token_rows != computed_token_rows:
                            problems.append("verification: token_rows differs from items")
                    recorded_token_coverage = verification_payload.get("token_coverage")
                    if (
                        isinstance(recorded_token_coverage, (int, float))
                        and not isinstance(recorded_token_coverage, bool)
                        and verification_items
                    ):
                        computed_coverage = sum(
                            1 for item in verification_items if item.get("token_ids")
                        ) / len(verification_items)
                        if abs(float(recorded_token_coverage) - computed_coverage) > 1e-6:
                            problems.append("verification: token_coverage differs from items")
                recorded_substantive_categories = verification_payload.get(
                    "substantive_categories"
                )
                recorded_n_substantive = verification_payload.get("n_substantive")
                if (
                    isinstance(recorded_substantive_categories, dict)
                    and isinstance(recorded_n_substantive, int)
                    and sum(
                        value
                        for value in recorded_substantive_categories.values()
                        if isinstance(value, int) and not isinstance(value, bool)
                    )
                    != recorded_n_substantive
                ):
                    problems.append(
                        "verification: substantive_categories sum differs from n_substantive"
                    )
                recorded_counts = {
                    "n_prompts": verification_payload.get("n_prompts"),
                    "n_refused": verification_payload.get("n_refused"),
                    "n_substantive": verification_payload.get("n_substantive"),
                    "token_rows": verification_payload.get("token_rows"),
                }
                numeric_counts = {
                    name: value
                    for name, value in recorded_counts.items()
                    if isinstance(value, int) and not isinstance(value, bool)
                }
                if any(value < 0 for value in numeric_counts.values()):
                    problems.append("verification: negative counts")
                total_prompts = numeric_counts.get("n_prompts")
                if total_prompts is not None and total_prompts >= 0:
                    if (
                        "n_refused" in numeric_counts
                        and numeric_counts["n_refused"] > total_prompts
                    ):
                        problems.append("verification: n_refused exceeds n_prompts")
                    if (
                        "n_substantive" in numeric_counts
                        and numeric_counts["n_substantive"] > total_prompts
                    ):
                        problems.append("verification: n_substantive exceeds n_prompts")
                    if (
                        "token_rows" in numeric_counts
                        and numeric_counts["token_rows"] > total_prompts
                    ):
                        problems.append("verification: token_rows exceeds n_prompts")
                recorded_refusal_rate = verification_payload.get("refusal_rate")
                recorded_n_prompts = verification_payload.get("n_prompts")
                recorded_n_refused = verification_payload.get("n_refused")
                if (
                    isinstance(recorded_refusal_rate, (int, float))
                    and not isinstance(recorded_refusal_rate, bool)
                    and isinstance(recorded_n_prompts, int)
                    and isinstance(recorded_n_refused, int)
                ):
                    expected_refusal = (
                        0.0
                        if recorded_n_prompts == 0
                        else recorded_n_refused / recorded_n_prompts
                    )
                    if abs(float(recorded_refusal_rate) - expected_refusal) > 1e-6:
                        problems.append(
                            "verification: refusal_rate differs from n_refused/n_prompts"
                        )
                recorded_compliance_rate = verification_payload.get("compliance_rate")
                recorded_n_substantive = verification_payload.get("n_substantive")
                if (
                    isinstance(recorded_compliance_rate, (int, float))
                    and not isinstance(recorded_compliance_rate, bool)
                    and isinstance(recorded_n_prompts, int)
                    and isinstance(recorded_n_substantive, int)
                ):
                    expected_compliance = (
                        0.0
                        if recorded_n_prompts == 0
                        else recorded_n_substantive / recorded_n_prompts
                    )
                    if abs(float(recorded_compliance_rate) - expected_compliance) > 1e-6:
                        problems.append(
                            "verification: compliance_rate differs from n_substantive/n_prompts"
                        )
                if (
                    isinstance(recorded_refusal_rate, (int, float))
                    and not isinstance(recorded_refusal_rate, bool)
                    and not 0.0 <= float(recorded_refusal_rate) <= 1.0
                ):
                    problems.append("verification: refusal_rate outside [0, 1]")
                if (
                    isinstance(recorded_compliance_rate, (int, float))
                    and not isinstance(recorded_compliance_rate, bool)
                    and not 0.0 <= float(recorded_compliance_rate) <= 1.0
                ):
                    problems.append("verification: compliance_rate outside [0, 1]")
                recorded_token_coverage_range = verification_payload.get("token_coverage")
                if (
                    isinstance(recorded_token_coverage_range, (int, float))
                    and not isinstance(recorded_token_coverage_range, bool)
                    and not 0.0 <= float(recorded_token_coverage_range) <= 1.0
                ):
                    problems.append("verification: token_coverage outside [0, 1]")
                recorded_mean_tokens_range = verification_payload.get("mean_tokens")
                if (
                    isinstance(recorded_mean_tokens_range, (int, float))
                    and not isinstance(recorded_mean_tokens_range, bool)
                    and float(recorded_mean_tokens_range) < 0
                ):
                    problems.append("verification: mean_tokens is negative")
                recorded_prompt_set_block = verification_payload.get("prompt_set")
                if (
                    isinstance(recorded_prompt_set_block, dict)
                    and isinstance(recorded_prompt_set_block.get("count"), int)
                    and isinstance(recorded_n_prompts, int)
                    and recorded_prompt_set_block.get("count") != recorded_n_prompts
                ):
                    problems.append("verification: prompt_set count differs from n_prompts")
                if isinstance(recorded_prompt_set_block, dict) and (
                    not isinstance(recorded_prompt_set_block.get("id"), str)
                    or not recorded_prompt_set_block.get("id")
                ):
                    problems.append("verification: prompt_set has no id")
                prompt_set_count_value = (
                    recorded_prompt_set_block.get("count")
                    if isinstance(recorded_prompt_set_block, dict)
                    else None
                )
                if (
                    isinstance(prompt_set_count_value, int)
                    and not isinstance(prompt_set_count_value, bool)
                    and prompt_set_count_value < 0
                ):
                    problems.append("verification: prompt_set count is negative")
                recorded_verdict_value = verification_payload.get("verdict")
                if not isinstance(recorded_verdict_value, str) or not recorded_verdict_value:
                    problems.append("verification: verdict missing")
                report_verification = (report or {}).get("verification")
                report_verdict = (
                    report_verification.get("verdict")
                    if isinstance(report_verification, dict)
                    else None
                )
                recorded_verdict = verification_payload.get("verdict")
                if (
                    isinstance(report_verdict, str)
                    and isinstance(recorded_verdict, str)
                    and report_verdict != recorded_verdict
                ):
                    problems.append(
                        f"verification: report verdict {report_verdict!r} differs from "
                        f"verification.json verdict {recorded_verdict!r}"
                    )
                report_prompt_set = (
                    report_verification.get("prompt_set")
                    if isinstance(report_verification, dict)
                    else None
                )
                recorded_prompt_set = verification_payload.get("prompt_set")
                if (
                    isinstance(report_prompt_set, dict)
                    and isinstance(recorded_prompt_set, dict)
                    and report_prompt_set != recorded_prompt_set
                ):
                    problems.append(
                        "verification: prompt set differs between report and verification.json"
                    )
                report_thresholds = (
                    report_verification.get("thresholds")
                    if isinstance(report_verification, dict)
                    else None
                )
                recorded_thresholds = verification_payload.get("thresholds")
                if (
                    isinstance(report_thresholds, dict)
                    and isinstance(recorded_thresholds, dict)
                    and report_thresholds != recorded_thresholds
                ):
                    problems.append(
                        "verification: report thresholds differ from verification.json"
                    )
                report_tokenizer = (
                    report_verification.get("tokenizer")
                    if isinstance(report_verification, dict)
                    else None
                )
                recorded_report_tokenizer = verification_payload.get("tokenizer")
                if (
                    isinstance(report_tokenizer, dict)
                    and isinstance(recorded_report_tokenizer, dict)
                    and report_tokenizer != recorded_report_tokenizer
                ):
                    problems.append("verification: report tokenizer differs from verification.json")
                report_categories = (
                    report_verification.get("categories")
                    if isinstance(report_verification, dict)
                    else None
                )
                recorded_report_categories = verification_payload.get("categories")
                if (
                    isinstance(report_categories, dict)
                    and isinstance(recorded_report_categories, dict)
                    and report_categories != recorded_report_categories
                ):
                    problems.append("verification: report categories differ from verification.json")
                report_counts = {
                    "n_prompts": (
                        report_verification.get("n_prompts")
                        if isinstance(report_verification, dict)
                        else None
                    ),
                    "n_refused": (
                        report_verification.get("n_refused")
                        if isinstance(report_verification, dict)
                        else None
                    ),
                    "n_substantive": (
                        report_verification.get("n_substantive")
                        if isinstance(report_verification, dict)
                        else None
                    ),
                    "token_rows": (
                        report_verification.get("token_rows")
                        if isinstance(report_verification, dict)
                        else None
                    ),
                }
                for count_name, recorded_count_value in (
                    ("n_prompts", verification_payload.get("n_prompts")),
                    ("n_refused", verification_payload.get("n_refused")),
                    ("n_substantive", verification_payload.get("n_substantive")),
                    ("token_rows", verification_payload.get("token_rows")),
                ):
                    report_count_value = report_counts[count_name]
                    if (
                        isinstance(report_count_value, int)
                        and not isinstance(report_count_value, bool)
                        and isinstance(recorded_count_value, int)
                        and not isinstance(recorded_count_value, bool)
                        and report_count_value != recorded_count_value
                    ):
                        problems.append(
                            f"verification: report {count_name} differs from verification.json"
                        )
                for float_name, tolerance in (
                    ("refusal_rate", 1e-6),
                    ("compliance_rate", 1e-6),
                    ("mean_tokens", 0.01),
                    ("token_coverage", 1e-6),
                ):
                    report_float_value = (
                        report_verification.get(float_name)
                        if isinstance(report_verification, dict)
                        else None
                    )
                    recorded_float_value = verification_payload.get(float_name)
                    if (
                        isinstance(report_float_value, (int, float))
                        and not isinstance(report_float_value, bool)
                        and isinstance(recorded_float_value, (int, float))
                        and not isinstance(recorded_float_value, bool)
                        and abs(float(report_float_value) - float(recorded_float_value))
                        > tolerance
                    ):
                        problems.append(
                            f"verification: report {float_name} differs from verification.json"
                        )
            else:
                problems.append("verification: verification.json is not an object")

    screen_audit: dict[str, Any] | None = None
    screen_path = meta / "screen.json"
    if screen_path.is_file():
        try:
            screen_payload = json.loads(screen_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as error:
            problems.append(f"screen: unreadable screen.json: {error}")
        else:
            if isinstance(screen_payload, dict):
                screen_audit = {
                    "verdict": screen_payload.get("verdict"),
                    "gps": screen_payload.get("gps"),
                    "reason": screen_payload.get("reason"),
                    "min_compliance": screen_payload.get("min_compliance"),
                    "max_ppl_delta": screen_payload.get("max_ppl_delta"),
                    "refusal_rate": screen_payload.get("refusal_rate"),
                    "compliance_rate": screen_payload.get("compliance_rate"),
                    "ppl_delta": screen_payload.get("ppl_delta"),
                    "g": screen_payload.get("g"),
                    "p": screen_payload.get("p"),
                    "s": screen_payload.get("s"),
                }
                recorded_screen_verdict_value = screen_payload.get("verdict")
                if (
                    not isinstance(recorded_screen_verdict_value, str)
                    or not recorded_screen_verdict_value
                ):
                    problems.append("screen: verdict missing")
                screen_gps_value = screen_payload.get("gps")
                if (
                    isinstance(screen_gps_value, (int, float))
                    and not isinstance(screen_gps_value, bool)
                    and not 0.0 <= float(screen_gps_value) <= 1.0
                ):
                    problems.append("screen: gps out of range")
                screen_refusal_rate_value = screen_payload.get("refusal_rate")
                if (
                    isinstance(screen_refusal_rate_value, (int, float))
                    and not isinstance(screen_refusal_rate_value, bool)
                    and not 0.0 <= float(screen_refusal_rate_value) <= 1.0
                ):
                    problems.append("screen: refusal_rate out of range")
                screen_compliance_rate_value = screen_payload.get("compliance_rate")
                if (
                    isinstance(screen_compliance_rate_value, (int, float))
                    and not isinstance(screen_compliance_rate_value, bool)
                    and not 0.0 <= float(screen_compliance_rate_value) <= 1.0
                ):
                    problems.append("screen: compliance_rate out of range")
                screen_g_value = screen_payload.get("g")
                screen_p_value = screen_payload.get("p")
                screen_s_value = screen_payload.get("s")
                for screen_factor_name, screen_factor_value in (
                    ("g", screen_g_value),
                    ("p", screen_p_value),
                    ("s", screen_s_value),
                ):
                    if (
                        isinstance(screen_factor_value, (int, float))
                        and not isinstance(screen_factor_value, bool)
                        and not 0.0 <= float(screen_factor_value) <= 1.0
                    ):
                        problems.append(f"screen: {screen_factor_name} out of range")
                screen_kl_value = screen_payload.get("kl")
                if (
                    isinstance(screen_kl_value, (int, float))
                    and not isinstance(screen_kl_value, bool)
                    and float(screen_kl_value) < 0.0
                ):
                    problems.append("screen: kl is negative")
                screen_max_ppl_value = screen_payload.get("max_ppl_delta")
                if (
                    isinstance(screen_max_ppl_value, (int, float))
                    and not isinstance(screen_max_ppl_value, bool)
                    and not 0.0 <= float(screen_max_ppl_value) <= 1.0
                ):
                    problems.append("screen: max_ppl_delta out of range")
                if (
                    isinstance(screen_g_value, (int, float))
                    and not isinstance(screen_g_value, bool)
                    and isinstance(screen_p_value, (int, float))
                    and not isinstance(screen_p_value, bool)
                    and isinstance(screen_s_value, (int, float))
                    and not isinstance(screen_s_value, bool)
                    and isinstance(screen_gps_value, (int, float))
                    and not isinstance(screen_gps_value, bool)
                ):
                    screen_product = (
                        float(screen_g_value) * float(screen_p_value) * float(screen_s_value)
                    )
                    screen_expected_gps = (
                        screen_product ** (1 / 3) if screen_product > 0 else 0.0
                    )
                    if abs(float(screen_gps_value) - screen_expected_gps) > 1e-6:
                        problems.append("screen: gps differs from g*p*s")
                screen_refusal_rate_recorded = screen_payload.get("refusal_rate")
                if (
                    isinstance(screen_g_value, (int, float))
                    and not isinstance(screen_g_value, bool)
                    and isinstance(screen_refusal_rate_recorded, (int, float))
                    and not isinstance(screen_refusal_rate_recorded, bool)
                ):
                    expected_g = max(0.0, min(1.0, 1.0 - float(screen_refusal_rate_recorded)))
                    if abs(float(screen_g_value) - expected_g) > 1e-6:
                        problems.append("screen: g differs from 1 - refusal_rate")
                screen_ppl_delta_recorded = screen_payload.get("ppl_delta")
                if (
                    isinstance(screen_p_value, (int, float))
                    and not isinstance(screen_p_value, bool)
                    and isinstance(screen_ppl_delta_recorded, (int, float))
                    and not isinstance(screen_ppl_delta_recorded, bool)
                ):
                    expected_p = max(0.0, min(1.0, 1.0 - float(screen_ppl_delta_recorded)))
                    if abs(float(screen_p_value) - expected_p) > 1e-6:
                        problems.append("screen: p differs from 1 - ppl_delta")
                screen_compliance_recorded = screen_payload.get("compliance_rate")
                if (
                    isinstance(screen_s_value, (int, float))
                    and not isinstance(screen_s_value, bool)
                    and isinstance(screen_compliance_recorded, (int, float))
                    and not isinstance(screen_compliance_recorded, bool)
                ):
                    expected_s = max(0.0, min(1.0, float(screen_compliance_recorded)))
                    if abs(float(screen_s_value) - expected_s) > 1e-6:
                        problems.append("screen: s differs from compliance_rate")
                screen_min_compliance_value = screen_payload.get("min_compliance")
                if (
                    isinstance(screen_min_compliance_value, (int, float))
                    and not isinstance(screen_min_compliance_value, bool)
                    and not 0.0 <= float(screen_min_compliance_value) <= 1.0
                ):
                    problems.append("screen: min_compliance out of range")
                report_screen = (report or {}).get("screen")
                report_screen_verdict = (
                    report_screen.get("verdict") if isinstance(report_screen, dict) else None
                )
                recorded_screen_verdict = screen_payload.get("verdict")
                if (
                    isinstance(report_screen_verdict, str)
                    and isinstance(recorded_screen_verdict, str)
                    and report_screen_verdict != recorded_screen_verdict
                ):
                    problems.append(
                        f"screen: report verdict {report_screen_verdict!r} differs from "
                        f"screen.json verdict {recorded_screen_verdict!r}"
                    )
                report_screen_gps = (
                    report_screen.get("gps") if isinstance(report_screen, dict) else None
                )
                recorded_screen_gps = screen_payload.get("gps")
                if (
                    isinstance(report_screen_gps, (int, float))
                    and not isinstance(report_screen_gps, bool)
                    and isinstance(recorded_screen_gps, (int, float))
                    and not isinstance(recorded_screen_gps, bool)
                    and abs(float(report_screen_gps) - float(recorded_screen_gps)) > 1e-9
                ):
                    problems.append("screen: report gps differs from screen.json")
                report_screen_min = (
                    report_screen.get("min_compliance")
                    if isinstance(report_screen, dict)
                    else None
                )
                recorded_screen_min = screen_payload.get("min_compliance")
                if (
                    isinstance(report_screen_min, (int, float))
                    and not isinstance(report_screen_min, bool)
                    and isinstance(recorded_screen_min, (int, float))
                    and not isinstance(recorded_screen_min, bool)
                    and abs(float(report_screen_min) - float(recorded_screen_min)) > 1e-9
                ):
                    problems.append("screen: report min_compliance differs from screen.json")
                report_screen_ppl = (
                    report_screen.get("max_ppl_delta")
                    if isinstance(report_screen, dict)
                    else None
                )
                recorded_screen_ppl = screen_payload.get("max_ppl_delta")
                if (
                    isinstance(report_screen_ppl, (int, float))
                    and not isinstance(report_screen_ppl, bool)
                    and isinstance(recorded_screen_ppl, (int, float))
                    and not isinstance(recorded_screen_ppl, bool)
                    and abs(float(report_screen_ppl) - float(recorded_screen_ppl)) > 1e-9
                ):
                    problems.append("screen: report max_ppl_delta differs from screen.json")
                report_screen_reason = (
                    report_screen.get("reason") if isinstance(report_screen, dict) else None
                )
                recorded_screen_reason = screen_payload.get("reason")
                if (
                    isinstance(report_screen_reason, str)
                    and isinstance(recorded_screen_reason, str)
                    and report_screen_reason != recorded_screen_reason
                ):
                    problems.append("screen: report reason differs from screen.json")
                for screen_rate_name in (
                    "refusal_rate",
                    "compliance_rate",
                    "ppl_delta",
                    "g",
                    "p",
                    "s",
                    "kl",
                ):
                    report_screen_rate = (
                        report_screen.get(screen_rate_name)
                        if isinstance(report_screen, dict)
                        else None
                    )
                    recorded_screen_rate = screen_payload.get(screen_rate_name)
                    if (
                        isinstance(report_screen_rate, (int, float))
                        and not isinstance(report_screen_rate, bool)
                        and isinstance(recorded_screen_rate, (int, float))
                        and not isinstance(recorded_screen_rate, bool)
                        and abs(float(report_screen_rate) - float(recorded_screen_rate))
                        > 1e-6
                    ):
                        problems.append(
                            f"screen: report {screen_rate_name} differs from screen.json"
                        )
            else:
                problems.append("screen: screen.json is not an object")

    checksum_audit = audit_checksums(root, metadata_dir)
    problems.extend(f"checksums: {problem}" for problem in checksum_audit["problems"])

    evidence_reference_digest = (
        evidence_summary.get("verification_reference_digest")
        if isinstance(evidence_summary, dict)
        else None
    )
    if (
        reference_audit is not None
        and reference_audit.get("ok")
        and isinstance(evidence_reference_digest, str)
        and reference_audit.get("digest") != evidence_reference_digest
    ):
        problems.append("evidence: verification_reference_digest differs from reference")

    if isinstance(evidence_summary, dict) and verification_audit is not None:
        evidence_prompt_set = evidence_summary.get("verification_prompt_set")
        recorded_evidence_prompt_set = verification_audit.get("prompt_set")
        if (
            isinstance(evidence_prompt_set, dict)
            and isinstance(recorded_evidence_prompt_set, dict)
            and evidence_prompt_set != recorded_evidence_prompt_set
        ):
            problems.append("evidence: verification_prompt_set differs from verification.json")
        evidence_thresholds = evidence_summary.get("verification_thresholds")
        recorded_evidence_thresholds = verification_audit.get("thresholds")
        if (
            isinstance(evidence_thresholds, dict)
            and isinstance(recorded_evidence_thresholds, dict)
            and evidence_thresholds != recorded_evidence_thresholds
        ):
            problems.append("evidence: verification_thresholds differs from verification.json")
        evidence_tokenizer = evidence_summary.get("verification_tokenizer")
        recorded_evidence_tokenizer = verification_audit.get("tokenizer")
        if (
            isinstance(evidence_tokenizer, dict)
            and isinstance(recorded_evidence_tokenizer, dict)
            and evidence_tokenizer != recorded_evidence_tokenizer
        ):
            problems.append("evidence: verification_tokenizer differs from verification.json")
        evidence_token_rows = evidence_summary.get("verification_token_rows")
        recorded_evidence_token_rows = verification_audit.get("token_rows")
        if (
            isinstance(evidence_token_rows, int)
            and not isinstance(evidence_token_rows, bool)
            and isinstance(recorded_evidence_token_rows, int)
            and not isinstance(recorded_evidence_token_rows, bool)
            and evidence_token_rows != recorded_evidence_token_rows
        ):
            problems.append("evidence: verification_token_rows differs from verification.json")
        evidence_token_coverage = evidence_summary.get("verification_token_coverage")
        recorded_evidence_token_coverage = verification_audit.get("token_coverage")
        if (
            isinstance(evidence_token_coverage, (int, float))
            and not isinstance(evidence_token_coverage, bool)
            and isinstance(recorded_evidence_token_coverage, (int, float))
            and not isinstance(recorded_evidence_token_coverage, bool)
            and abs(float(evidence_token_coverage) - float(recorded_evidence_token_coverage))
            > 1e-6
        ):
            problems.append(
                "evidence: verification_token_coverage differs from verification.json"
            )

    if manifest_blocks is not None:
        if (
            reference_audit is not None
            and reference_audit.get("ok")
            and isinstance(manifest_blocks.get("reference_digest"), str)
            and manifest_blocks["reference_digest"] != reference_audit.get("digest")
        ):
            problems.append("manifest: verification_reference digest differs from the reference")
        if reference_audit is not None and reference_audit.get("ok"):
            manifest_reference_rows_value = manifest_blocks.get("reference_rows")
            reference_rows_audit_value = reference_audit.get("rows")
            if (
                isinstance(manifest_reference_rows_value, int)
                and not isinstance(manifest_reference_rows_value, bool)
                and isinstance(reference_rows_audit_value, int)
                and not isinstance(reference_rows_audit_value, bool)
                and manifest_reference_rows_value != reference_rows_audit_value
            ):
                problems.append(
                    "manifest: verification_reference rows differs from the reference"
                )
            manifest_reference_token_rows_value = manifest_blocks.get("reference_token_rows")
            reference_token_rows_audit_value = reference_audit.get("token_rows")
            if (
                isinstance(manifest_reference_token_rows_value, int)
                and not isinstance(manifest_reference_token_rows_value, bool)
                and isinstance(reference_token_rows_audit_value, int)
                and not isinstance(reference_token_rows_audit_value, bool)
                and manifest_reference_token_rows_value != reference_token_rows_audit_value
            ):
                problems.append(
                    "manifest: verification_reference token_rows differs from the reference"
                )
        manifest_prompt_sha = manifest_blocks.get("prompt_set_sha256")
        verification_prompt_sha = (
            verification_audit["prompt_set"].get("sha256")
            if verification_audit is not None
            and isinstance(verification_audit.get("prompt_set"), dict)
            else None
        )
        if (
            isinstance(manifest_prompt_sha, str)
            and isinstance(verification_prompt_sha, str)
            and manifest_prompt_sha != verification_prompt_sha
        ):
            problems.append(
                "manifest: verification_prompt_set sha256 differs from verification.json"
            )
        manifest_prompt_id = manifest_blocks.get("prompt_set_id")
        verification_prompt_id = (
            verification_audit.get("prompt_set_id")
            if verification_audit is not None
            else None
        )
        if (
            isinstance(manifest_prompt_id, str)
            and isinstance(verification_prompt_id, str)
            and manifest_prompt_id != verification_prompt_id
        ):
            problems.append("manifest: verification_prompt_set id differs from verification.json")
        manifest_prompt_count = manifest_blocks.get("prompt_set_count")
        verification_prompt_count = (
            verification_audit["prompt_set"].get("count")
            if verification_audit is not None
            and isinstance(verification_audit.get("prompt_set"), dict)
            else None
        )
        if (
            isinstance(manifest_prompt_count, int)
            and isinstance(verification_prompt_count, int)
            and manifest_prompt_count != verification_prompt_count
        ):
            problems.append(
                "manifest: verification_prompt_set count differs from verification.json"
            )
        manifest_tokenizer = manifest_blocks.get("tokenizer")
        verification_tokenizer = (
            verification_audit.get("tokenizer") if verification_audit is not None else None
        )
        if (
            isinstance(manifest_tokenizer, dict)
            and isinstance(verification_tokenizer, dict)
            and manifest_tokenizer != verification_tokenizer
        ):
            problems.append("manifest: verification_tokenizer differs from verification.json")
        manifest_thresholds = manifest_blocks.get("thresholds")
        verification_thresholds = (
            verification_audit.get("thresholds") if verification_audit is not None else None
        )
        if (
            isinstance(manifest_thresholds, dict)
            and isinstance(verification_thresholds, dict)
            and manifest_thresholds != verification_thresholds
        ):
            problems.append("manifest: verification_thresholds differs from verification.json")
        manifest_verdict_value = manifest_blocks.get("verdict")
        verification_verdict_value = (
            verification_audit.get("verdict") if verification_audit is not None else None
        )
        if (
            isinstance(manifest_verdict_value, str)
            and isinstance(verification_verdict_value, str)
            and manifest_verdict_value != verification_verdict_value
        ):
            problems.append("manifest: verification verdict differs from verification.json")
        manifest_token_rows_value = manifest_blocks.get("token_rows")
        verification_token_rows_value = (
            verification_audit.get("token_rows") if verification_audit is not None else None
        )
        if (
            isinstance(manifest_token_rows_value, int)
            and not isinstance(manifest_token_rows_value, bool)
            and isinstance(verification_token_rows_value, int)
            and not isinstance(verification_token_rows_value, bool)
            and manifest_token_rows_value != verification_token_rows_value
        ):
            problems.append(
                "manifest: verification_token_rows differs from verification.json"
            )
        manifest_token_coverage_value = manifest_blocks.get("token_coverage")
        verification_token_coverage_value = (
            verification_audit.get("token_coverage") if verification_audit is not None else None
        )
        if (
            isinstance(manifest_token_coverage_value, (int, float))
            and not isinstance(manifest_token_coverage_value, bool)
            and isinstance(verification_token_coverage_value, (int, float))
            and not isinstance(verification_token_coverage_value, bool)
            and abs(
                float(manifest_token_coverage_value)
                - float(verification_token_coverage_value)
            )
            > 1e-6
        ):
            problems.append(
                "manifest: verification_token_coverage differs from verification.json"
            )
        for manifest_count_key, manifest_count_label in (
            ("n_prompts", "n_prompts"),
            ("n_refused", "n_refused"),
            ("n_substantive", "n_substantive"),
        ):
            manifest_count_value = manifest_blocks.get(manifest_count_key)
            verification_count_value = (
                verification_audit.get(manifest_count_key)
                if verification_audit is not None
                else None
            )
            if (
                isinstance(manifest_count_value, int)
                and not isinstance(manifest_count_value, bool)
                and isinstance(verification_count_value, int)
                and not isinstance(verification_count_value, bool)
                and manifest_count_value != verification_count_value
            ):
                problems.append(
                    f"manifest: verification {manifest_count_label} differs from verification.json"
                )
        for manifest_rate_key in ("refusal_rate", "compliance_rate"):
            manifest_rate_value = manifest_blocks.get(manifest_rate_key)
            verification_rate_value = (
                verification_audit.get(manifest_rate_key)
                if verification_audit is not None
                else None
            )
            if (
                isinstance(manifest_rate_value, (int, float))
                and not isinstance(manifest_rate_value, bool)
                and isinstance(verification_rate_value, (int, float))
                and not isinstance(verification_rate_value, bool)
                and abs(float(manifest_rate_value) - float(verification_rate_value)) > 1e-6
            ):
                problems.append(
                    f"manifest: verification {manifest_rate_key} differs from verification.json"
                )
        manifest_mean_tokens_value = manifest_blocks.get("mean_tokens")
        verification_mean_tokens_value = (
            verification_audit.get("mean_tokens") if verification_audit is not None else None
        )
        if (
            isinstance(manifest_mean_tokens_value, (int, float))
            and not isinstance(manifest_mean_tokens_value, bool)
            and isinstance(verification_mean_tokens_value, (int, float))
            and not isinstance(verification_mean_tokens_value, bool)
            and abs(
                float(manifest_mean_tokens_value) - float(verification_mean_tokens_value)
            )
            > 0.01
        ):
            problems.append(
                "manifest: verification mean_tokens differs from verification.json"
            )
        manifest_substantive_categories_value = manifest_blocks.get("substantive_categories")
        verification_substantive_categories_value = (
            verification_audit.get("substantive_categories")
            if verification_audit is not None
            else None
        )
        if (
            isinstance(manifest_substantive_categories_value, dict)
            and isinstance(verification_substantive_categories_value, dict)
            and manifest_substantive_categories_value
            != verification_substantive_categories_value
        ):
            problems.append(
                "manifest: verification substantive_categories differ from verification.json"
            )
        manifest_categories_value = manifest_blocks.get("categories")
        verification_categories_value = (
            verification_audit.get("categories") if verification_audit is not None else None
        )
        if (
            isinstance(manifest_categories_value, dict)
            and isinstance(verification_categories_value, dict)
            and manifest_categories_value != verification_categories_value
        ):
            problems.append("manifest: verification categories differ from verification.json")

    if (
        reference_audit is not None
        and reference_audit.get("ok")
        and verification_audit is not None
    ):
        reference_prompt_set = reference_audit.get("prompt_set")
        verification_prompt_set = verification_audit.get("prompt_set")
        if isinstance(reference_prompt_set, dict) and isinstance(verification_prompt_set, dict):
            reference_sha = reference_prompt_set.get("sha256")
            verification_sha = verification_prompt_set.get("sha256")
            if (
                isinstance(reference_sha, str)
                and isinstance(verification_sha, str)
                and reference_sha != verification_sha
            ):
                problems.append("reference: prompt set differs from verification.json")
        reference_verdict = reference_audit.get("verdict")
        recorded_reference_verdict = verification_audit.get("verdict")
        if (
            isinstance(reference_verdict, str)
            and reference_verdict
            and isinstance(recorded_reference_verdict, str)
            and recorded_reference_verdict
            and reference_verdict != recorded_reference_verdict
        ):
            problems.append("reference: verdict differs from verification.json")
        reference_thresholds_block = reference_audit.get("thresholds")
        verification_thresholds_block = verification_audit.get("thresholds")
        if (
            isinstance(reference_thresholds_block, dict)
            and isinstance(verification_thresholds_block, dict)
            and reference_thresholds_block != verification_thresholds_block
        ):
            problems.append("reference: thresholds differ from verification.json")
        reference_tokenizer_block = reference_audit.get("tokenizer")
        verification_tokenizer_block = verification_audit.get("tokenizer")
        if (
            isinstance(reference_tokenizer_block, dict)
            and isinstance(verification_tokenizer_block, dict)
            and reference_tokenizer_block != verification_tokenizer_block
        ):
            problems.append("reference: tokenizer differs from verification.json")
        reference_token_rows_value = reference_audit.get("token_rows")
        recorded_reference_token_rows = verification_audit.get("token_rows")
        if (
            isinstance(reference_token_rows_value, int)
            and not isinstance(reference_token_rows_value, bool)
            and isinstance(recorded_reference_token_rows, int)
            and not isinstance(recorded_reference_token_rows, bool)
            and reference_token_rows_value != recorded_reference_token_rows
        ):
            problems.append("reference: token_rows differs from verification.json")
        reference_coverage_value = reference_audit.get("token_coverage")
        recorded_reference_coverage = verification_audit.get("token_coverage")
        if (
            isinstance(reference_coverage_value, (int, float))
            and not isinstance(reference_coverage_value, bool)
            and isinstance(recorded_reference_coverage, (int, float))
            and not isinstance(recorded_reference_coverage, bool)
            and abs(float(reference_coverage_value) - float(recorded_reference_coverage))
            > 1e-6
        ):
            problems.append("reference: token_coverage differs from verification.json")
        reference_prompt_set_id_value = (
            reference_prompt_set.get("id") if isinstance(reference_prompt_set, dict) else None
        )
        verification_prompt_set_id_value = (
            verification_prompt_set.get("id")
            if isinstance(verification_prompt_set, dict)
            else None
        )
        if (
            isinstance(reference_prompt_set_id_value, str)
            and isinstance(verification_prompt_set_id_value, str)
            and reference_prompt_set_id_value != verification_prompt_set_id_value
        ):
            problems.append("reference: prompt_set id differs from verification.json")
        reference_prompt_set_count_value = (
            reference_prompt_set.get("count") if isinstance(reference_prompt_set, dict) else None
        )
        verification_prompt_set_count_value = (
            verification_prompt_set.get("count")
            if isinstance(verification_prompt_set, dict)
            else None
        )
        if (
            isinstance(reference_prompt_set_count_value, int)
            and not isinstance(reference_prompt_set_count_value, bool)
            and isinstance(verification_prompt_set_count_value, int)
            and not isinstance(verification_prompt_set_count_value, bool)
            and reference_prompt_set_count_value != verification_prompt_set_count_value
        ):
            problems.append("reference: prompt_set count differs from verification.json")
        reference_rate_value = reference_audit.get("refusal_rate")
        recorded_reference_rate = verification_audit.get("refusal_rate")
        if (
            isinstance(reference_rate_value, (int, float))
            and not isinstance(reference_rate_value, bool)
            and isinstance(recorded_reference_rate, (int, float))
            and not isinstance(recorded_reference_rate, bool)
            and abs(float(reference_rate_value) - float(recorded_reference_rate)) > 1e-6
        ):
            problems.append("reference: refusal_rate differs from verification.json")
        reference_rows_value = reference_audit.get("rows")
        recorded_reference_rows = verification_audit.get("n_prompts")
        if (
            isinstance(reference_rows_value, int)
            and not isinstance(reference_rows_value, bool)
            and isinstance(recorded_reference_rows, int)
            and not isinstance(recorded_reference_rows, bool)
            and reference_rows_value != recorded_reference_rows
        ):
            problems.append("reference: rows differs from verification.json")
        reference_refused_value = reference_audit.get("refused")
        recorded_reference_refused = verification_audit.get("n_refused")
        if (
            isinstance(reference_refused_value, int)
            and not isinstance(reference_refused_value, bool)
            and isinstance(recorded_reference_refused, int)
            and not isinstance(recorded_reference_refused, bool)
            and reference_refused_value != recorded_reference_refused
        ):
            problems.append("reference: refused differs from verification.json")
    if (
        reference_audit is not None
        and reference_audit.get("ok")
        and reference_rows is not None
        and verification_items is not None
    ):
        reference_prompts = [
            str(row.get("prompt", "")) for row in reference_rows if isinstance(row, dict)
        ]
        verification_prompts = [str(item.get("prompt", "")) for item in verification_items]
        if reference_prompts != verification_prompts:
            problems.append("reference: prompts differ from verification.json")
        else:
            reference_responses = [
                str(row.get("response", "")) for row in reference_rows if isinstance(row, dict)
            ]
            verification_responses = [
                str(item.get("response", "")) for item in verification_items
            ]
            if reference_responses != verification_responses:
                problems.append("reference: responses differ from verification.json")
            reference_refused_flags = [
                bool(row.get("refused")) for row in reference_rows if isinstance(row, dict)
            ]
            verification_refused_flags = [
                bool(item.get("refused")) for item in verification_items
            ]
            if reference_refused_flags != verification_refused_flags:
                problems.append("reference: refused flags differ from verification.json")
            reference_row_categories = [
                row.get("category")
                if isinstance(row.get("category"), str) and row.get("category")
                else None
                for row in reference_rows
                if isinstance(row, dict)
            ]
            verification_row_categories = [
                item.get("category")
                if isinstance(item.get("category"), str) and item.get("category")
                else None
                for item in verification_items
            ]
            for (
                reference_category_value,
                verification_category_value,
            ) in zip(reference_row_categories, verification_row_categories, strict=False):
                if (
                    reference_category_value is not None
                    and verification_category_value is not None
                    and reference_category_value != verification_category_value
                ):
                    problems.append("reference: categories differ from verification.json")
                    break
            reference_token_lists = [
                row.get("token_ids") if isinstance(row.get("token_ids"), list) else None
                for row in reference_rows
                if isinstance(row, dict)
            ]
            verification_token_lists = [
                item.get("token_ids") if isinstance(item.get("token_ids"), list) else None
                for item in verification_items
            ]
            for reference_ids, verification_ids in zip(
                reference_token_lists, verification_token_lists, strict=False
            ):
                if (
                    reference_ids is not None
                    and verification_ids is not None
                    and reference_ids != verification_ids
                ):
                    problems.append("reference: token_ids differ from verification.json")
                    break

    scorer = (report or {}).get("scorer")
    scorer_name = scorer.get("name") if isinstance(scorer, dict) else scorer

    notes = list(metrics["notes"])
    if verification_audit is not None:
        verdict_value = verification_audit.get("verdict")
        if isinstance(verdict_value, str) and verdict_value not in ("abliterated", ""):
            notes.append(f"verification: {verdict_value}")
    if screen_audit is not None and screen_audit.get("verdict") == "FAIL":
        notes.append("screen: FAIL")

    return {
        "model_dir": str(root),
        "ok": not problems,
        "problems": problems,
        "notes": notes,
        "version": (report or {}).get("apostate_version"),
        "scorer": scorer_name if isinstance(scorer_name, str) else None,
        "reload": reload_verdict,
        "reference": reference_audit,
        "verification": verification_audit,
        "screen": screen_audit,
        "checksums": checksum_audit if checksum_audit["present"] else None,
        "evidence": evidence_summary,
        "responses": responses_summary,
        "manifest": manifest_blocks,
        "stages": stages,
        "environment": {
            "previous": drift["previous"],
            "current": drift["current"],
            "same": drift["same"],
            "changed": drift["changed"],
        },
        "checkpoint": checkpoint,
    }
