"""Named tolerance profiles.

Adoption writes a window into one run's metadata; promotion writes it into one
config file. Neither is a name an operator can hand to a colleague or select
per model. A profile is that name: a small JSON record under
``tolerance_profiles/`` at the output root, keyed by a filename-safe name, that
any later run can apply with one flag.

The record is deliberately flat and timestamped, so a profile is auditable on
its own: where the numbers came from, when they were written, and what they
mean. A profile never carries a model path — a window that only makes sense for
one artifact is an adoption, and adoption already exists.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from .utils import atomic_write_json

__all__ = [
    "PROFILE_DIR",
    "delete_profile",
    "list_profiles",
    "profile_chain",
    "profile_environment",
    "profile_provenance",
    "profile_report",
    "profile_tolerances",
    "read_profile",
    "validate_profile",
    "write_profile",
]

#: Directory, under the output root, holding named profiles.
PROFILE_DIR = "tolerance_profiles"
_PROFILE_SCHEMA = 3
#: Schemas this reader understands. A profile written by 5.5.3 (schema 1) stays
#: readable; provenance is simply absent. Schema 2 adds provenance, schema 3
#: adds ``extends``.
_PROFILE_SCHEMAS = (1, 2, 3)
#: A chain longer than this is a mistake, not a design.
_MAX_CHAIN = 8
#: How a child treats its base's window. ``floor`` (the default) means the base
#: widens the child; ``ceiling`` means the base bounds it.
_INHERITS = ("floor", "ceiling")
#: A name becomes a filename, so it is restricted rather than escaped.
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_profile(payload: Any) -> list[str]:
    """Check a profile record and return human-readable problems.

    Returns:
        An empty list when the record is usable. Anything non-empty means a
        reader should treat the profile as absent rather than trust a number.
    """
    if not isinstance(payload, dict):
        return ["profile is not a mapping"]
    problems: list[str] = []
    schema = payload.get("schema")
    if schema not in _PROFILE_SCHEMAS:
        problems.append(f"unsupported profile schema: {schema!r}")
    name = payload.get("name")
    if not isinstance(name, str) or not _NAME.match(name):
        problems.append(f"invalid profile name: {name!r}")
    for field, ceiling in (("refusal", 1.0), ("ppl", 10.0)):
        value = payload.get(field)
        if not isinstance(value, (int, float)):
            problems.append(f"profile {field} is not a number")
        elif float(value) < 0.0 or float(value) > ceiling:
            problems.append(f"profile {field} is outside [0, {ceiling}]")
    provenance = payload.get("provenance")
    if provenance is not None and not isinstance(provenance, dict):
        problems.append("profile provenance is not a mapping")
    extends = payload.get("extends")
    if extends is not None and (not isinstance(extends, str) or not _NAME.match(extends)):
        problems.append(f"invalid profile base: {extends!r}")
    inherit = payload.get("inherit")
    if inherit is not None and inherit not in _INHERITS:
        problems.append(f"invalid profile inheritance mode: {inherit!r}")
    return problems


def profile_provenance(root: str | Path, name: str) -> dict[str, Any] | None:
    """The provenance block a profile carries, or ``None`` when it has none."""
    payload = read_profile(root, name)
    if payload is None:
        return None
    provenance = payload.get("provenance")
    return dict(provenance) if isinstance(provenance, dict) else None


def profile_environment(root: str | Path, name: str) -> str | None:
    """The environment digest a profile was measured in, or ``None``.

    Only the leaf's provenance is consulted: a base's digest describes the base,
    and inheriting its numbers does not make the leaf a measurement on the
    base's stack. An unknown or absent digest is not a mismatch — it is the
    absence of a claim.
    """
    provenance = profile_provenance(root, name)
    if provenance is None:
        return None
    digest = provenance.get("environment")
    return str(digest) if isinstance(digest, str) and digest else None


def _age_days(stamp: Any, now: datetime | None = None) -> float | None:
    """Days since an ISO timestamp, or ``None`` when it cannot be read."""
    if not isinstance(stamp, str) or not stamp:
        return None
    try:
        moment = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    reference = now or datetime.now(tz=UTC)
    return round((reference - moment).total_seconds() / 86400.0, 3)


def profile_report(
    root: str | Path,
    name: str,
    *,
    current_digest: str | None = None,
    max_age_days: float | None = None,
    now: datetime | None = None,
) -> dict[str, Any] | None:
    """What is known about a profile beyond its numbers, and whether to trust it.

    Reads the leaf's chain, resolved window, provenance age and environment
    digest, and returns a verdict. A stack mismatch outranks age — a number
    measured elsewhere is the wrong number regardless of when — and age
    outranks ``ok``. An absent digest is not a mismatch: the report carries
    ``environment_match: None`` and the verdict stays ``ok``.

    Returns:
        ``{"name", "refusal", "ppl", "chain", "extends", "inherit", "source",
        "model", "model_digest", "at", "age_days", "environment",
        "current_environment", "environment_match", "stale", "max_age_days",
        "verdict", "reasons"}``,
        or ``None`` when the profile cannot be read. ``verdict`` is ``ok``,
        ``environment-mismatch``, ``stale`` or ``broken``.
    """
    payload = read_profile(root, name)
    if payload is None:
        return None
    chain = profile_chain(root, name)
    window = profile_tolerances(root, name)
    age = _age_days(payload.get("at"), now)
    provenance = profile_provenance(root, name)
    if chain is None or window is None:
        return {
            "name": str(payload.get("name") or name),
            "refusal": None,
            "ppl": None,
            "chain": chain,
            "extends": payload.get("extends"),
            "inherit": payload.get("inherit") or "floor",
            "source": payload.get("source"),
            "model": provenance.get("model") if isinstance(provenance, dict) else None,
            "model_digest": (
                provenance.get("model_digest") if isinstance(provenance, dict) else None
            ),
            "at": payload.get("at"),
            "age_days": age,
            "environment": None,
            "current_environment": current_digest,
            "environment_match": None,
            "stale": None,
            "max_age_days": max_age_days,
            "verdict": "broken",
            "reasons": ["profile chain is broken (cycle, missing base or depth limit)"],
        }
    environment = profile_environment(root, name)
    environment_match: bool | None = None
    if environment is not None and current_digest is not None:
        environment_match = environment == str(current_digest)
    stale: bool | None = None
    if max_age_days is not None and age is not None:
        stale = age > float(max_age_days)
    reasons: list[str] = []
    if environment_match is False:
        reasons.append(
            f"measured on environment {environment!r}, current is {str(current_digest)!r}"
        )
    if stale and age is not None and max_age_days is not None:
        reasons.append(f"{age:.1f} days old exceeds the {float(max_age_days):.1f}-day limit")
    if environment_match is False:
        verdict = "environment-mismatch"
    elif stale:
        verdict = "stale"
    else:
        verdict = "ok"
    return {
        "name": str(payload.get("name") or name),
        "refusal": window[0],
        "ppl": window[1],
        "chain": chain,
        "extends": payload.get("extends"),
        "inherit": payload.get("inherit") or "floor",
        "source": payload.get("source"),
        "model": provenance.get("model") if isinstance(provenance, dict) else None,
        "model_digest": (provenance.get("model_digest") if isinstance(provenance, dict) else None),
        "at": payload.get("at"),
        "age_days": age,
        "environment": environment,
        "current_environment": current_digest,
        "environment_match": environment_match,
        "stale": stale,
        "max_age_days": max_age_days,
        "verdict": verdict,
        "reasons": reasons,
    }


def _profiles_dir(root: str | Path) -> Path:
    return Path(root) / PROFILE_DIR


def _validate(name: str) -> str:
    text = str(name).strip()
    if not _NAME.match(text):
        raise ValueError(
            f"invalid profile name {name!r}; use letters, digits, dot, dash and "
            "underscore, starting with a letter or digit (max 64 chars)"
        )
    return text


def _path(root: str | Path, name: str) -> Path:
    return _profiles_dir(root) / f"{_validate(name)}.json"


def write_profile(
    root: str | Path,
    name: str,
    *,
    refusal: float,
    ppl: float,
    source: str = "manual",
    notes: str | None = None,
    at: str | None = None,
    provenance: dict[str, Any] | None = None,
    extends: str | None = None,
    inherit: str = "floor",
) -> Path:
    """Write (or overwrite) a named profile and return its path.

    Args:
        root: output root the profile directory lives under.
        name: filename-safe profile name.
        refusal: refusal-rate tolerance.
        ppl: perplexity-damage tolerance.
        source: where the numbers came from (a reload verdict, a config, a hand).
        notes: free text stored beside the numbers.
        at: ISO timestamp; defaults to now.
        provenance: what produced the numbers — run directory, environment
            digest, model, version. Stored verbatim as a mapping so a profile
            is auditable without the run it came from.
        extends: name of a base profile whose window bounds this one.
        inherit: how the base applies. ``floor`` (default) means every entry in
            the chain widens the window with ``max``; ``ceiling`` means this
            profile's own numbers are not allowed above the base's, so the
            chain reduces with ``min`` at this link.

    Raises:
        ValueError: on an invalid name, a negative tolerance, a provenance
            block that is not a mapping, an invalid base name, or an unknown
            inheritance mode.
    """
    if refusal < 0.0 or ppl < 0.0:
        raise ValueError("profile tolerances must be non-negative")
    if provenance is not None and not isinstance(provenance, dict):
        raise ValueError("profile provenance must be a mapping")
    if inherit not in _INHERITS:
        raise ValueError(f"inherit must be one of {', '.join(_INHERITS)} (got {inherit!r})")
    base = _validate(extends) if extends is not None else None
    if base is not None and base == _validate(name):
        raise ValueError("a profile cannot extend itself")
    path = _path(root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema": _PROFILE_SCHEMA,
        "name": _validate(name),
        "refusal": round(float(refusal), 6),
        "ppl": round(float(ppl), 6),
        "source": str(source),
        "notes": notes,
        "at": at or datetime.now(tz=UTC).isoformat(),
        "extends": base,
        "inherit": inherit,
    }
    if provenance is not None:
        payload["provenance"] = {
            str(key): (value if isinstance(value, (int, float, bool)) else str(value))
            for key, value in provenance.items()
            if value is not None
        }
    atomic_write_json(path, payload)
    return path


def read_profile(root: str | Path, name: str) -> dict[str, Any] | None:
    """Read a profile, or ``None`` when it is absent, malformed or invalid.

    Validation is part of reading: a record with an unsupported schema or an
    out-of-range tolerance is not a profile, and a run should say so rather
    than apply a number it cannot check.
    """
    path = _path(root, name)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if validate_profile(payload):
        return None
    return cast("dict[str, Any]", payload)


def profile_chain(root: str | Path, name: str) -> list[str] | None:
    """The profile followed by its bases, or ``None`` when the chain is broken.

    A broken chain is a cycle, a missing base, an invalid record or a depth
    past ``_MAX_CHAIN``. Returning ``None`` rather than raising keeps a bad
    file from crashing a run: the caller reports the name as unresolvable.
    """
    chain: list[str] = []
    seen: set[str] = set()
    current: str | None = name
    while current is not None:
        if current in seen or len(chain) >= _MAX_CHAIN:
            return None
        seen.add(current)
        payload = read_profile(root, current)
        if payload is None:
            return None
        chain.append(current)
        base = payload.get("extends")
        if base is None:
            break
        if not isinstance(base, str) or not _NAME.match(base):
            return None
        current = base
    return chain


def profile_tolerances(root: str | Path, name: str) -> tuple[float, float] | None:
    """The ``(refusal, ppl)`` window a profile names, or ``None``.

    The chain is resolved leaf-first and reduced base-first, link by link. Each
    profile declares how its base applies: ``floor`` (default) widens with
    ``max``, ``ceiling`` bounds with ``min``. That lets a child narrow a base
    deliberately instead of only ever widening it, while a retuned base still
    propagates to every child.
    """
    chain = profile_chain(root, name)
    if chain is None:
        return None
    window: tuple[float, float] | None = None
    for item in reversed(chain):
        payload = read_profile(root, item)
        if payload is None:
            return None
        own = (float(payload["refusal"]), float(payload["ppl"]))
        if window is None:
            window = own
            continue
        mode = payload.get("inherit") or "floor"
        if mode == "ceiling":
            window = (min(window[0], own[0]), min(window[1], own[1]))
        else:
            window = (max(window[0], own[0]), max(window[1], own[1]))
    if window is None:
        return None
    return (round(window[0], 6), round(window[1], 6))


def list_profiles(root: str | Path) -> list[dict[str, Any]]:
    """Every readable profile under ``root``, sorted by name.

    Returns:
        Rows of ``{"name", "refusal", "ppl", "source", "at", "extends",
        "inherit", "has_provenance", "environment", "age_days", "path"}``.
        ``age_days`` is ``None`` when the timestamp cannot be read.
    """
    directory = _profiles_dir(root)
    if not directory.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        payload = read_profile(root, path.stem)
        if payload is None:
            continue
        provenance = payload.get("provenance")
        environment = provenance.get("environment") if isinstance(provenance, dict) else None
        rows.append(
            {
                "name": str(payload.get("name") or path.stem),
                "refusal": float(payload["refusal"]),
                "ppl": float(payload["ppl"]),
                "source": payload.get("source"),
                "at": payload.get("at"),
                "extends": payload.get("extends"),
                "inherit": payload.get("inherit") or "floor",
                "has_provenance": isinstance(payload.get("provenance"), dict),
                "environment": str(environment) if isinstance(environment, str) else None,
                "age_days": _age_days(payload.get("at")),
                "path": str(path),
            }
        )
    return sorted(rows, key=lambda row: row["name"])


def delete_profile(root: str | Path, name: str) -> bool:
    """Remove a profile. Returns whether a file was deleted."""
    path = _path(root, name)
    if not path.is_file():
        return False
    path.unlink()
    return True
