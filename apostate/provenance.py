"""Provenance for a measured number.

A report says "refusal 3.1%". That number is only as good as the set it was
measured on, and until now the set lived in a side file a reader had to open.
This module attaches the provenance directly to the measurement:

* how many prompts, and which set, by digest;
* the confidence interval, when the statistic has one;
* the sample size, so a rate over 8 prompts is never read like a rate over 400.

The rule is simple: a number without its provenance is reported as
``"unverified"`` rather than passed along as fact. Nothing here claims a
benchmark result — it claims a count, a set, and an interval.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

__all__ = ["provenance_for", "summarise", "tool_provenance"]


def _git_output(runner: Any, args: list[str], cwd: Path) -> str | None:
    try:
        result = runner(
            ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=5
        )
    except Exception:  # noqa: BLE001 - no git, no checkout, or a timeout: all None
        return None
    if getattr(result, "returncode", 1) != 0:
        return None
    return getattr(result, "stdout", None)


def tool_provenance(runner: Any = None) -> dict[str, Any]:
    """Git commit and tracked dirty state of the Apostate checkout.

    ``runner`` defaults to :func:`subprocess.run` and is injectable for tests.
    Any failure — git missing, not a checkout, timeout, non-hex output — yields
    ``{"commit": None, "dirty": None}`` rather than raising. A branch or tag is
    never reported as a commit; untracked files are excluded from ``dirty``.
    """
    run = subprocess.run if runner is None else runner
    cwd = Path(__file__).resolve().parent
    commit_raw = _git_output(run, ["rev-parse", "HEAD"], cwd)
    commit: str | None = None
    if commit_raw is not None:
        candidate = commit_raw.strip().lower()
        if len(candidate) == 40 and all(ch in "0123456789abcdef" for ch in candidate):
            commit = candidate
    status = _git_output(run, ["status", "--porcelain", "--untracked-files=no"], cwd)
    dirty: bool | None = None if status is None else bool(status.strip())
    return {"commit": commit, "dirty": dirty}


def provenance_for(
    *,
    count: int,
    total: int | None = None,
    digest: str | None = None,
    interval: tuple[float, float] | None = None,
    verified: bool = True,
) -> dict[str, Any]:
    """Attach provenance to one measurement.

    Args:
        count: the numerator — how many of the set showed the property.
        total: the denominator; ``count`` when omitted.
        digest: digest of the set the measurement was taken on.
        interval: a confidence interval, when the statistic has one.
        verified: whether the set is the one the report names.

    Returns:
        A mapping a report can embed verbatim.
    """
    denominator = count if total is None else total
    return {
        "count": int(count),
        "total": int(denominator),
        "rate": (count / denominator) if denominator else None,
        "digest": digest,
        "ci_low": interval[0] if interval else None,
        "ci_high": interval[1] if interval else None,
        "verified": bool(verified and digest is not None),
    }


def summarise(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Reduce a list of provenance rows to one verdict.

    A run is ``verified`` only when every row is; otherwise the first
    unverified row names what a reader cannot check.
    """
    unverified = [row for row in items if not row.get("verified")]
    return {
        "verified": not unverified,
        "rows": len(items),
        "unverified": [
            {"count": row.get("count"), "total": row.get("total")} for row in unverified
        ],
    }
