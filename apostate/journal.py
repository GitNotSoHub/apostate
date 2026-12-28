"""A replayable history of basis edits.

The basis became editable in 5.3.0, safe in 5.3.2 and observable in 5.3.3. What
was still missing is *memory*: a run could show the before and after, but not the
sequence of operations that produced the after. This module records that
sequence.

Each entry names the operation (``merge``, ``truncate``, ``schedule``,
``renormalize``), the parameters that drove it, and the digest of the basis
before and after. Because the digest is content-addressed, a journal entry is a
checkable claim: replaying it must land on the recorded digest, or the journal
and the archive disagree.

The journal is deliberately plain JSON. A reader with the standard library can
verify it, and a run that predates the journal still loads.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .extraction import RefusalSubspace
from .subspace import (
    apply_schedule,
    merge_subspaces,
    renormalize_subspace,
    truncate_subspace,
)

__all__ = [
    "JOURNAL_NAME",
    "BasisJournal",
    "audit_run",
    "audit_tree",
    "audit_trend",
    "bind",
    "read_journal",
    "replay_journal",
    "verify",
    "write_journal",
]

JOURNAL_NAME = "basis_journal.json"


def _now() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class BasisJournal:
    """An ordered, append-only record of basis edits.

    The journal is a plain list of entries. It is not a lock: it is a claim a
    reader can check by replaying it against the archive it names.
    """

    def __init__(self, *, model_id: str = "", entries: list[dict[str, Any]] | None = None) -> None:
        self.model_id = model_id
        self.entries: list[dict[str, Any]] = list(entries or [])

    def __len__(self) -> int:
        return len(self.entries)

    def record(
        self,
        operation: str,
        *,
        before: str,
        after: str,
        parameters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one edit and return the entry."""
        entry: dict[str, Any] = {
            "index": len(self.entries),
            "operation": operation,
            "at": _now(),
            "before": before,
            "after": after,
            "parameters": dict(parameters or {}),
        }
        self.entries.append(entry)
        return entry

    def last(self) -> dict[str, Any] | None:
        return self.entries[-1] if self.entries else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "journal_version": 1,
            "model_id": self.model_id,
            "entries": list(self.entries),
        }

    def write(self, directory: Path | str) -> Path:
        """Write ``basis_journal.json`` into ``directory``."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        path = target / JOURNAL_NAME
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return path


def read_journal(path: Path | str) -> BasisJournal:
    """Read a journal from a file or a directory."""
    target = Path(path)
    source = target / JOURNAL_NAME if target.is_dir() else target
    if not source.is_file():
        raise FileNotFoundError(f"no basis journal at {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    return BasisJournal(
        model_id=str(payload.get("model_id", "")),
        entries=list(payload.get("entries", [])),
    )


def write_journal(journal: BasisJournal, directory: Path | str) -> Path:
    """Write a journal into a directory."""
    return journal.write(directory)


def bind(
    journal: BasisJournal,
    operation: str,
    *,
    before: RefusalSubspace,
    after: RefusalSubspace,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record an edit by computing both digests from the bases themselves.

    The caller states what it did; the journal states what it cost, in content.
    A run that edits a basis without binding the entry has no history, so the
    save path uses this rather than hand-written digests.

    Returns:
        The recorded entry.
    """
    from .subspace import subspace_digest_of

    return journal.record(
        operation,
        before=subspace_digest_of(before),
        after=subspace_digest_of(after),
        parameters=parameters,
    )


def verify(journal: BasisJournal, final_digest: str) -> dict[str, Any]:
    """Check a journal's last recorded digest against a basis digest.

    Args:
        journal: the recorded edits.
        final_digest: the digest of the basis the journal claims to have produced.

    Returns:
        ``{"ok", "expected", "actual", "entries"}``.
    """
    last = journal.last()
    expected = last.get("after") if last else None
    return {
        "ok": expected == final_digest,
        "expected": expected,
        "actual": final_digest,
        "entries": len(journal.entries),
    }


def _report_summary(meta: Path) -> dict[str, Any] | None:
    """Read the run report's cross-run fields, or ``None`` when absent.

    The basis journal says whether the *basis* survived; the report says what
    the run was. A trend that names the scorer and the version is comparable
    across releases; a trend that only counts edits is not.
    """
    path = meta / "apostate_report.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    scorer = payload.get("scorer")
    scorer_name = scorer.get("name") if isinstance(scorer, dict) else scorer
    grade = payload.get("grade")
    return {
        "version": payload.get("apostate_version"),
        "model": payload.get("model"),
        "scorer": scorer_name if isinstance(scorer_name, str) else None,
        "grade": grade if isinstance(grade, dict) else None,
        "created_at": payload.get("created_at"),
    }


def audit_run(root: Path | str) -> dict[str, Any]:
    """Check one run directory's basis against its journal.

    A run is intact when three things hold: the archive loads, its digest
    matches the journal's last entry, and the basis validates. Each failure is
    named rather than collapsed into a boolean.

    Args:
        root: the run directory (the one holding ``apostate/``).

    Returns:
        ``{"ok", "run", "entries", "operation", "problems", "report"}``. The
        ``report`` block is ``None`` when the run kept no report.
    """
    from .subspace import load_subspace, subspace_digest_of

    base = Path(root)
    meta = base / "apostate"
    journal_path = meta / JOURNAL_NAME
    problems: list[str] = []
    report = _report_summary(meta)

    if not journal_path.is_file():
        return {
            "ok": False,
            "run": base.name,
            "entries": 0,
            "operation": None,
            "problems": [f"no {JOURNAL_NAME}"],
            "report": report,
        }

    try:
        journal = read_journal(journal_path)
    except (OSError, ValueError) as error:
        return {
            "ok": False,
            "run": base.name,
            "entries": 0,
            "operation": None,
            "problems": [f"unreadable journal: {error}"],
            "report": report,
        }

    archive = base / "refusal_subspace.npz"
    if not archive.is_file():
        problems.append("no refusal_subspace.npz")
    else:
        try:
            digest = subspace_digest_of(load_subspace(archive))
            result = verify(journal, digest)
            if not result["ok"]:
                problems.append(
                    f"journal mismatch: expected {str(result['expected'])[:12]}…, "
                    f"got {result['actual'][:12]}…"
                )
        except (OSError, ValueError) as error:
            problems.append(f"unreadable archive: {error}")

    last = journal.last()
    if last is None:
        problems.append("journal has no entries")

    return {
        "ok": not problems,
        "run": base.name,
        "entries": len(journal.entries),
        "operation": last.get("operation") if last else None,
        "problems": problems,
        "report": report,
    }


def audit_tree(output_dir: Path | str) -> list[dict[str, Any]]:
    """Audit every run directory under an output root.

    A directory counts as a run when it holds ``apostate/basis_journal.json``.
    Roots with no runs return an empty list rather than an error: a fresh
    output directory is a valid state.
    """
    root = Path(output_dir)
    if not root.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for candidate in sorted(item for item in root.iterdir() if item.is_dir()):
        if (candidate / "apostate" / JOURNAL_NAME).is_file():
            rows.append(audit_run(candidate))
    return rows


def audit_trend(output_dir: Path | str) -> dict[str, Any]:
    """Audit a tree and summarise the trend across runs.

    A single run says whether it is intact; a tree says whether the practice
    is. The summary counts intact and broken runs and names the first broken
    one, so a regression is visible without opening every row.

    Returns:
        ``{"runs", "intact", "broken", "first_broken", "scorers", "versions",
        "rows"}``. ``scorers`` and ``versions`` are the distinct values seen in
        the run reports, so a trend across releases is comparable at a glance.
    """
    rows = audit_tree(output_dir)
    broken = [row for row in rows if not row["ok"]]
    reports = [row["report"] for row in rows if row.get("report")]
    return {
        "runs": len(rows),
        "intact": len(rows) - len(broken),
        "broken": len(broken),
        "first_broken": broken[0]["run"] if broken else None,
        "scorers": sorted({entry["scorer"] for entry in reports if entry.get("scorer")}),
        "versions": sorted({entry["version"] for entry in reports if entry.get("version")}),
        "rows": rows,
    }


def _apply(base: RefusalSubspace, entry: dict[str, Any]) -> RefusalSubspace:
    """Apply one recorded entry to a basis.

    Raises:
        ValueError: on an unknown operation, so a journal written by a newer
            build is refused rather than half-applied.
    """
    operation = entry["operation"]
    parameters = entry.get("parameters") or {}

    if operation == "merge":
        extra = RefusalSubspace.load(parameters["path"])
        return merge_subspaces(base, extra, rank=parameters.get("rank"))
    if operation == "truncate":
        return truncate_subspace(base, int(parameters["rank"]))
    if operation == "schedule":
        return apply_schedule(base, {int(k): float(v) for k, v in parameters["schedule"].items()})
    if operation == "extract":
        # The extraction entry names the basis the replay starts from; the
        # step itself is the identity.
        return base
    if operation == "winnow":
        from .winnow import prune_layers

        return prune_layers(base, [int(index) for index in parameters["pruned"]])
    if operation == "refine":
        return apply_schedule(
            base, {int(layer): float(value) for layer, value in parameters["schedule"].items()}
        )
    if operation == "probe":
        # v5.7.9: a probe fold-back is a schedule, and the journal records the
        # already-translated row indices so the replay lands on the same rows.
        return apply_schedule(
            base, {int(layer): float(value) for layer, value in parameters["schedule"].items()}
        )
    if operation == "renormalize":
        return renormalize_subspace(base)
    raise ValueError(f"unknown journal operation {operation!r}")


def replay_journal(
    base: RefusalSubspace,
    journal: BasisJournal,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Re-apply a journal's entries to a base basis.

    Args:
        base: the basis the journal started from.
        journal: the recorded edits.
        strict: stop on the first digest mismatch. When false, every mismatch is
            collected and the replay continues.

    Returns:
        ``{"ok", "digest", "entries", "problems"}`` — the final basis is the
        return value's ``basis`` key when the caller needs it.

    Raises:
        ValueError: on an unknown operation, or on a mismatch when ``strict``.
    """
    from .subspace import subspace_digest_of

    current = base
    problems: list[dict[str, Any]] = []
    for entry in journal.entries:
        expected = entry.get("after")
        current = _apply(current, entry)
        actual = subspace_digest_of(current)
        if expected is not None and actual != expected:
            problem = {
                "index": entry.get("index"),
                "operation": entry.get("operation"),
                "expected": expected,
                "actual": actual,
            }
            problems.append(problem)
            if strict:
                raise ValueError(
                    f"journal entry {entry.get('index')} ({entry.get('operation')}) "
                    f"replays to {actual[:12]}…, recorded {expected[:12]}…"
                )
    return {
        "ok": not problems,
        "digest": subspace_digest_of(current),
        "entries": len(journal.entries),
        "problems": problems,
        "basis": current,
    }
