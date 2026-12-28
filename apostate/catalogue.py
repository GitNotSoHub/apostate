"""Append-only local catalogue of saved run manifests.

Heretic collects public reproduce manifests into a local directory that never
deletes rows when an upstream model disappears. The local half of that idea
needs no network: point ``--catalogue-add`` at a saved model directory and the
catalogue appends one JSONL row holding the manifest digest, the base model id,
the producing version and the path. Adding the same manifest twice is a
recorded no-op, and ``--catalogue-verify`` re-hashes every manifest the
catalogue names so a model that changed under its row is visible.

Rows are never rewritten or removed; a corrupt line is refused with its
1-based line number instead of being skipped.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

__all__ = [
    "CATALOGUE_SCHEMA",
    "add_to_catalogue",
    "list_catalogue",
    "verify_catalogue",
]

#: Schema of one catalogue row.
CATALOGUE_SCHEMA = 1

_LOCK = threading.Lock()


def _read_rows(path: Path | str) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.exists():
        return []
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(target.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{target}: line {number} is not valid JSON: {error}") from error
        if not isinstance(row, dict) or not row.get("digest"):
            raise ValueError(f"{target}: line {number} is not a catalogue row")
        schema = row.get("schema", 1)
        if isinstance(schema, bool) or not isinstance(schema, int) or schema < 1:
            raise ValueError(
                f"{target}: line {number}: catalogue schema must be a positive integer"
            )
        if schema > CATALOGUE_SCHEMA:
            raise ValueError(
                f"{target}: line {number}: catalogue schema {schema} is newer than this build "
                f"({CATALOGUE_SCHEMA})"
            )
        rows.append(row)
    return rows


def _row_for(directory: Path | str) -> dict[str, Any]:
    from .manifest import file_digest, find_manifest

    target = Path(directory)
    manifest_path: Path | None
    if target.is_file():
        if target.name != "manifest.json":
            raise ValueError(f"{target}: expected a model directory or a manifest.json file")
        manifest_path = target
        root = target.parent.parent if target.parent.name == "apostate" else target.parent
    else:
        manifest_path = find_manifest(target)
        if manifest_path is None:
            raise ValueError(f"no manifest.json found under {target}")
        root = target
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"unreadable manifest at {manifest_path}: {error}") from error
    if not isinstance(manifest, Mapping):
        raise ValueError(f"{manifest_path}: manifest is not an object")
    settings = manifest.get("settings")
    model = None
    if isinstance(settings, Mapping):
        model_section = settings.get("model")
        if isinstance(model_section, Mapping):
            model = model_section.get("id")
    return {
        "schema": CATALOGUE_SCHEMA,
        "digest": file_digest(manifest_path),
        "model": model or manifest.get("model_dir") or "",
        "apostate_version": manifest.get("apostate_version"),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "path": str(root.resolve()),
    }


def add_to_catalogue(directory: Path | str, catalogue_path: Path | str) -> dict[str, Any]:
    """Append the manifest of ``directory`` to the JSONL catalogue at ``catalogue_path``.

    Duplicate manifests (same digest) are skipped and reported. Returns
    ``{"added", "duplicate", "row", "rows"}``.
    """
    target = Path(catalogue_path)
    row = _row_for(directory)
    with _LOCK:
        target.parent.mkdir(parents=True, exist_ok=True)
        existing = _read_rows(target)
        if any(item.get("digest") == row["digest"] for item in existing):
            return {
                "added": False,
                "duplicate": True,
                "row": row,
                "rows": len(existing),
            }
        line = json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
        with target.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        return {
            "added": True,
            "duplicate": False,
            "row": row,
            "rows": len(existing) + 1,
        }


def list_catalogue(catalogue_path: Path | str, contains: str = "") -> list[dict[str, Any]]:
    """Read every row of a catalogue (empty list when the file does not exist).

    ``contains`` keeps only rows whose model or path contains that substring,
    case-insensitively.
    """
    rows = _read_rows(catalogue_path)
    if not contains:
        return rows
    needle = contains.lower()
    return [
        row
        for row in rows
        if needle in str(row.get("model", "")).lower() or needle in str(row.get("path", "")).lower()
    ]


def verify_catalogue(catalogue_path: Path | str, contains: str = "") -> dict[str, Any]:
    """Re-hash every manifest the catalogue names (optionally filtered by ``contains``).

    Returns ``{"ok", "rows", "entries"}`` where each entry carries the row's
    ``path``, ``digest`` and a ``problems`` list (missing directory, missing
    manifest, changed manifest digest, or ``verify_manifest`` findings).
    """
    from .manifest import file_digest, find_manifest, verify_manifest

    rows = list_catalogue(catalogue_path, contains)
    entries: list[dict[str, Any]] = []
    for row in rows:
        problems: list[str] = []
        root = Path(str(row.get("path", "")))
        if not root.is_dir():
            problems.append("missing model directory")
        else:
            manifest_path = find_manifest(root)
            if manifest_path is None:
                problems.append("no manifest.json found")
            else:
                if file_digest(manifest_path) != row.get("digest"):
                    problems.append("manifest changed since the row was written")
                problems.extend(verify_manifest(root))
        entries.append(
            {"path": str(row.get("path", "")), "digest": row.get("digest"), "problems": problems}
        )
    return {"ok": not any(entry["problems"] for entry in entries), "rows": len(rows), "entries": entries}
