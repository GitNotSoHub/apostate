"""Replay a saved run from its manifest.

Heretic ships a reproduce bundle: the recorded environment and parameters
checked before re-running, weight hashes verified after export. Apostate
already writes every piece — a manifest with per-file SHA-256 and embedded
settings, an environment fingerprint with drift detection — but nothing joined
them into one command. This module is that join: load a manifest, validate the
embedded settings against this version, compare the environment, verify the
recorded file hashes, and report a verdict the CLI can print or return as JSON.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

__all__ = ["check_reproduce", "load_reproduce_manifest", "reproduce_settings"]


def load_reproduce_manifest(path: Path | str) -> tuple[dict[str, Any], Path | None]:
    """Load ``manifest.json`` from a file or a model directory.

    Returns:
        ``(manifest, model_dir)``; ``model_dir`` is ``None`` for a manifest
        file outside an ``apostate/`` metadata directory, meaning the checked
        run is only a file check and not a hash verification.
    """
    target = Path(path)
    if target.is_dir():
        from .manifest import find_manifest

        found = find_manifest(target)
        if found is None:
            raise ValueError(f"no manifest.json found under {target}")
        manifest_path = found
        model_dir: Path | None = target
    else:
        manifest_path = target
        model_dir = target.parent.parent if target.parent.name == "apostate" else None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{manifest_path} is not a readable manifest: {error}") from error
    if not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path} is not a readable manifest: expected an object")
    for key in ("files", "environment", "settings"):
        if not isinstance(manifest.get(key), Mapping):
            raise ValueError(f"{manifest_path}: manifest is missing required key '{key}'")
    try:
        from .manifest import MANIFEST_VERSION as manifest_version
    except ImportError:  # pragma: no cover - torch-free installs can still read a manifest
        manifest_version = 1

    version = manifest.get("manifest_version")
    if isinstance(version, int) and not isinstance(version, bool) and version > manifest_version:
        raise ValueError(
            f"{manifest_path}: manifest_version {version} is newer than this build "
            f"({manifest_version}); upgrade apostate-llm to read it"
        )
    return manifest, model_dir


def reproduce_settings(manifest: Mapping[str, Any]) -> Any:
    """Validate the manifest's embedded settings against this version."""
    from pydantic import ValidationError

    from .config import Settings

    payload = manifest.get("settings")
    try:
        return Settings.model_validate(copy.deepcopy(dict(payload)))  # type: ignore[arg-type]
    except ValidationError as error:
        raise ValueError(f"manifest settings do not validate against this version: {error}") from error


def check_reproduce(
    manifest: Mapping[str, Any],
    *,
    model_dir: Path | None = None,
    manifest_path: Path | None = None,
    current_environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare a recorded run against the current environment and its files.

    Returns a mapping with ``manifest``, ``model_dir``, ``environment`` (the
    drift report), ``files`` (verify_manifest problems, empty when not
    checked), ``file_check`` (``checked``/``unverified``) and ``ok``.
    """
    from .environment import environment_drift, environment_fingerprint, environment_severity
    from .manifest import verify_manifest

    saved_environment = dict(manifest.get("environment") or {})
    current = current_environment if current_environment is not None else environment_fingerprint()
    drift = environment_drift(saved_environment, current)
    problems: list[str] = list(verify_manifest(model_dir)) if model_dir is not None else []
    return {
        "manifest": str(manifest_path) if manifest_path is not None else None,
        "manifest_version": manifest.get("manifest_version"),
        "model_dir": str(model_dir) if model_dir is not None else None,
        "environment": drift,
        "severity": environment_severity(list(drift.get("changed") or [])),
        "files": problems,
        "file_check": "unverified" if model_dir is None else "checked",
        "ok": bool(drift.get("same")) and not problems,
    }
