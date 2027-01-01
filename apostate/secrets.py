"""Credential resolution for Hub uploads.

One secret, several places it may come from — explicit argument, environment
variable, ``<NAME>_FILE``, a secret directory, systemd credentials, or a
secret-manager command. Resolution happens at use time, never at import, so a
rotated secret needs no restart and nothing is cached in the process.

The command path fails closed: a non-absolute path, an execution error, or an
exit status other than 0 (value) or 2 (unavailable) raises :class:`SecretError`
instead of silently falling through to the next source.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

__all__ = ["SecretError", "normalize_secret_name", "resolve_secret"]


class SecretError(RuntimeError):
    """A configured credential source could not be used."""


def normalize_secret_name(name: str) -> str:
    """Lowercase dashed form used for mounted secret files (``HF_TOKEN`` -> ``hf-token``)."""
    return name.strip().lower().replace("_", "-")


def _file_value(path: Path) -> str | None:
    text = path.read_text(encoding="utf-8").strip()
    return text or None


def resolve_secret(
    name: str,
    *,
    explicit: str | None = None,
    environ: dict[str, str] | None = None,
    runner: Any = None,
) -> str | None:
    """Resolve one credential by name, or return ``None`` when no source holds it.

    Order: explicit argument, ``environ[name]``, ``environ[name + "_FILE"]``,
    ``APOSTATE_SECRET_DIR`` (normalized lowercase name, then the raw name),
    ``CREDENTIALS_DIRECTORY`` (same two names), then ``APOSTATE_SECRET_COMMAND``.
    """
    if explicit:
        return explicit.strip() or None
    env = os.environ if environ is None else environ

    value = env.get(name)
    if value:
        return value.strip() or None

    file_spec = env.get(f"{name}_FILE")
    if file_spec:
        path = Path(file_spec)
        if not path.is_file():
            raise SecretError(f"{name}_FILE points at a missing file: {path}")
        text = _file_value(path)
        if text:
            return text

    normalized = normalize_secret_name(name)
    for variable in ("APOSTATE_SECRET_DIR", "CREDENTIALS_DIRECTORY"):
        directory = env.get(variable)
        if not directory:
            continue
        for candidate_name in (normalized, name):
            candidate = Path(directory) / candidate_name
            if candidate.is_file():
                text = _file_value(candidate)
                if text:
                    return text

    command = env.get("APOSTATE_SECRET_COMMAND")
    if command:
        executable = Path(command)
        if not executable.is_absolute() or not executable.is_file():
            raise SecretError(f"APOSTATE_SECRET_COMMAND must be an absolute existing file: {command}")
        run = subprocess.run if runner is None else runner
        try:
            done = run(
                [str(executable), normalized],
                capture_output=True,
                text=True,
                timeout=5,
                shell=False,
            )
        except Exception as error:
            raise SecretError(f"secret command failed: {error}") from error
        if done.returncode == 0:
            text = (done.stdout or "").strip()
            return text or None
        if done.returncode == 2:
            return None
        raise SecretError(f"secret command exited with status {done.returncode}")

    return None
