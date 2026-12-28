"""Crash-safe run state.

An ablation run on a 70B model is a multi-hour job. Losing it to a closed
terminal is not acceptable, so every phase boundary writes a checkpoint. Writes
are atomic (temp file in the same directory, then ``os.replace``), which means a
checkpoint is either the previous state or the new one — never a truncated JSON
document that fails to parse on resume.

The checkpoint is also a *compatibility* record: it stores a fingerprint of the
settings that affect the weights, so resuming with a different model, seed,
prompt set or PCA width is refused rather than silently mixing two runs.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

__all__ = ["Checkpoint", "CheckpointState", "Stage"]


def _refuse_constant(token: str) -> Any:
    """``json.loads`` hook: refuse NaN / Infinity instead of accepting a float."""
    raise ValueError(f"non-finite JSON value {token!r} is not allowed")


def _read_json(path: Path) -> Any:
    """Read a UTF-8 (BOM-tolerant) JSON document, refusing NaN / Infinity."""
    source = Path(path)
    try:
        return json.loads(source.read_text(encoding="utf-8-sig"), parse_constant=_refuse_constant)
    except json.JSONDecodeError:
        raise
    except ValueError as error:
        raise ValueError(f"{source}: {error}") from error


def _atomic_write_text(path: Path | str, text: str) -> Path:
    """Write ``text`` atomically (same-directory temp + fsync + replace)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(target)
    return target


def _atomic_write_json(path: Path | str, payload: Any) -> Path:
    """Strict JSON (no NaN / Infinity) written atomically."""
    return _atomic_write_text(
        path, json.dumps(payload, indent=2, default=str, allow_nan=False) + "\n"
    )


class _LazyLogger:
    """Resolve the project logger on first use so importing stays stdlib-only."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._logger: Any | None = None

    def _target(self) -> Any:
        if self._logger is None:
            try:
                from .logging import get_logger
            except ImportError:  # pragma: no cover - minimal environments without rich
                import logging as _stdlib_logging

                self._logger = _stdlib_logging.getLogger(self._name)
            else:
                self._logger = get_logger(self._name)
        return self._logger

    def debug(self, *args: Any, **kwargs: Any) -> Any:
        return self._target().debug(*args, **kwargs)

    def info(self, *args: Any, **kwargs: Any) -> Any:
        return self._target().info(*args, **kwargs)

    def warning(self, *args: Any, **kwargs: Any) -> Any:
        return self._target().warning(*args, **kwargs)


logger = _LazyLogger(__name__)


class Stage(str, Enum):
    """How far a run has progressed."""

    INIT = "init"
    EXTRACTED = "extracted"
    SEARCHED = "searched"
    APPLIED = "applied"
    VERIFIED = "verified"
    SAVED = "saved"
    COMPLETE = "complete"


@dataclass
class CheckpointState:
    """Everything needed to continue a run without recomputing it."""

    version: str
    fingerprint: str
    model: str
    stage: Stage = Stage.INIT
    subspace_path: str | None = None
    baseline: dict[str, Any] | None = None
    search: dict[str, Any] | None = None
    best: dict[str, Any] | None = None
    ablation: dict[str, Any] | None = None
    verification: dict[str, Any] | None = None
    screen: dict[str, Any] | None = None
    output_dir: str | None = None
    #: The stack the run executed on (v5.5.0). Carried in the state so a resume
    #: and the report can be compared without re-deriving the fingerprint.
    environment: dict[str, Any] | None = None
    updated_at: str = field(default_factory=lambda: datetime.now(tz=UTC).isoformat())
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["stage"] = self.stage.value
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckpointState:
        payload = dict(data)
        payload["stage"] = Stage(payload.get("stage", Stage.INIT.value))
        known = set(cls.__dataclass_fields__)
        payload = {key: value for key, value in payload.items() if key in known}
        return cls(**payload)


class Checkpoint:
    """Read/write helper bound to one output directory and one fingerprint."""

    FILENAME = ".apostate_state.json"

    def __init__(
        self,
        directory: Path | str,
        *,
        fingerprint: str,
        model: str,
        version: str = "1",
    ) -> None:
        self.directory = Path(directory)
        self.fingerprint = fingerprint
        self.model = model
        self.version = version
        self.path = self.directory / self.FILENAME

    # -- queries -----------------------------------------------------------

    def exists(self) -> bool:
        return self.path.exists()

    def load(self, *, strict: bool = False) -> CheckpointState | None:
        """Return the stored state, or ``None`` when it cannot be used.

        Args:
            strict: raise instead of returning ``None`` on fingerprint mismatch.
        """
        if not self.path.exists():
            return None
        try:
            payload = _read_json(self.path)
        except (OSError, ValueError) as error:
            logger.warning("ignoring unreadable checkpoint %s: %s", self.path, error)
            return None

        state = CheckpointState.from_dict(payload)
        if state.fingerprint != self.fingerprint:
            message = (
                f"checkpoint fingerprint {state.fingerprint} does not match this run "
                f"({self.fingerprint}); refusing to resume a different configuration"
            )
            if strict:
                raise RuntimeError(message)
            logger.info("%s — starting from scratch", message)
            return None
        if state.model != self.model:
            logger.info(
                "checkpoint was written for %s, not %s — starting from scratch",
                state.model,
                self.model,
            )
            return None
        return state

    # -- mutation ----------------------------------------------------------

    def save(self, state: CheckpointState) -> Path:
        """Write the state atomically."""
        state.updated_at = datetime.now(tz=UTC).isoformat()
        return _atomic_write_json(self.path, state.to_dict())

    def create(self) -> CheckpointState:
        """Return a fresh state object bound to this checkpoint's identity."""
        return CheckpointState(
            version=self.version,
            fingerprint=self.fingerprint,
            model=self.model,
            output_dir=str(self.directory),
        )

    def update(self, state: CheckpointState, **fields: Any) -> CheckpointState:
        """Apply field updates, append a history entry, and persist."""
        for key, value in fields.items():
            if not hasattr(state, key):
                raise AttributeError(f"unknown checkpoint field: {key}")
            setattr(state, key, value)
        state.history.append(
            {
                "at": datetime.now(tz=UTC).isoformat(),
                "stage": state.stage.value,
                "fields": sorted(fields),
            }
        )
        self.save(state)
        logger.debug("checkpoint saved at stage %s", state.stage.value)
        return state

    def clear(self) -> None:
        """Delete the checkpoint (used when a run finishes cleanly)."""
        if self.path.exists():
            self.path.unlink()
