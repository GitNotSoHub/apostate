"""Extension points for the pipeline.

A hook is a callable that receives a :class:`HookContext` and returns nothing.
Hooks are synchronous, run in registration order, and must not raise: a failing
hook is logged and skipped so a third-party extension cannot break a run.

Built-in stages:

``plan``
    after the settings are resolved and validated, before the model is loaded.
``extracted``
    after the refusal subspace is available.
``ablated``
    after the weights are projected, before evaluation.
``verified``
    after the post-run verification.
``saved``
    after the model, exports and metadata are written.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .logging import get_logger

__all__ = ["Hook", "HookContext", "HookRegistry", "emit_stage", "hooks", "timed_stage"]

logger = get_logger(__name__)

#: A callable invoked at a named stage.
Hook = Callable[["HookContext"], None]

STAGES: tuple[str, ...] = (
    "plan",
    "before_load",
    "after_load",
    "extracted",
    "ablated",
    "before_verify",
    "verified",
    "saved",
    "before_export",
    "exported",
    "error",
)


@dataclass
class HookContext:
    """What a hook can see."""

    stage: str
    settings: Any
    data: dict[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)


class HookRegistry:
    """Ordered, fault-isolated callbacks per stage."""

    def __init__(self) -> None:
        self._hooks: dict[str, list[Hook]] = {stage: [] for stage in STAGES}

    def register(self, stage: str, hook: Hook) -> Hook:
        """Register ``hook``; returns it so calls can be chained."""
        if stage not in self._hooks:
            raise ValueError(f"unknown stage: {stage}")
        self._hooks[stage].append(hook)
        return hook

    def emit(self, stage: str, context: HookContext) -> int:
        """Run every hook for ``stage``; returns how many ran."""
        ran = 0
        for hook in self._hooks.get(stage, []):
            ran += 1
            try:
                hook(context)
            except Exception as error:  # noqa: BLE001 - a hook must not break a run
                logger.warning("hook %r failed at %s: %s", hook, stage, error)
        return ran

    def stages(self) -> list[str]:
        return list(self._hooks)

    def clear(self, stage: str) -> None:
        """Remove every hook at ``stage``."""
        self._hooks[stage] = []

    def registered(self, stage: str) -> list[Hook]:
        """The hooks registered at ``stage``, in order."""
        return list(self._hooks.get(stage, []))


#: Process-wide registry.
hooks = HookRegistry()


def emit_stage(stage: str, settings: Any, **data: Any) -> None:
    """Emit a stage, with an ``elapsed_s`` field when provided."""
    hooks.emit(stage, HookContext(stage=stage, settings=settings, data=dict(data)))


def timed_stage(stage: str, settings: Any, started: float, **data: Any) -> None:
    """Emit a stage with ``elapsed_s`` computed from ``started`` (epoch seconds)."""
    import time

    emit_stage(stage, settings, elapsed_s=time.perf_counter() - started, **data)


def write_events(context: HookContext) -> None:
    """Built-in hook: append one JSON line per stage to ``events.jsonl``."""
    settings = context.settings
    directory = Path(settings.output.output_dir)
    target = directory / "events.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"stage": context.stage, **context.data}
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=str) + "\n")


def collect_metrics(context: HookContext) -> None:
    """Built-in hook: record timings per stage in ``data["timings"]``."""
    timings = context.data.setdefault("timings", {})
    timings[context.stage] = context.data.get("elapsed_s")


def register_builtins() -> None:
    """Install the default hooks once."""
    if not hooks.stages():  # pragma: no cover - registry always has stages
        return
    if not hooks._hooks["saved"]:
        hooks.register("saved", write_events)


register_builtins()
