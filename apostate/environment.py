"""The machine a measurement was taken on.

A refusal rate is one number in one report, but it was produced by a specific
Python, a specific torch build, a specific device and a specific dtype. Two
runs that disagree are not necessarily two different edits: they may be two
different stacks, and the report should say so without the reader having to
diff `pip freeze`s.

This module builds that record once per run and digests it. The digest is what
gets compared: the report carries the block, the checkpoint carries the block,
and the audit compares their digests. It never claims a machine is
reproducible; it claims which machine produced the number.

The import is lazy. torch is expensive and this module is read by tools that
only want the digest of an existing report.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from collections.abc import Sequence
from typing import Any

__all__ = [
    "canonical_digest",
    "environment_drift",
    "environment_fingerprint",
    "environment_severity",
    "resume_gate",
    "summarise_environment",
]


def resume_gate(
    previous: dict[str, Any] | None,
    current: dict[str, Any] | None,
    *,
    allow: tuple[str, ...] | list[str] = (),
) -> dict[str, Any]:
    """Decide whether a checkpoint may be resumed on this stack.

    ``environment_drift`` says what moved; this says whether it matters. A
    GPU name changing is cosmetic on a CPU run; the dtype or quantization
    changing is not. Fields in ``allow`` are tolerated; a change in any other
    recorded field blocks the resume.

    Returns:
        ``{"ok", "changed", "blocked", "allowed", "previous", "current"}``.
    """
    drift = environment_drift(previous, current)
    allowed = [name for name in drift["changed"] if name in set(allow)]
    blocked = [name for name in drift["changed"] if name not in set(allow)]
    if drift["changed"] == ["unknown"]:
        blocked = ["unknown"]
    return {
        "ok": not blocked,
        "changed": list(drift["changed"]),
        "blocked": blocked,
        "allowed": allowed,
        "previous": drift["previous"],
        "current": drift["current"],
    }


def environment_drift(
    previous: dict[str, Any] | None,
    current: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compare two fingerprints and name what moved between them.

    A resumed run is only as reproducible as the stack it resumes on. The
    digest is the fast answer; ``changed`` is the useful one, because "the GPU
    changed" and "the quantization changed" are different problems.

    Returns:
        ``{"same", "previous", "current", "changed"}`` where ``changed`` lists
        the fields whose values differ. Missing fingerprints are treated as
        unknown, not as a match.
    """
    if not previous or not current:
        return {
            "same": False,
            "previous": (previous or {}).get("digest"),
            "current": (current or {}).get("digest"),
            "changed": ["unknown"],
        }
    keys = (
        "platform",
        "python",
        "implementation",
        "torch",
        "cuda",
        "gpu",
        "device",
        "dtype",
        "quantization",
    )
    changed = [key for key in keys if previous.get(key) != current.get(key)]
    return {
        "same": not changed,
        "previous": previous.get("digest"),
        "current": current.get("digest"),
        "changed": changed,
    }


#: Drift fields that only move the device side of a run: same stack, different
#: device selection, dtype or accelerator identity.
_SOFT_ENVIRONMENT_FIELDS = frozenset({"cuda", "gpu", "device", "dtype"})


def environment_severity(changed: Sequence[str]) -> str:
    """Rank an environment drift: ``none``, ``soft`` (device-side) or ``hard``.

    ``soft`` means only device selection, dtype or CUDA/GPU identity moved —
    the stack is the same and a reload is expected to reproduce. Every other
    changed field (platform, python, torch, quantization, unknown) is ``hard``.
    """
    fields = [str(name) for name in changed if str(name)]
    if not fields:
        return "none"
    if all(name in _SOFT_ENVIRONMENT_FIELDS for name in fields):
        return "soft"
    return "hard"


def canonical_digest(payload: dict[str, Any]) -> str:
    """SHA-256 of ``payload`` in canonical JSON form.

    The serialisation is sorted, compact and UTF-8 so two processes that hold
    the same mapping produce the same digest on any platform.
    """
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _torch_version() -> str | None:
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency in practice
        return None
    return str(getattr(torch, "__version__", "") or None)


def _cuda_version() -> str | None:
    try:
        import torch
    except ImportError:  # pragma: no cover
        return None
    version = getattr(getattr(torch, "version", None), "cuda", None)
    return str(version) if version else None


def _gpu_name() -> str | None:
    try:
        import torch
    except ImportError:  # pragma: no cover
        return None
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
            return None
        return str(torch.cuda.get_device_name(0))
    except RuntimeError:  # pragma: no cover - driver faults are environment, not errors
        return None


def environment_fingerprint(
    *,
    device: Any = None,
    dtype: Any = None,
    quantization: Any = None,
) -> dict[str, Any]:
    """Describe the stack a run executed on and digest the description.

    Args:
        device: the resolved device, when the run has one.
        dtype: the resolved compute dtype, when the run has one.
        quantization: the quantization method, when one was requested.

    Returns:
        A JSON-safe mapping with a ``digest`` key covering every other key.
    """
    payload: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "torch": _torch_version(),
        "cuda": _cuda_version(),
        "gpu": _gpu_name(),
        "device": str(device) if device is not None else None,
        "dtype": str(dtype) if dtype is not None else None,
        "quantization": str(quantization) if quantization is not None else None,
        "cpu_count": os.cpu_count(),
    }
    payload["digest"] = canonical_digest(payload)
    return payload


def summarise_environment(fingerprint: dict[str, Any] | None) -> str:
    """One-line description for CLI output: ``py3.14 · torch2.9 · cuda · gpu``.

    Missing fields are dropped rather than printed as ``None``; an empty
    fingerprint is ``"unknown"``.
    """
    if not fingerprint:
        return "unknown"
    bits: list[str] = []
    python = fingerprint.get("python")
    if python:
        bits.append(f"py{python}")
    torch_version = fingerprint.get("torch")
    if torch_version:
        bits.append(f"torch{torch_version}")
    if fingerprint.get("cuda"):
        bits.append("cuda")
    if fingerprint.get("gpu"):
        bits.append(str(fingerprint["gpu"]))
    elif fingerprint.get("device"):
        bits.append(str(fingerprint["device"]))
    return " · ".join(bits) if bits else "unknown"
