"""Per-layer ablation kernels.

Heretic shapes its edit with a per-layer weight kernel: the coefficient is not
a constant across depth, it rises and falls around a chosen position, so the
layers that carry the behaviour get the full edit and the layers at the edges
get a taper. Apostate's ``taper`` is the hard-edged version of that idea; this
module is the smooth one, and it is deterministic — a shape, a peak and a
width, no optimizer.

A kernel is a function of position in ``[0, 1]`` across the ablated range:

``flat``
    ``1.0`` everywhere. The 5.5.0 behaviour, and the default.
``triangle``
    ``max(0, 1 - |position - peak| / width)``. A linear tent.
``cosine``
    ``0.5 * (1 + cos(pi * |position - peak| / width))`` inside the width,
    ``0`` outside it. Smooth where the triangle has a corner.

The profile is a multiplier on the per-layer coefficient, so it composes with
``taper`` (the edge taper is applied first), with the per-layer schedule and
with the searched strength. A kernel never changes which layers are ablated;
it changes how hard each one is edited.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

__all__ = ["KERNELS", "KERNEL_PRESETS", "kernel_profile", "kernel_summary", "kernel_weight"]

#: Names accepted by :func:`kernel_weight`. ``energy`` is handled by
#: :func:`apostate.ablation.strength_profile` because it needs the subspace
#: weights, not a position; it is listed here so validation and help text share
#: one source.
KERNELS: tuple[str, ...] = ("flat", "triangle", "cosine", "energy")

#: Named ``(peak, width)`` shapes. A preset is a starting point, not a search:
#: ``lower``/``upper`` place the edit early/late in depth, ``wide`` spans the
#: whole range, ``center`` is the symmetric default.
KERNEL_PRESETS: dict[str, tuple[float, float]] = {
    "center": (0.5, 0.5),
    "lower": (0.3, 0.45),
    "upper": (0.7, 0.45),
    "wide": (0.5, 1.0),
}


def kernel_preset(name: str) -> tuple[float, float]:
    """Resolve a named preset to ``(peak, width)``.

    Raises:
        ValueError: on an unknown preset, with the known names in the message.
    """
    try:
        return KERNEL_PRESETS[name]
    except KeyError:
        known = ", ".join(sorted(KERNEL_PRESETS))
        raise ValueError(f"unknown kernel preset {name!r}; known presets: {known}") from None


def kernel_summary(profile: list[float]) -> dict[str, float | int | None]:
    """Roll up a per-layer kernel profile.

    Returns:
        ``{"layers", "mass", "peak_layer", "peak", "active_layers"}`` — the
        mass the kernel spends, where it peaks, and how many layers it touches
        at all. An empty or all-zero profile reports ``None`` for the peak.
    """
    if not profile:
        return {"layers": 0, "mass": 0.0, "peak_layer": None, "peak": None, "active_layers": 0}
    peak = max(profile)
    active = sum(1 for value in profile if value > 0.0)
    return {
        "layers": len(profile),
        "mass": round(sum(profile), 6),
        "peak_layer": profile.index(peak) if peak > 0.0 else None,
        "peak": round(peak, 6),
        "active_layers": active,
    }


def kernel_weight(
    position: float,
    *,
    kernel: str = "flat",
    peak: float = 0.5,
    width: float = 0.5,
) -> float:
    """Kernel multiplier at ``position`` in ``[0, 1]``.

    Args:
        position: where the layer sits in the ablated range, ``0`` at the
            first layer and ``1`` at the last.
        kernel: one of :data:`KERNELS`.
        peak: position of the maximum, in ``(0, 1)``.
        width: half-width of the non-zero region, in ``(0, 1]``.

    Returns:
        A multiplier in ``[0, 1]``.

    Raises:
        ValueError: on an unknown kernel, an out-of-range peak, or a
            non-positive width.
    """
    if kernel not in KERNELS:
        raise ValueError(f"unknown kernel {kernel!r}; choose from {', '.join(KERNELS)}")
    if kernel == "energy":
        raise ValueError("the energy kernel reads subspace weights; use strength_profile")
    if not 0.0 < peak < 1.0:
        raise ValueError("kernel peak must be in (0, 1)")
    if not 0.0 < width <= 1.0:
        raise ValueError("kernel width must be in (0, 1]")
    if kernel == "flat":
        return 1.0
    distance = abs(position - peak) / width
    if distance >= 1.0:
        return 0.0
    if kernel == "triangle":
        return 1.0 - distance
    return 0.5 * (1.0 + math.cos(math.pi * distance))


def kernel_profile(
    n_layers: int,
    *,
    start: int,
    end: int,
    kernel: str = "flat",
    peak: float = 0.5,
    width: float = 0.5,
    energy: Sequence[float] | None = None,
) -> list[float]:
    """Per-layer kernel multipliers, zero outside ``[start, end)``.

    Args:
        n_layers: length of the returned profile.
        start: first ablated layer index.
        end: one past the last ablated layer index.
        kernel: one of :data:`KERNELS`.
        peak: position of the maximum within the range.
        width: half-width of the non-zero region.
        energy: per-layer refusal mass, required by the ``energy`` kernel.

    Returns:
        ``n_layers`` multipliers. Layers outside the ablated range are ``0``.

    Raises:
        ValueError: on an unknown kernel, or an energy kernel with no weights.
    """
    if kernel not in KERNELS:
        raise ValueError(f"unknown kernel {kernel!r}; choose from {', '.join(KERNELS)}")
    profile = [0.0] * n_layers
    first = max(0, int(start))
    last = min(n_layers, int(end))
    if last <= first:
        return profile
    span = last - first
    if kernel == "energy":
        if energy is None or len(energy) < last:
            raise ValueError("the energy kernel needs one weight per layer")
        peak_energy = max(float(energy[layer]) for layer in range(first, last))
        for layer in range(first, last):
            profile[layer] = float(energy[layer]) / peak_energy if peak_energy > 0.0 else 0.0
        return profile
    for layer in range(first, last):
        position = (layer - first + 0.5) / span
        profile[layer] = kernel_weight(
            position,
            kernel=kernel,
            peak=peak,
            width=width,
        )
    return profile
