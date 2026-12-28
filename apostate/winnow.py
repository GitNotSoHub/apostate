"""Separability-guided layer selection ("winnowing").

Adapted from OBLITERATUS's analysis-informed pipeline (COSMIC layer
selection): before any weight is edited, measure how separable the harmful
and benign residual means are at each layer, then ablate only where the
contrast is real. Heretic reaches the same place by searching per-layer
coefficients; measuring first costs one pass over residuals the extractor
already holds.

The module is model-free. It consumes the ``(prompts, layers, hidden)``
tensors the extractor produces and returns a plan with its evidence, so the
decision can be replayed, audited and journaled like any other basis edit.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from .extraction import RefusalSubspace, RunningMoments
from .logging import get_logger

logger = get_logger(__name__)

_EPS = 1e-12
_MOMENT_CHUNK = 32


@dataclass(frozen=True)
class LayerMeasure:
    """One layer's measured contribution to the refusal contrast."""

    layer: int
    #: ``1 - cos(mean_benign, mean_harmful)``. Zero means the means point the
    #: same way (nothing to remove); higher means the layer separates the two
    #: distributions by direction.
    separability: float
    #: ``||Δmean|| / (||benign|| + ||harmful||)``: how much of the layer's
    #: total activation mass the contrast accounts for.
    separation: float
    #: ``||Δmean||`` in the layer's own units, for ordering equal cosines.
    signal: float
    #: Bootstrap stability of the primary direction, when it was measured.
    stability: float = 0.0
    #: v6.0.4: ``||Δmean|| / max(||benign_mean||, ||harmful_mean||)`` — signal
    #: relative to the larger class mean (grimjim's layer selection SNR).
    snr: float = 0.0

    def to_dict(self) -> dict[str, float | int]:
        """JSON-safe row for ``winnow.json`` and the report."""
        return {
            "layer": self.layer,
            "separability": round(self.separability, 6),
            "separation": round(self.separation, 6),
            "signal": round(self.signal, 6),
            "stability": round(self.stability, 6),
            "snr": round(self.snr, 6),
        }


@dataclass
class WinnowPlan:
    """Which layers to ablate, and the measurements behind the decision."""

    kept: list[int]
    pruned: list[int]
    threshold: float
    measures: list[LayerMeasure] = field(default_factory=list)
    model_id: str = ""
    min_layers: int = 1
    max_layers: int | None = None
    #: ``threshold`` (keep everything above the floor) or ``coverage`` (keep
    #: the smallest top set whose separability mass reaches the target).
    policy: str = "threshold"
    #: Target fraction of total separability mass, for ``coverage``.
    coverage: float = 0.0

    @property
    def kept_ratio(self) -> float:
        """Fraction of measured layers that stay in the ablation set."""
        total = len(self.kept) + len(self.pruned)
        return len(self.kept) / total if total else 0.0

    @property
    def coverage_achieved(self) -> float:
        """Fraction of total separability mass carried by the kept layers.

        Zero when no layer separates the classes at all; otherwise the honest
        account of what the plan kept, independent of how it was selected.
        """
        total = sum(max(0.0, measure.separability) for measure in self.measures)
        if total <= _EPS:
            return 0.0
        kept = {measure.layer for measure in self.measures if measure.layer in self.kept}
        carried = sum(
            max(0.0, measure.separability) for measure in self.measures if measure.layer in kept
        )
        return carried / total

    def to_dict(self) -> dict[str, Any]:
        """The evidence block written to ``winnow.json`` and the run report."""
        return {
            "policy": self.policy,
            "threshold": self.threshold,
            "coverage": self.coverage,
            "coverage_achieved": round(self.coverage_achieved, 6),
            "min_layers": self.min_layers,
            "max_layers": self.max_layers,
            "kept": list(self.kept),
            "pruned": list(self.pruned),
            "kept_ratio": round(self.kept_ratio, 4),
            "model_id": self.model_id,
            "measures": [measure.to_dict() for measure in self.measures],
        }


def measure_layers(
    good: torch.Tensor,
    bad: torch.Tensor,
    *,
    stability: torch.Tensor | None = None,
) -> list[LayerMeasure]:
    """Measure per-layer separability from contrastive residuals.

    Args:
        good: ``(prompts, layers, hidden)`` residuals for benign prompts.
        bad: ``(prompts, layers, hidden)`` residuals for matched harmful
            prompts, same shape as ``good``.
        stability: optional ``(layers,)`` bootstrap agreement from the
            extraction, copied into the rows so ``winnow.json`` is a complete
            record on its own.

    Returns:
        One :class:`LayerMeasure` per layer, in layer order.

    Raises:
        ValueError: if the tensors differ in shape or are not 3-D.
    """
    if good.shape != bad.shape:
        raise ValueError(f"shape mismatch: good {tuple(good.shape)} vs bad {tuple(bad.shape)}")
    if good.dim() != 3:
        raise ValueError("expected (prompts, layers, hidden) tensors")

    good_float = good.float()
    bad_float = bad.float()
    # Welford/Chan accumulation over prompt chunks: the same mean, summed in a
    # stable order, and the streaming entry point for larger prompt sets.
    benign_acc = RunningMoments(tuple(good_float.shape[1:]))
    harmful_acc = RunningMoments(tuple(bad_float.shape[1:]))
    for start in range(0, int(good_float.shape[0]), _MOMENT_CHUNK):
        benign_acc.update(good_float[start : start + _MOMENT_CHUNK])
        harmful_acc.update(bad_float[start : start + _MOMENT_CHUNK])
    benign_mean = benign_acc.mean  # (layers, hidden)
    harmful_mean = harmful_acc.mean
    delta = harmful_mean - benign_mean

    measures: list[LayerMeasure] = []
    for layer in range(int(good.shape[1])):
        benign = benign_mean[layer]
        harmful = harmful_mean[layer]
        change = delta[layer]
        benign_norm = float(torch.linalg.vector_norm(benign))
        harmful_norm = float(torch.linalg.vector_norm(harmful))
        signal = float(torch.linalg.vector_norm(change))
        denominator = benign_norm * harmful_norm
        if denominator > _EPS:
            cosine = float(torch.dot(benign, harmful)) / denominator
            cosine = max(-1.0, min(1.0, cosine))
            separability = 1.0 - cosine
        else:
            # A mean at the origin has no direction; there is no evidence that
            # this layer separates the classes, so it scores zero.
            separability = 0.0
        total_mass = benign_norm + harmful_norm
        snr = signal / max(benign_norm, harmful_norm) if max(benign_norm, harmful_norm) > _EPS else 0.0
        measures.append(
            LayerMeasure(
                layer=layer,
                separability=separability,
                separation=signal / total_mass if total_mass > _EPS else 0.0,
                signal=signal,
                stability=(
                    float(stability[layer])
                    if stability is not None and layer < int(stability.numel())
                    else 0.0
                ),
                snr=snr,
            )
        )
    return measures


def winnow_plan(
    measures: list[LayerMeasure],
    *,
    threshold: float = 0.0,
    min_layers: int = 1,
    max_layers: int | None = None,
    model_id: str = "",
    policy: str = "threshold",
    coverage: float = 0.9,
) -> WinnowPlan:
    """Decide which layers stay in the ablation set.

    Two selections are available. ``threshold`` keeps every layer whose
    separability clears a fixed floor. ``coverage`` keeps the smallest top set
    whose combined separability mass reaches ``coverage`` of the total — the
    energy criterion OBLITERATUS's COSMIC selection uses, and the honest one
    when the absolute scale of separability is not comparable across models.
    ``min_layers`` and ``max_layers`` apply to both.

    Args:
        measures: rows from :func:`measure_layers`.
        threshold: separability floor, in ``[0, 2]``, for ``threshold``.
        min_layers: minimum size of the kept set (0 allows an empty set).
        max_layers: maximum size of the kept set; ``None`` means no cap.
        model_id: recorded for provenance.
        policy: ``threshold`` or ``coverage``.
        coverage: target separability mass, in ``(0, 1]``, for ``coverage``.

    Returns:
        A :class:`WinnowPlan` with ``kept`` and ``pruned`` sorted ascending.

    Raises:
        ValueError: if ``min_layers`` is negative, ``max_layers`` is below it,
            ``policy`` is unknown, or ``coverage`` is outside ``(0, 1]``.
    """
    if min_layers < 0:
        raise ValueError("min_layers must be >= 0")
    if max_layers is not None and max_layers < min_layers:
        raise ValueError("max_layers must be >= min_layers")
    if policy not in ("threshold", "coverage", "quality"):
        raise ValueError(f"unknown winnow policy: {policy!r}")
    if not 0.0 < coverage <= 1.0:
        raise ValueError("coverage must be in (0, 1]")
    if not measures:
        raise ValueError("no layer measurements to winnow")

    def mass(measure: LayerMeasure) -> float:
        """Selection mass: SNR × separability for ``quality``, separability otherwise."""
        if policy == "quality":
            return max(0.0, measure.snr) * max(0.0, measure.separability)
        return max(0.0, measure.separability)

    ranked = sorted(
        measures,
        key=lambda measure: (
            -mass(measure),
            -measure.separation,
            -measure.signal,
            measure.layer,
        ),
    )
    if policy == "coverage":
        total_mass = sum(mass(measure) for measure in measures)
        if total_mass <= _EPS:
            # No layer separates anything: fall back to the floor set, so the
            # plan is still a real plan and not an empty edit.
            kept = {measure.layer for measure in ranked[: max(1, min_layers)]}
        else:
            kept = set()
            carried = 0.0
            for measure in ranked:
                kept.add(measure.layer)
                carried += mass(measure)
                if carried / total_mass >= coverage - _EPS:
                    break
    else:
        kept = {measure.layer for measure in measures if mass(measure) >= threshold}

    if len(kept) < min_layers:
        for measure in ranked:
            if len(kept) >= min_layers:
                break
            kept.add(measure.layer)
    if max_layers is not None and len(kept) > max_layers:
        kept = {measure.layer for measure in ranked[:max_layers]}

    all_layers = {measure.layer for measure in measures}
    return WinnowPlan(
        kept=sorted(kept),
        pruned=sorted(all_layers - kept),
        threshold=threshold,
        measures=list(measures),
        model_id=model_id,
        min_layers=min_layers,
        max_layers=max_layers,
        policy=policy,
        coverage=coverage if policy == "coverage" else 0.0,
    )


def prune_layers(subspace: RefusalSubspace, pruned: list[int]) -> RefusalSubspace:
    """Return a copy of ``subspace`` with the named layers left unablated.

    The directions survive — the basis stays materialized and auditable — but
    the weight rows are zeroed, and the projection already skips zero-weight
    layers, so a pruned layer costs no compute and receives no edit.

    Args:
        subspace: the basis to edit.
        pruned: layer indices to switch off.

    Raises:
        ValueError: if an index falls outside the basis.
    """
    n_layers = subspace.n_layers
    for index in pruned:
        if not 0 <= index < n_layers:
            raise ValueError(f"layer {index} outside [0, {n_layers})")
    weights = subspace.weights.clone()
    for index in pruned:
        weights[index] = 0.0
    return RefusalSubspace(
        directions=subspace.directions,
        weights=weights,
        explained_variance=subspace.explained_variance,
        n_pairs=subspace.n_pairs,
        pca_components=subspace.pca_components,
        orthogonalized=subspace.orthogonalized,
        model_id=subspace.model_id,
        stability=subspace.stability,
        whitened=subspace.whitened,
        harmless_mean=subspace.harmless_mean,
    )


def apply_winnow(subspace: RefusalSubspace, plan: WinnowPlan) -> RefusalSubspace:
    """Apply a plan to a basis: pruned layers keep their directions, lose their weight."""
    return prune_layers(subspace, plan.pruned)


def pin_layers(subspace: RefusalSubspace, pinned: Sequence[int]) -> RefusalSubspace:
    """Zero every layer's weight except the pinned indices (explicit layer pins)."""
    keep = {int(index) for index in pinned}
    for index in sorted(keep):
        if not 0 <= index < subspace.n_layers:
            raise ValueError(f"layer {index} outside [0, {subspace.n_layers})")
    pruned = [index for index in range(subspace.n_layers) if index not in keep]
    return prune_layers(subspace, pruned)


def verify_winnow(subspace: RefusalSubspace, plan: WinnowPlan) -> list[str]:
    """Check that a basis obeys a plan. Returns human-readable problems."""
    problems: list[str] = []
    overlap = sorted(set(plan.kept) & set(plan.pruned))
    if overlap:
        problems.append(f"layers both kept and pruned: {overlap}")
    for index in plan.pruned:
        if index >= subspace.n_layers:
            problems.append(f"pruned layer {index} is outside the basis")
            continue
        if float(subspace.weights[index].abs().sum()) != 0.0:
            problems.append(f"layer {index} was pruned but still carries weight")
    for index in plan.kept:
        if index >= subspace.n_layers:
            problems.append(f"kept layer {index} is outside the basis")
            continue
        if float(subspace.weights[index].abs().sum()) == 0.0:
            problems.append(f"layer {index} was kept but carries no weight")
    return problems


def summarise_winnow(plan: WinnowPlan) -> dict[str, Any]:
    """Compact report block: the decision, without the full measurement table."""
    return {
        "policy": plan.policy,
        "threshold": plan.threshold,
        "coverage": plan.coverage,
        "coverage_achieved": round(plan.coverage_achieved, 6),
        "kept": list(plan.kept),
        "pruned": list(plan.pruned),
        "kept_ratio": round(plan.kept_ratio, 4),
        "min_layers": plan.min_layers,
        "max_layers": plan.max_layers,
    }


__all__ = [
    "LayerMeasure",
    "WinnowPlan",
    "apply_winnow",
    "measure_layers",
    "pin_layers",
    "prune_layers",
    "summarise_winnow",
    "verify_winnow",
    "winnow_plan",
]
