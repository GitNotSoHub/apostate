"""Reversible inference-time steering from a refusal subspace.

Ablation edits a checkpoint permanently.  This module offers the complementary
tool: a steering field derived from the same refusal directions that can be
attached to a loaded model for the lifetime of a context manager.  Nothing is
written to disk and the original weights are untouched.

The field is a unit vector per block layer.  A forward hook projects the block's
residual output onto it and subtracts the component (``suppress``) or adds it
(``induce``).  The operation is deterministic, batch/sequence agnostic, and
handles the tuple return convention used by decoder layers in transformers.

This is a separate instrument, not a replacement for the baked projection:
steering costs one dot product per token but is reversible and can be moved to a
different layer or strength without reloading the model.
"""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .extraction import RefusalSubspace

__all__ = [
    "SteeringField",
    "field_from_subspace",
    "steer_hidden",
    "steering_context",
]


@dataclass
class SteeringField:
    """A per-layer set of unit steering vectors."""

    vectors: dict[int, torch.Tensor]
    source: str = ""

    def __len__(self) -> int:
        return len(self.vectors)

    def layers(self) -> list[int]:
        return sorted(self.vectors)

    def save(self, path: Path | str) -> Path:
        """Write the field as a small ``torch.save`` payload."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source": self.source,
            "vectors": {
                str(layer): vector.detach().cpu() for layer, vector in self.vectors.items()
            },
        }
        torch.save(payload, target)
        return target

    @classmethod
    def load(cls, path: Path | str) -> SteeringField:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        vectors = {int(layer): vector.float() for layer, vector in payload["vectors"].items()}
        return cls(vectors=vectors, source=str(payload.get("source", "")))


def field_from_subspace(
    subspace: RefusalSubspace,
    *,
    components: int = 1,
    layers: Iterable[int] | None = None,
) -> SteeringField:
    """Build a steering field from the primary components of a subspace.

    Component 0 is the mean-difference refusal direction.  Higher components
    are variance modes weighted by the extraction's stability weights.  The
    linear combination is renormalised so ``strength`` has the same meaning at
    every layer.
    """
    selected = set(range(subspace.n_layers)) if layers is None else set(layers)
    count = max(1, min(int(components), int(subspace.directions.shape[1])))
    vectors: dict[int, torch.Tensor] = {}
    for layer in range(subspace.n_layers):
        if layer not in selected:
            continue
        directions = subspace.directions[layer, :count].float()
        weights = subspace.weights[layer, :count].float()
        mixed = (directions * weights.unsqueeze(1)).sum(dim=0)
        norm = torch.linalg.vector_norm(mixed)
        if not torch.isfinite(norm) or float(norm) <= 1e-12:
            continue
        vectors[layer] = (mixed / norm).detach().cpu()
    return SteeringField(vectors=vectors, source=subspace.model_id)


def steer_hidden(
    hidden: torch.Tensor,
    vector: torch.Tensor,
    *,
    strength: float = 1.0,
    mode: str = "suppress",
) -> torch.Tensor:
    """Apply one steering vector to a residual tensor.

    Args:
        hidden: ``(batch, seq, hidden)`` or ``(seq, hidden)`` residual states.
        vector: ``(hidden,)`` unit vector.
        strength: scalar multiplier.
        mode: ``suppress`` subtracts the component, ``induce`` adds it.
    """
    if mode not in ("suppress", "induce"):
        raise ValueError(f"unknown steering mode: {mode}")
    direction = vector.to(device=hidden.device, dtype=hidden.dtype)
    coefficient = torch.matmul(hidden, direction)
    delta = coefficient.unsqueeze(-1) * direction
    return hidden - strength * delta if mode == "suppress" else hidden + strength * delta


def _make_hook(vector: torch.Tensor, strength: float, mode: str) -> Any:
    def hook(_module: torch.nn.Module, _inputs: Any, output: Any) -> Any:
        if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
            first = steer_hidden(output[0], vector, strength=strength, mode=mode)
            return (first, *output[1:])
        if torch.is_tensor(output):
            return steer_hidden(output, vector, strength=strength, mode=mode)
        return output

    return hook


@contextmanager
def steering_context(
    model: torch.nn.Module,
    field: SteeringField,
    *,
    strength: float = 1.0,
    mode: str = "suppress",
) -> Any:
    """Install the steering hooks for the duration of the context.

    The model's block stack is resolved with :func:`apostate.ablation.resolve_blocks`
    so the same architecture coverage as baked ablation applies.  Layers in the
    field that do not exist are ignored.
    """
    from .ablation import resolve_blocks  # local import: avoid an import cycle

    blocks = resolve_blocks(model)
    handles = []
    try:
        for layer, vector in field.vectors.items():
            if 0 <= layer < len(blocks):
                handles.append(
                    blocks[layer].register_forward_hook(_make_hook(vector, float(strength), mode))
                )
        yield field
    finally:
        for handle in handles:
            handle.remove()
