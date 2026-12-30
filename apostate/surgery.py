"""Projection surgery: the small set of edits applied to one weight matrix.

The ablation is one idea — remove a subspace from the residual write path — but
three independent choices determine how much collateral damage it causes:

* **which coefficient** each component receives (attention and MLP do not
  contribute equally, and a single λ over-edits one of them);
* **whether the output scale survives** (orthogonal projection can only shrink
  a row, and a uniformly shrunken write matrix degrades the model for reasons
  unrelated to refusal);
* **whether the bias moves with the weights** (a bias that still carries the
  refusal direction re-introduces part of the signal the projection removed).

This module owns those choices as pure tensor functions. It has no model
handle, no device state and no config import, so the maths can be tested on a
single matrix in isolation and reused by the engine, the sweep and any future
caller.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .utils import orthogonal_project

__all__ = [
    "SurgeryPolicy",
    "preserve_row_norms",
    "project_bias",
    "project_matrix",
    "row_norm_gain",
    "row_norm_gain_from_projection",
]

_EPS = 1e-12


@dataclass(frozen=True)
class SurgeryPolicy:
    """How one matrix is projected.

    Attributes:
        strength: global coefficient λ for this module (already multiplied by
            the layer profile and the component scale).
        norm_preserve: rescale each output row back to its original norm after
            the projection.
        norm_max_gain: upper bound on that rescale. A row that was almost
            entirely inside the removed subspace would otherwise need a huge
            gain, which amplifies noise; the cap trades exactness for stability.
        project_bias: also project the module bias off the same subspace.
    """

    strength: float
    norm_preserve: bool = False
    norm_max_gain: float = 1.5
    project_bias: bool = True

    def __post_init__(self) -> None:
        if self.strength < 0:
            raise ValueError("surgery strength must be >= 0")
        if self.norm_max_gain < 1.0:
            raise ValueError("norm_max_gain must be >= 1 (it may only restore, never shrink)")


def project_matrix(
    weight: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    strength: float,
) -> torch.Tensor:
    """Apply the orthogonal projection to a ``(out, in)`` matrix.

    This is a thin, typed wrapper over :func:`apostate.utils.orthogonal_project`
    so that every surgical edit enters through one door. Norm preservation is a
    separate step because the low-rank path must truncate before rescaling.
    """
    return orthogonal_project(weight, directions, weights, strength)


def row_norm_gain(
    before: torch.Tensor,
    after: torch.Tensor,
    max_gain: float = 1.5,
) -> torch.Tensor:
    """Per-row scale that restores the pre-projection norm, capped.

    One function owns the rule so the in-place surgery and any forward-hook
    replica cannot drift: only upward scaling, a floor on the denominator for
    rows the projection removed entirely, and a hard cap on the gain.

    Args:
        before: row norms of the original matrix, shape ``(..., 1)`` or ``(...,)``.
        after: row norms of the projected matrix, same shape.
        max_gain: upper bound on the scale.

    Returns:
        A tensor of gains in ``[1, max_gain]``.
    """
    floor = torch.clamp(before * 1e-6, min=_EPS)
    return (before / after.clamp_min(floor)).clamp(1.0, float(max_gain))


def row_norm_gain_from_projection(
    before_sq: torch.Tensor,
    dot: torch.Tensor,
    projected_sq: torch.Tensor,
    strength: float,
    max_gain: float = 1.5,
) -> torch.Tensor:
    """The same gain, from the quadratic form of the edited row.

    A forward hook never materialises the edited matrix, so the post-edit row
    norm has to be reconstructed from three per-row statistics: the original
    norm, ``W·d`` and ``||d||²``, where ``d`` is the *signed* unit-strength
    change (``projected - original``, the sign the factors carry). The
    projection is linear in its coefficient, so

    ``||W + λd||² = ||W||² + 2λ(W·d) + λ²||d||²``.

    Mixing the sign up here is invisible at λ ≈ 0 and wrong at every strength a
    real trial uses, so the convention is stated once and imported, never
    reimplemented per caller.

    Args:
        before_sq: squared original row norms.
        dot: per-row ``W·d``.
        projected_sq: squared row norms of the unit change ``d``.
        strength: the coefficient λ.
        max_gain: upper bound on the scale.

    Returns:
        A tensor of gains in ``[1, max_gain]``.
    """
    before = before_sq.clamp_min(0.0).sqrt()
    after_sq = before_sq + 2.0 * float(strength) * dot + (float(strength) ** 2) * projected_sq
    after = after_sq.clamp_min(0.0).sqrt()
    return row_norm_gain(before, after, max_gain)


def preserve_row_norms(
    original: torch.Tensor,
    projected: torch.Tensor,
    max_gain: float = 1.5,
) -> torch.Tensor:
    """Rescale each row of ``projected`` toward the norm of ``original``.

    Only upward scaling is applied: the projection cannot increase a row norm,
    and a downscale would reintroduce shrinkage. Rows whose norm collapsed below
    the numerical floor keep zero signal rather than being amplified.

    Args:
        original: the pre-projection matrix.
        projected: the post-projection matrix, same shape.
        max_gain: cap on the per-row scale factor.

    Returns:
        The rescaled matrix, same dtype and device as ``projected``.
    """
    if original.shape != projected.shape:
        raise ValueError("original and projected must have the same shape")
    before = torch.linalg.vector_norm(original, dim=-1, keepdim=True)
    after = torch.linalg.vector_norm(projected, dim=-1, keepdim=True)
    scaled: torch.Tensor = projected * row_norm_gain(before, after, max_gain)
    return scaled


def project_bias(
    bias: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    strength: float,
) -> torch.Tensor:
    """Project a ``(out,)`` bias vector off the same weighted subspace.

    A bias is a single row in the output space; the projection is the same
    ``b - λ · Vᵀ diag(w) V b`` with the matrix term collapsed to a vector.
    """
    if bias.dim() != 1:
        raise ValueError(f"expected a 1-D bias, got shape {tuple(bias.shape)}")
    if directions.shape[1] != bias.shape[0]:
        raise ValueError(
            "bias/direction mismatch: "
            f"directions {tuple(directions.shape)} vs bias {tuple(bias.shape)}"
        )
    if weights.shape != (directions.shape[0],):
        raise ValueError("weights must have one entry per direction")
    coefficients = directions @ bias
    return bias - strength * (directions.transpose(0, 1) @ (coefficients * weights))
