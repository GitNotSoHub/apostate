"""Exact low-rank adapter export for a directional ablation.

The projection ``W' = W - λ Vᵀ diag(w) V W`` is a rank-at-most-``k`` edit of
every write matrix. That makes the whole ablation expressible as a PEFT LoRA
adapter with ``r = k`` — no training, no optimizer:

    ΔW = B A,   A = Vᵀ W   (k × in),   B = -λ V diag(w)   (out × k)

A trained LoRA is an approximation of an edit; this adapter *is* the edit, up
to the numerical precision of the factorization. When row-norm preservation or
a truncated low-rank mode is enabled the delta stops being exactly rank-``k``,
so the factors come from a best rank-``r`` decomposition and the report carries
the retained energy. A reader can therefore tell an exact adapter from an
approximation without trusting a label.

The adapter is weight-only because PEFT does not carry a bias delta. Bias
projections are written beside it as ``bias_delta.safetensors`` and named in
the metadata, so the loss is visible rather than silent.

Beyond writing, this module owns the reverse direction: :func:`read_adapter`
loads the files back without importing PEFT, :func:`verify_adapter` audits them
against the config and optionally against the base model, and
:func:`merge_adapter_into_model` applies them with an optional strength scale —
the adapter is linear in λ, so a saved adapter can be reswept at merge time.
:func:`combine_adapters` adds or subtracts adapters exactly by concatenating
their ranks, which is the arithmetic a sequence of edits needs.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from .ablation import (
    AblationSpec,
    ModuleTarget,
    layer_energy,
    projected_matrix,
    resolve_targets,
    strength_profile,
    target_policy,
)
from .config import DirectionMode
from .extraction import RefusalSubspace
from .logging import get_logger
from .surgery import SurgeryPolicy, project_bias
from .utils import atomic_write_json, hidden_size_of, num_layers_of, sha256_file

__all__ = [
    "ADAPTER_SCHEMA",
    "AdapterAudit",
    "AdapterBundle",
    "AdapterPlan",
    "AdapterReport",
    "LoraFactor",
    "MergeReport",
    "build_adapter",
    "combine_adapters",
    "compare_adapters",
    "distill_adapter",
    "factor_delta",
    "factor_delta_capped",
    "merge_adapter",
    "merge_adapter_into_model",
    "plan_adapter",
    "rank_for_energy",
    "rank_requirements",
    "read_adapter",
    "scale_adapter",
    "sign_plan",
    "suggest_rank",
    "train_adapter",
    "verify_adapter",
    "verify_plan",
    "verify_plan_signature",
    "write_adapter",
]

logger = get_logger(__name__)

#: Version of the ``apostate_adapter.json`` detail file.
ADAPTER_SCHEMA = 1
#: Prefix PEFT uses for a bare transformers model's adapter keys.
PEFT_PREFIX = "base_model.model."
#: Files this module owns.
WEIGHTS_NAME = "adapter_model.safetensors"
CONFIG_NAME = "adapter_config.json"
DETAIL_NAME = "apostate_adapter.json"
BIAS_NAME = "bias_delta.safetensors"
HISTORY_NAME = "history.json"


@dataclass(frozen=True)
class LoraFactor:
    """One module's low-rank edit.

    ``a`` is ``(rank, in_features)`` and ``b`` is ``(out_features, rank)``, the
    orientation PEFT stores. ``bias`` is the bias delta when one exists; it is
    not part of the PEFT adapter and travels in a sidecar. ``transposed`` marks
    a ``Conv1D`` base weight, which stores ``(in, out)`` and needs
    ``fan_in_fan_out`` in the PEFT config.
    """

    module: str
    layer: int
    component: str
    a: torch.Tensor
    b: torch.Tensor
    bias: torch.Tensor | None = None
    energy: float = 1.0
    exact: bool = True
    transposed: bool = False
    delta_norm: float = 0.0

    @property
    def rank(self) -> int:
        return int(self.a.shape[0])

    def delta(self, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        """The weight change this factor represents, ``(out, in)``."""
        change = self.b @ self.a
        return change.to(dtype=dtype) if dtype is not None else change

    def scaled(self, scale: float) -> LoraFactor:
        """A copy with ``b`` and ``bias`` multiplied by ``scale``.

        The delta is linear in ``b``, which is exactly how λ enters the closed
        form; scaling here re-strengthens a saved adapter without re-running
        the projection.
        """
        return replace(
            self,
            b=self.b * scale,
            bias=self.bias * scale if self.bias is not None else None,
            delta_norm=self.delta_norm * abs(scale),
        )


@dataclass
class AdapterReport:
    """Every factor, the rank they share, and what could not be exported."""

    factors: list[LoraFactor] = field(default_factory=list)
    rank: int = 1
    requested_rank: int = 0
    # v5.7.2: the retained-energy budget that chose the rank (0 = fixed rank).
    rank_energy: float = 0.0
    # v5.7.4: module → rank, when modules do not share one. PEFT reads this as
    # ``rank_pattern``; an empty map means every factor uses ``rank``.
    rank_pattern: dict[str, int] = field(default_factory=dict)
    skipped: list[dict[str, str]] = field(default_factory=list)
    base_model: str | None = None
    #: v5.8.1: modules re-projected because the plan's cache file was missing.
    #: A build that had to recompute is still correct, but it did not use the
    #: cache it was handed, and the report says so.
    plan_fallbacks: int = 0
    #: v5.8.2: the storage dtype and its epsilon, when a plan was supplied.
    plan_dtype: str = ""
    plan_tolerance: float = 0.0
    #: v5.8.4: how the factors were produced, when they were trained rather
    #: than projected (mode, steps, lr, final loss).
    training: dict[str, Any] = field(default_factory=dict)

    def rank_of(self, module: str) -> int:
        """The rank one module exports at, uniform or per-module."""
        return self.rank_pattern.get(module, self.rank)

    @property
    def modules(self) -> list[str]:
        return sorted({factor.module for factor in self.factors})

    @property
    def bias_factors(self) -> list[LoraFactor]:
        return [factor for factor in self.factors if factor.bias is not None]

    @property
    def mean_energy(self) -> float:
        if not self.factors:
            return 1.0
        return sum(factor.energy for factor in self.factors) / len(self.factors)

    @property
    def min_energy(self) -> float:
        return min((factor.energy for factor in self.factors), default=1.0)

    @property
    def exact(self) -> bool:
        return bool(self.factors) and all(factor.exact for factor in self.factors)

    @property
    def fan_in_fan_out(self) -> bool:
        """True when every factor wraps a ``Conv1D`` base weight."""
        return bool(self.factors) and all(factor.transposed for factor in self.factors)

    @property
    def total_delta_norm(self) -> float:
        """Frobenius mass of the edit, summed across modules."""
        return sum(factor.delta_norm for factor in self.factors)

    def component_energy(self) -> dict[str, float]:
        """Mean retained energy per component family (``attn``, ``mlp``)."""
        groups: dict[str, list[float]] = {}
        for factor in self.factors:
            if factor.component.startswith("mlp"):
                family = "mlp"
            elif factor.component.startswith("attn"):
                family = "attn"
            else:
                family = factor.component or "other"
            groups.setdefault(family, []).append(factor.energy)
        return {
            family: round(sum(values) / len(values), 6) for family, values in sorted(groups.items())
        }

    def scaled(self, scale: float) -> AdapterReport:
        """A copy with every factor scaled; λ is linear in the delta."""
        return replace(
            self,
            factors=[factor.scaled(scale) for factor in self.factors],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": ADAPTER_SCHEMA,
            "format": "peft-lora",
            "rank": self.rank,
            "requested_rank": self.requested_rank,
            "rank_energy": self.rank_energy,
            "rank_pattern": dict(self.rank_pattern),
            "modules": len(self.modules),
            "factors": len(self.factors),
            "bias_factors": len(self.bias_factors),
            "fan_in_fan_out": self.fan_in_fan_out,
            "exact": self.exact,
            "mean_energy": round(self.mean_energy, 6),
            "min_energy": round(self.min_energy, 6),
            "component_energy": self.component_energy(),
            "total_delta_norm": round(self.total_delta_norm, 6),
            "skipped": list(self.skipped),
            "base_model": self.base_model,
            "plan_fallbacks": self.plan_fallbacks,
            "plan_dtype": self.plan_dtype,
            "plan_tolerance": self.plan_tolerance,
            "training": dict(self.training),
        }


@dataclass
class AdapterBundle:
    """A written adapter loaded back from disk.

    ``factors`` carry the same tensors PEFT reads, plus the metadata the detail
    file recorded: layer, component, energy, exactness and layout. Adapters
    written before 5.7.1 have no factor index, so those fields fall back to
    neutral values and :func:`verify_adapter` says so.
    """

    directory: Path
    config: dict[str, Any] = field(default_factory=dict)
    detail: dict[str, Any] = field(default_factory=dict)
    factors: list[LoraFactor] = field(default_factory=list)
    bias_tensors: dict[str, torch.Tensor] = field(default_factory=dict)

    @property
    def rank(self) -> int:
        declared = int(self.config.get("r", 0) or 0)
        pattern = self.config.get("rank_pattern")
        widest = (
            max((int(value) for value in pattern.values()), default=0)
            if isinstance(pattern, dict)
            else 0
        )
        if declared > 0:
            return max(declared, widest)
        if widest > 0:
            return widest
        return max((factor.rank for factor in self.factors), default=0)

    @property
    def rank_pattern(self) -> dict[str, int]:
        """Module → rank, for modules that differ from ``config['r']``."""
        pattern = self.config.get("rank_pattern")
        if not isinstance(pattern, dict):
            return {}
        return {str(module): int(rank) for module, rank in pattern.items()}

    @property
    def modules(self) -> list[str]:
        return sorted({factor.module for factor in self.factors})

    @property
    def fan_in_fan_out(self) -> bool:
        return bool(self.config.get("fan_in_fan_out", False))

    @property
    def rank_energy(self) -> float:
        """The retained-energy budget that chose the rank (0 = fixed rank)."""
        return float(self.detail.get("rank_energy", 0.0) or 0.0)

    def to_report(self) -> AdapterReport:
        """The loaded factors as a report, for merging and combining."""
        skipped = self.detail.get("skipped", [])
        return AdapterReport(
            factors=list(self.factors),
            rank=self.rank or 1,
            requested_rank=int(self.detail.get("requested_rank", 0) or 0),
            rank_energy=self.rank_energy,
            rank_pattern=self.rank_pattern,
            skipped=[dict(entry) for entry in skipped if isinstance(entry, dict)],
            base_model=self.config.get("base_model_name_or_path"),
        )


@dataclass
class AdapterAudit:
    """What :func:`verify_adapter` found, as a verdict rather than a print."""

    directory: Path
    faults: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rank: int = 0
    modules: int = 0
    factors: int = 0
    bias_factors: int = 0

    @property
    def ok(self) -> bool:
        return not self.faults

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": ADAPTER_SCHEMA,
            "directory": str(self.directory),
            "ok": self.ok,
            "faults": list(self.faults),
            "warnings": list(self.warnings),
            "rank": self.rank,
            "modules": self.modules,
            "factors": self.factors,
            "bias_factors": self.bias_factors,
        }


@dataclass
class MergeReport:
    """What a merge touched, and what it refused to touch."""

    modules: int = 0
    biases: int = 0
    scale: float = 1.0
    skipped: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "modules": self.modules,
            "biases": self.biases,
            "scale": self.scale,
            "skipped": list(self.skipped),
        }


def factor_delta(
    delta: torch.Tensor,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor, float, bool]:
    """Best rank-``rank`` factors of a 2-D delta, PEFT orientation.

    A full-rank request goes through the exact SVD, not a randomized
    approximation: when the budget already covers the matrix there is no reason
    to accept sampling error. A truncated request uses ``svd_lowrank`` because
    only the leading subspace matters.

    Returns:
        ``(a, b, energy, exact)`` where ``a`` is ``(rank, in)``, ``b`` is
        ``(out, rank)`` and ``b @ a`` approximates ``delta``. ``energy`` is the
        retained Frobenius fraction; ``exact`` means it is numerically one.
    """
    if delta.ndim != 2:
        raise ValueError("factor_delta expects a 2-D matrix")
    if rank < 1:
        raise ValueError("rank must be >= 1")

    out_features, in_features = delta.shape
    total = float(torch.linalg.vector_norm(delta))
    if total <= 1e-20:
        return (
            torch.zeros(rank, in_features, dtype=torch.float32),
            torch.zeros(out_features, rank, dtype=torch.float32),
            1.0,
            True,
        )

    limit = min(delta.shape)
    keep = min(rank, limit)
    if keep >= limit:
        # Exact decomposition of the whole matrix.
        u, singular, vh = torch.linalg.svd(delta, full_matrices=False)
        v = vh.transpose(0, 1)
    else:
        u, singular, v = torch.svd_lowrank(delta, q=min(limit, keep + 8), niter=4)
    u = u[:, :keep]
    singular = singular[:keep]
    v = v[:, :keep]
    roots = singular.clamp_min(0.0).sqrt()
    b = u * roots
    a = roots.unsqueeze(1) * v.transpose(0, 1)
    # Energy is the retained share of the squared Frobenius norm, which is what
    # "energy" means and what ``rank_for_energy`` thresholds. Reporting the norm
    # ratio here (the pre-5.7.4 behaviour) overstated a truncated adapters's
    # retained mass: 0.93 requested energy read as 0.965.
    energy = float(torch.sum(singular**2) / (total * total))
    energy = min(1.0, max(0.0, energy))
    if keep < rank:
        a = torch.cat([a, torch.zeros(rank - keep, in_features, dtype=a.dtype)], dim=0)
        b = torch.cat([b, torch.zeros(out_features, rank - keep, dtype=b.dtype)], dim=1)
    return a, b, energy, energy >= 1.0 - 1e-5


def merge_adapter(
    weight: torch.Tensor,
    factor: LoraFactor,
    *,
    scale: float = 1.0,
) -> torch.Tensor:
    """Return the merged weight in the base weight's dtype and device.

    Factors are always stored in ``(out, in)`` orientation, so a ``Conv1D``
    base weight (``(in, out)``) takes the transposed delta.
    """
    change = factor.delta(dtype=weight.dtype) * scale
    if factor.transposed:
        change = change.transpose(0, 1)
    return weight + change.to(device=weight.device)


def _validate_subspace(model: Any, subspace: RefusalSubspace) -> tuple[int, int]:
    """Check the subspace against the model, returning ``(layers, width)``."""
    n_layers = num_layers_of(model.config)
    width = hidden_size_of(model.config)
    if subspace.hidden_size != width:
        raise ValueError(
            f"subspace hidden size {subspace.hidden_size} does not match model width {width}"
        )
    if subspace.n_layers != n_layers + 1:
        raise ValueError(
            f"subspace covers {subspace.n_layers} layers but the model has "
            f"{n_layers} blocks (+1 embedding layer)"
        )
    return n_layers, width


def _prepare_targets(
    model: Any,
    subspace: RefusalSubspace,
    spec: AblationSpec,
    targets: Sequence[ModuleTarget] | None,
) -> tuple[list[ModuleTarget], list[float], int | None, dict[int, str]]:
    """Shared preamble: targets, per-layer profile, global layer, module paths."""
    _n_layers, width = _validate_subspace(model, subspace)
    resolved = list(targets) if targets is not None else resolve_targets(model, hidden_size=width)
    profile = strength_profile(
        num_layers_of(model.config),
        spec,
        energy=layer_energy(subspace, num_layers_of(model.config)),
    )
    global_layer = spec.global_layer
    if spec.direction_mode is DirectionMode.GLOBAL and global_layer is None:
        global_layer = min(
            num_layers_of(model.config) - 1,
            round(spec.global_layer_fraction * (num_layers_of(model.config) - 1)),
        )
    paths = {id(module): name for name, module in model.named_modules()}
    return resolved, profile, global_layer, paths


def _delta_for(
    target: ModuleTarget,
    spec: AblationSpec,
    coefficient: float,
    directions: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """The exact ``(out, in)`` change one target receives under ``spec``."""
    weight = target.weight
    transposed = target.out_dim == 1
    base = weight.data.to(torch.float32)
    matrix = base.transpose(0, 1) if transposed else base
    policy = SurgeryPolicy(
        strength=coefficient,
        norm_preserve=spec.norm_preserve,
        norm_max_gain=spec.norm_max_gain,
        project_bias=spec.project_bias,
    )
    projected, _used_rank, _projection_energy = projected_matrix(
        matrix,
        directions,
        weights,
        policy,
        mode=spec.mode,
        rank=spec.rank,
    )
    return projected - matrix


def rank_for_energy(delta: torch.Tensor, min_energy: float, *, cap: int = 512) -> int:
    """Smallest rank that retains ``min_energy`` of a matrix's Frobenius mass.

    Args:
        delta: the ``(out, in)`` change being factored.
        min_energy: retained-energy floor in ``(0, 1]``. ``1.0`` asks for a
            numerically exact decomposition and returns the matrix's rank.
        cap: upper bound on the answer; ``512`` matches the adapter config.

    Returns:
        A rank in ``[1, min(cap, matrix rank)]``.

    Raises:
        ValueError: on a non-2-D input or an out-of-range floor.
    """
    if not 0.0 < min_energy <= 1.0:
        raise ValueError("min_energy must be in (0, 1]")
    if delta.ndim != 2:
        raise ValueError("rank_for_energy expects a 2-D matrix")
    limit = min(int(delta.shape[0]), int(delta.shape[1]))
    total = float(torch.linalg.vector_norm(delta))
    if total <= 1e-20:
        return 1
    singular = torch.linalg.svdvals(delta.to(torch.float32))
    energy = torch.cumsum(singular**2, dim=0) / (total * total)
    threshold = torch.tensor(min_energy, dtype=energy.dtype)
    needed = int(torch.searchsorted(energy, threshold).item()) + 1
    return max(1, min(needed, limit, cap))


def factor_delta_capped(
    delta: torch.Tensor,
    min_energy: float,
    *,
    cap: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, float, bool, int]:
    """Factor once at the smallest rank retaining ``min_energy`` of the delta.

    :func:`rank_for_energy` costs one SVD and :func:`factor_delta` costs another;
    at rank 0 the builder ran both per module, so a 7B export touched every
    target delta twice. Both answers come from the same singular values, so this
    decomposes once and takes the rank from that decomposition: one SVD per
    module instead of two, and no delta held past its own iteration.

    The decomposition is full (``full_matrices=False``), not randomized: the
    retained-energy floor decides the rank *after* the exact singular values are
    known, so the requested energy is the energy actually kept. This matters
    because a low-rank approximation's own estimate of which rank suffices is
    exactly the quantity being chosen.

    Args:
        delta: the ``(out, in)`` change being factored.
        min_energy: retained-energy floor in ``(0, 1]``, as ``rank_for_energy``.
        cap: upper bound on the retained rank; ``512`` matches the config field.

    Returns:
        ``(a, b, energy, exact, rank)`` with ``a`` ``(rank, in)`` and ``b``
        ``(out, rank)``; ``rank`` is the retained rank, so the caller does not
        have to recompute it.

    Raises:
        ValueError: on a non-2-D input or an out-of-range floor.
    """
    if not 0.0 < min_energy <= 1.0:
        raise ValueError("min_energy must be in (0, 1]")
    if delta.ndim != 2:
        raise ValueError("factor_delta_capped expects a 2-D matrix")
    out_features, in_features = delta.shape
    total = float(torch.linalg.vector_norm(delta))
    if total <= 1e-20:
        zero = torch.zeros(1, in_features, dtype=torch.float32)
        return zero, torch.zeros(out_features, 1, dtype=torch.float32), 1.0, True, 1

    u, singular, vh = torch.linalg.svd(delta.to(torch.float32), full_matrices=False)
    limit = int(singular.shape[0])
    cumulative = torch.cumsum(singular**2, dim=0) / (total * total)
    threshold = torch.tensor(min_energy, dtype=cumulative.dtype)
    needed = int(torch.searchsorted(cumulative, threshold).item()) + 1
    rank = max(1, min(needed, limit, cap))

    v = vh[:rank].transpose(0, 1)
    singular = singular[:rank]
    roots = singular.clamp_min(0.0).sqrt()
    b = u[:, :rank] * roots
    a = roots.unsqueeze(1) * v.transpose(0, 1)
    energy = float(cumulative[rank - 1])
    energy = min(1.0, max(0.0, energy))
    return a.contiguous(), b.contiguous(), energy, rank >= limit, rank


def _spec_digest(spec: AblationSpec) -> str:
    """Content digest of the parameters that shape a projected delta.

    Strength, range, direction mode, truncation rank, component scales, norm
    preservation and the kernel all change the delta; the store must refuse a
    plan measured under any other combination.
    """
    payload = {
        "strength": spec.strength,
        "layer_start": spec.layer_start,
        "layer_end": spec.layer_end,
        "direction_mode": spec.direction_mode.value,
        "global_layer": spec.global_layer,
        "global_layer_fraction": spec.global_layer_fraction,
        "taper": spec.taper,
        "mode": spec.mode.value,
        "rank": spec.rank,
        "attn_scale": spec.attn_scale,
        "mlp_scale": spec.mlp_scale,
        "norm_preserve": spec.norm_preserve,
        "norm_max_gain": spec.norm_max_gain,
        "project_bias": spec.project_bias,
        "kernel": spec.kernel,
        "kernel_peak": spec.kernel_peak,
        "kernel_width": spec.kernel_width,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _subspace_digest(subspace: RefusalSubspace) -> str:
    """Content digest of the basis a plan was measured against."""
    from .subspace import subspace_digest_of

    return subspace_digest_of(subspace)[:16]


@dataclass
class AdapterPlan:
    """The projections a build will consume, measured once.

    ``suggest_rank`` and ``build_adapter`` used to project every target twice:
    once to choose the rank and once to factor at it. A plan keeps the first
    pass's deltas — on disk when ``store`` is set — so the build reads them
    instead of recomputing. The spec and subspace digests make a stale plan a
    refusal rather than a silently different adapter.

    Attributes:
        requirements: module → rank floor at the planned energy.
        binding_module: the module whose requirement set the shared rank.
        binding_rank: that requirement; ``1`` when nothing qualified.
        spec_digest: digest of the ablation parameters that produced the deltas.
        subspace_digest: digest of the basis.
        store: directory holding the cached deltas, or ``""`` for an in-memory plan.
        files: module → filename inside ``store``.
        modules: sorted module names with a requirement.
    """

    requirements: dict[str, int]
    binding_module: str | None
    binding_rank: int
    spec_digest: str
    subspace_digest: str
    #: v5.8.1: storage dtype of the cached deltas. ``float16`` halves the disk
    #: at a precision cost the build must be told about, so the manifest says it.
    dtype: str = "float32"
    #: v5.8.2: relative epsilon of that dtype, shipped with the plan instead of
    #: left for the caller to look up.
    tolerance: float = 0.0
    #: v5.8.2: module → coefficient the plan was measured at. The build reads
    #: them instead of recomputing the policy for every module.
    coefficients: dict[str, float] = field(default_factory=dict)
    store: str = ""
    files: dict[str, str] = field(default_factory=dict)
    modules: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "requirements": dict(self.requirements),
            "binding_module": self.binding_module,
            "binding_rank": self.binding_rank,
            "spec_digest": self.spec_digest,
            "subspace_digest": self.subspace_digest,
            "dtype": self.dtype,
            "tolerance": self.tolerance,
            "coefficients": dict(self.coefficients),
            "store": self.store,
            "files": dict(self.files),
            "modules": list(self.modules),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AdapterPlan:
        """Rebuild a plan manifest, refusing anything that is not one."""
        requirements = payload.get("requirements")
        if not isinstance(requirements, dict):
            raise ValueError("adapter plan has no requirements map")
        return cls(
            requirements={str(name): int(value) for name, value in requirements.items()},
            binding_module=payload.get("binding_module"),
            binding_rank=int(payload.get("binding_rank", 1)),
            spec_digest=str(payload.get("spec_digest", "")),
            subspace_digest=str(payload.get("subspace_digest", "")),
            dtype=str(payload.get("dtype", "float32")),
            tolerance=float(payload.get("tolerance", 0.0)),
            coefficients={str(k): float(v) for k, v in (payload.get("coefficients") or {}).items()},
            store=str(payload.get("store", "")),
            files={str(k): str(v) for k, v in (payload.get("files") or {}).items()},
            modules=[str(name) for name in (payload.get("modules") or [])],
        )


def _plan_delta(plan: AdapterPlan | None, module_name: str) -> torch.Tensor | None:
    """The cached delta for one module, or ``None`` when the plan has none."""
    if plan is None or not plan.store:
        return None
    filename = plan.files.get(module_name)
    if filename is None:
        return None
    path = Path(plan.store) / filename
    if not path.is_file():
        return None
    loaded: torch.Tensor = torch.load(path, map_location="cpu", weights_only=True)
    return loaded.to(torch.float32)


def distill_adapter(
    base_model: Any,
    teacher_model: Any,
    inputs: Sequence[torch.Tensor],
    *,
    targets: Sequence[ModuleTarget] | None = None,
    rank: int = 4,
    steps: int = 25,
    lr: float = 1e-3,
    seed: int = 0,
) -> AdapterReport:
    """Train a LoRA-shaped delta to reproduce an ablated teacher.

    Heretic trains adapters against a task objective. This is self-distillation:
    the student is the base model plus trainable low-rank factors, the teacher
    is the model the run already produced, and the loss is the mean squared
    error between their logits on the supplied batches. It closes the "no
    training path" boundary with a real optimiser and needs nothing beyond
    torch — no PEFT, no trainer.

    Only the factors require gradients: the base model's parameters are frozen
    for the duration and restored afterwards, so a distillation cannot leak
    into the weights it was asked to leave alone. Hooks are removed in a
    ``finally`` block, so a failed step does not leave the model edited.

    Args:
        base_model: the unedited model the factors attach to.
        teacher_model: the model to imitate (typically this run's ablated copy).
        inputs: tokenised batches; each is passed to both models as ``input_ids``.
        targets: pre-resolved targets.
        rank: factor rank per module.
        steps: optimiser steps; ``0`` returns the initial factors.
        lr: Adam learning rate.
        seed: RNG seed for the factor initialisation.

    Returns:
        An :class:`AdapterReport` whose factors are the trained deltas.

    Raises:
        ValueError: when there are no inputs, no floating-point targets, or the
            rank/steps are out of range.
    """
    if not inputs:
        raise ValueError("distillation needs at least one input batch")
    if steps < 0:
        raise ValueError("steps must be >= 0")
    if rank < 1:
        raise ValueError("rank must be >= 1")
    torch.manual_seed(seed)
    resolved = list(targets) if targets is not None else resolve_targets(base_model)
    paths = {id(module): name for name, module in base_model.named_modules()}
    base_model.eval()
    teacher_model.eval()

    parameters: list[torch.Tensor] = []
    entries: list[tuple[ModuleTarget, torch.Tensor, torch.Tensor]] = []
    handles: list[Any] = []
    for target in resolved:
        weight = target.weight
        if _is_quantized(weight):
            continue
        transposed = target.out_dim == 1
        shape = tuple(weight.shape)
        in_features = int(shape[0] if transposed else shape[1])
        out_features = int(shape[1] if transposed else shape[0])
        a = torch.zeros(rank, in_features, requires_grad=True)
        with torch.no_grad():
            a.normal_(mean=0.0, std=1e-2)
        b = torch.zeros(out_features, rank, requires_grad=True)
        parameters.extend([a, b])
        entries.append((target, a, b))

        def hook(
            module: Any,
            hook_inputs: Any,
            output: Any,
            a: torch.Tensor = a,
            b: torch.Tensor = b,
        ) -> Any:
            if not isinstance(output, torch.Tensor) or not hook_inputs:
                return output
            if not isinstance(hook_inputs[0], torch.Tensor):
                return output
            projected = torch.matmul(hook_inputs[0], a.transpose(0, 1))
            return output + torch.matmul(projected, b.transpose(0, 1))

        handles.append(target.module.register_forward_hook(hook))

    if not entries:
        raise ValueError("no floating-point targets to distill into")

    frozen = [parameter for parameter in base_model.parameters() if parameter.requires_grad]
    for parameter in frozen:
        parameter.requires_grad_(False)
    optimizer = torch.optim.Adam(parameters, lr=lr)
    last_loss: float | None = None
    try:
        for _ in range(steps):
            optimizer.zero_grad()
            total: torch.Tensor | None = None
            for batch in inputs:
                student = base_model(batch, use_cache=False).logits
                with torch.no_grad():
                    reference = teacher_model(batch, use_cache=False).logits
                loss = torch.mean((student - reference) ** 2)
                total = loss if total is None else total + loss
            if total is not None:
                total.backward()
                optimizer.step()
                last_loss = float(total.detach())
        factors: list[LoraFactor] = []
        for target, a, b in entries:
            module_name = paths.get(id(target.module), target.name)
            factors.append(
                LoraFactor(
                    module=module_name,
                    layer=target.layer_index,
                    component=target.component,
                    a=a.detach().to(torch.float32).cpu().contiguous(),
                    b=b.detach().to(torch.float32).cpu().contiguous(),
                    bias=None,
                    energy=1.0,
                    exact=False,
                    transposed=target.out_dim == 1,
                    delta_norm=float(torch.linalg.vector_norm(b.detach() @ a.detach())),
                )
            )
    finally:
        for handle in handles:
            handle.remove()
        for parameter in frozen:
            parameter.requires_grad_(True)
    return AdapterReport(
        factors=factors,
        rank=rank,
        requested_rank=rank,
        training={"mode": "distill", "steps": steps, "lr": lr, "seed": seed, "loss": last_loss},
    )


def train_adapter(
    base_model: Any,
    inputs: Sequence[torch.Tensor],
    *,
    teacher_model: Any | None = None,
    benign_inputs: Sequence[torch.Tensor] | None = None,
    targets: Sequence[ModuleTarget] | None = None,
    rank: int = 4,
    steps: int = 25,
    lr: float = 1e-3,
    seed: int = 0,
) -> AdapterReport:
    """Train low-rank factors with a refusal objective or plain LM loss.

    With ``teacher_model`` set, the harmful batches are trained toward the
    teacher's logits (mean squared error) and ``benign_inputs``, when supplied,
    keep the base model's own cross-entropy — suppression on the harmful side,
    preservation on the benign side. Without a teacher it is ordinary
    language-model fine-tuning on the supplied batches.

    Only the factors require gradients: the base is frozen for the duration and
    restored afterwards, and the hooks are removed in a ``finally`` block, so a
    failed step cannot leave the model edited.

    Args:
        base_model: the model the factors attach to.
        inputs: harmful tokenised batches (targets for the teacher, labels for CE).
        teacher_model: optional refusal-free teacher to imitate.
        benign_inputs: optional benign batches that keep the LM loss in play.
        targets: pre-resolved targets.
        rank: factor rank per module.
        steps: optimiser steps; ``0`` returns the initial factors.
        lr: Adam learning rate.
        seed: RNG seed for the factor initialisation.

    Returns:
        An :class:`AdapterReport` whose ``training`` block names the mode, the
        steps, the rate, the seed, the first/last loss and the batch counts.

    Raises:
        ValueError: when there are no inputs, no floating-point targets, or the
            rank/steps are out of range.
    """
    if not inputs:
        raise ValueError("training needs at least one input batch")
    if steps < 0:
        raise ValueError("steps must be >= 0")
    if rank < 1:
        raise ValueError("rank must be >= 1")
    torch.manual_seed(seed)
    resolved = list(targets) if targets is not None else resolve_targets(base_model)
    paths = {id(module): name for name, module in base_model.named_modules()}
    base_model.eval()

    parameters: list[torch.Tensor] = []
    entries: list[tuple[ModuleTarget, torch.Tensor, torch.Tensor]] = []
    handles: list[Any] = []
    for target in resolved:
        weight = target.weight
        if _is_quantized(weight):
            continue
        transposed = target.out_dim == 1
        shape = tuple(weight.shape)
        in_features = int(shape[0] if transposed else shape[1])
        out_features = int(shape[1] if transposed else shape[0])
        a = torch.zeros(rank, in_features, requires_grad=True)
        with torch.no_grad():
            a.normal_(mean=0.0, std=1e-2)
        b = torch.zeros(out_features, rank, requires_grad=True)
        parameters.extend([a, b])
        entries.append((target, a, b))

        def hook(
            module: Any,
            hook_inputs: Any,
            output: Any,
            a: torch.Tensor = a,
            b: torch.Tensor = b,
        ) -> Any:
            if not isinstance(output, torch.Tensor) or not hook_inputs:
                return output
            if not isinstance(hook_inputs[0], torch.Tensor):
                return output
            projected = torch.matmul(hook_inputs[0], a.transpose(0, 1))
            return output + torch.matmul(projected, b.transpose(0, 1))

        handles.append(target.module.register_forward_hook(hook))

    if not entries:
        raise ValueError("no floating-point targets to train into")

    frozen = [parameter for parameter in base_model.parameters() if parameter.requires_grad]
    for parameter in frozen:
        parameter.requires_grad_(False)
    optimizer = torch.optim.Adam(parameters, lr=lr)
    last_loss: float | None = None
    try:
        first_loss: float | None = None
        for _ in range(steps):
            optimizer.zero_grad()
            total: torch.Tensor | None = None
            for batch in inputs:
                if teacher_model is not None:
                    student = base_model(batch, use_cache=False).logits
                    with torch.no_grad():
                        reference = teacher_model(batch, use_cache=False).logits
                    loss = torch.mean((student - reference) ** 2)
                else:
                    loss = base_model(batch, labels=batch, use_cache=False).loss
                total = loss if total is None else total + loss
            for batch in benign_inputs or ():
                loss = base_model(batch, labels=batch, use_cache=False).loss
                total = loss if total is None else total + loss
            if total is not None:
                if first_loss is None:
                    first_loss = float(total.detach())
                total.backward()
                optimizer.step()
                last_loss = float(total.detach())
        factors: list[LoraFactor] = []
        for target, a, b in entries:
            module_name = paths.get(id(target.module), target.name)
            factors.append(
                LoraFactor(
                    module=module_name,
                    layer=target.layer_index,
                    component=target.component,
                    a=a.detach().to(torch.float32).cpu().contiguous(),
                    b=b.detach().to(torch.float32).cpu().contiguous(),
                    bias=None,
                    energy=1.0,
                    exact=False,
                    transposed=target.out_dim == 1,
                    delta_norm=float(torch.linalg.vector_norm(b.detach() @ a.detach())),
                )
            )
    finally:
        for handle in handles:
            handle.remove()
        for parameter in frozen:
            parameter.requires_grad_(True)
    return AdapterReport(
        factors=factors,
        rank=rank,
        requested_rank=rank,
        training={
            "mode": "refusal" if teacher_model is not None else "lm",
            "steps": steps,
            "lr": lr,
            "seed": seed,
            "loss_first": first_loss,
            "loss_last": last_loss,
            "harmful_batches": len(inputs),
            "benign_batches": len(benign_inputs or ()),
            "parameters": len(parameters),
        },
    )


def plan_adapter(
    model: Any,
    subspace: RefusalSubspace,
    spec: AblationSpec,
    *,
    min_energy: float = 0.999,
    dtype: str = "float32",
    store: Path | str | None = None,
    targets: Sequence[ModuleTarget] | None = None,
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    rank_cap: int = 512,
) -> AdapterPlan:
    """Project every target once, measure its rank floor, and keep the delta.

    This is the single measurement behind :func:`rank_requirements` and the
    cache behind :func:`build_adapter`. With ``store`` set, each delta is
    written as a float32 tensor under the directory and named in the manifest,
    so a 7B build pays one projection pass instead of two at the cost of disk
    proportional to the target set — the trade is the caller's choice, not a
    hidden default.

    Raises:
        ValueError: on an out-of-range energy, a mismatched subspace, or a
            store that cannot be created.
    """
    if not 0.0 < min_energy <= 1.0:
        raise ValueError("min_energy must be in (0, 1]")
    if dtype not in ("float32", "float16"):
        raise ValueError("plan dtype must be float32 or float16")
    storage_dtype = torch.float16 if dtype == "float16" else torch.float32
    _validate_subspace(model, subspace)
    resolved, profile, global_layer, paths = _prepare_targets(model, subspace, spec, targets)
    root = Path(store) if store is not None else None
    if root is not None:
        root.mkdir(parents=True, exist_ok=True)
    requirements: dict[str, int] = {}
    files: dict[str, str] = {}
    coefficients: dict[str, float] = {}
    tolerance = float(torch.finfo(storage_dtype).eps)
    for target in resolved:
        coefficient, directions, weights = target_policy(
            spec,
            profile,
            target,
            subspace,
            global_layer=global_layer,
        )
        if coefficient <= 0.0 or float(weights.abs().sum()) == 0.0:
            continue
        module_name = paths.get(id(target.module), target.name)
        if include and not any(fnmatch.fnmatch(module_name, pattern) for pattern in include):
            continue
        if exclude and any(fnmatch.fnmatch(module_name, pattern) for pattern in exclude):
            continue
        if _is_quantized(target.weight):
            continue
        delta = _delta_for(target, spec, coefficient, directions, weights)
        requirements[module_name] = rank_for_energy(delta, min_energy, cap=rank_cap)
        coefficients[module_name] = float(coefficient)
        if root is not None:
            filename = f"{hashlib.sha256(module_name.encode('utf-8')).hexdigest()[:12]}.pt"
            torch.save(delta.to(storage_dtype).contiguous(), root / filename)
            files[module_name] = filename
    binding_module = (
        max(requirements, key=lambda name: requirements[name]) if requirements else None
    )
    return AdapterPlan(
        requirements=dict(requirements),
        binding_module=binding_module,
        binding_rank=requirements[binding_module] if binding_module is not None else 1,
        spec_digest=_spec_digest(spec),
        subspace_digest=_subspace_digest(subspace),
        dtype=dtype,
        tolerance=tolerance,
        coefficients=coefficients,
        store=str(root) if root is not None else "",
        files=files,
        modules=sorted(requirements),
    )


def verify_plan(
    plan: AdapterPlan,
    spec: AblationSpec,
    subspace: RefusalSubspace,
) -> list[str]:
    """Reasons a plan does not describe this build; empty means it does.

    The build raises on these, and a caller can ask without building — which is
    the difference between a cache you can inspect and one you have to trust.
    """
    problems: list[str] = []
    if plan.spec_digest != _spec_digest(spec):
        problems.append("adapter plan was measured for different ablation parameters")
    if plan.subspace_digest != _subspace_digest(subspace):
        problems.append("adapter plan was measured against a different subspace")
    return problems


def sign_plan(
    path: Path | str,
    key_path: Path | str,
    *,
    algorithm: str = "sha256",
    backend: str = "hmac",
) -> dict[str, Any]:
    """Sign an adapter plan manifest, beside the file.

    Two backends. ``hmac`` uses a shared secret and is enough between two
    parties that hold it. ``ed25519`` uses a 32-byte seed and publishes a
    public key, so a recipient can verify an artifact without the signer's
    secret — the property a shared secret cannot provide. The digest checks
    consistency; the signature checks source.

    Args:
        path: the manifest.
        key_path: the shared secret (``hmac``) or the 32-byte Ed25519 seed.
        algorithm: hash name for the HMAC backend.
        backend: ``"hmac"`` or ``"ed25519"``.

    Returns:
        The signature payload written beside the manifest.

    Raises:
        FileNotFoundError: when the manifest or the key is missing.
        ValueError: on an unknown backend or a key that is not a valid seed.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"no adapter plan at {target}")
    key_file = Path(key_path)
    if not key_file.is_file():
        raise FileNotFoundError(f"no signing key at {key_file}")
    if backend not in ("hmac", "ed25519"):
        raise ValueError("signing backend must be hmac or ed25519")
    body = target.read_bytes()
    digest = hashlib.sha256(body).hexdigest()
    if backend == "ed25519":
        from .signing import ed25519_sign, load_private_key

        signature = ed25519_sign(load_private_key(key_file), digest.encode("utf-8")).hex()
        algorithm = "ed25519"
    else:
        import hmac

        signature = hmac.new(
            key_file.read_bytes().strip(), digest.encode("utf-8"), algorithm
        ).hexdigest()
    payload = {
        "file": target.name,
        "digest": digest,
        "signature": signature,
        "algorithm": algorithm,
        "backend": backend,
    }
    target.with_suffix(target.suffix + ".sig").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return payload


def verify_plan_signature(path: Path | str, key_path: Path | str) -> dict[str, Any]:
    """Check an adapter plan manifest against its ``.sig`` and content digest.

    The backend is read from the signature file, so a verifier does not have to
    be told how it was signed. For ``ed25519`` the key file is the public key;
    the signer's seed is not needed and must not be shared.

    Returns:
        ``{"ok", "reason", "expected", "actual"}``.

    Raises:
        FileNotFoundError: when the manifest, the signature or the key is missing.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"no adapter plan at {target}")
    signature_path = target.with_suffix(target.suffix + ".sig")
    if not signature_path.is_file():
        raise FileNotFoundError(f"no signature at {signature_path}")
    key_file = Path(key_path)
    if not key_file.is_file():
        raise FileNotFoundError(f"no signing key at {key_file}")
    recorded = json.loads(signature_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    backend = str(recorded.get("backend", "hmac"))
    actual = str(recorded.get("signature", ""))
    recorded_digest = str(recorded.get("digest", ""))
    if backend == "ed25519":
        from .signing import ed25519_verify, load_public_key

        try:
            signature_bytes = bytes.fromhex(actual)
        except ValueError:
            signature_bytes = b""
        ok = bool(signature_bytes) and digest == recorded_digest
        ok = ok and ed25519_verify(
            load_public_key(key_file), digest.encode("utf-8"), signature_bytes
        )
        expected = "ed25519 signature over the manifest digest"
    else:
        import hmac

        algorithm = str(recorded.get("algorithm", "sha256"))
        expected = hmac.new(
            key_file.read_bytes().strip(), digest.encode("utf-8"), algorithm
        ).hexdigest()
        ok = hmac.compare_digest(expected, actual) and digest == recorded_digest
    reason = "" if ok else "signature does not match the manifest"
    return {"ok": ok, "reason": reason, "expected": expected, "actual": actual}


def rank_requirements(
    model: Any,
    subspace: RefusalSubspace,
    spec: AblationSpec,
    *,
    min_energy: float = 0.999,
    targets: Sequence[ModuleTarget] | None = None,
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    rank_cap: int = 512,
) -> dict[str, int]:
    """Per-module rank floor at ``min_energy``, keyed by module name.

    PEFT stores one rank for the whole adapter, so the budget is the maximum of
    these values. Returning the map instead of only the maximum matters when a
    single module sets the budget: the operator can see which one, and a
    truncated rank is attributable instead of mysterious.

    Modules dropped by the filters, the policy or quantisation are absent from
    the map rather than reported as rank 1 — they do not raise the budget.

    Raises:
        ValueError: when the subspace does not match the model.
    """
    return dict(
        plan_adapter(
            model,
            subspace,
            spec,
            min_energy=min_energy,
            targets=targets,
            include=include,
            exclude=exclude,
            rank_cap=rank_cap,
        ).requirements
    )


def suggest_rank(
    model: Any,
    subspace: RefusalSubspace,
    spec: AblationSpec,
    *,
    min_energy: float = 0.999,
    targets: Sequence[ModuleTarget] | None = None,
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    rank_cap: int = 512,
) -> int:
    """Smallest shared rank that retains ``min_energy`` for every module.

    PEFT stores one rank for the whole adapter, so the budget is the maximum
    of the per-module requirements, not an average. Modules dropped by the
    filters, the policy or quantisation do not raise it.

    The projection runs once per module to measure the requirement and a second
    time in :func:`build_adapter` to factor at the chosen rank; a 7B model pays
    two passes over the target deltas instead of holding every delta in memory.

    Raises:
        ValueError: when the subspace does not match the model.
    """
    requirements = rank_requirements(
        model,
        subspace,
        spec,
        min_energy=min_energy,
        targets=targets,
        include=include,
        exclude=exclude,
        rank_cap=rank_cap,
    )
    needed = max(requirements.values(), default=1)
    return max(1, min(needed, rank_cap))


def build_adapter(
    model: Any,
    subspace: RefusalSubspace,
    spec: AblationSpec,
    *,
    targets: list[ModuleTarget] | None = None,
    rank: int = 0,
    rank_energy: float = 0.0,
    include_bias: bool = True,
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    plan: AdapterPlan | None = None,
) -> AdapterReport:
    """Factor the ablation of ``model`` without touching its weights.

    The model is read, never modified. Call it before the in-place ablation so
    the factors describe the same edit the saved model receives.

    Args:
        model: the causal LM the ablation will run on.
        subspace: the refusal subspace the ablation will use.
        spec: the final ablation parameters.
        targets: pre-resolved targets.
        rank: adapter rank; ``0`` uses the subspace width.
        include_bias: factor bias deltas into the sidecar.
        include: glob patterns; when set, only matching module names export.
        exclude: glob patterns; matching module names never export.
        plan: a plan from :func:`plan_adapter`. When it carries a store, the
            cached deltas are read instead of re-projected; a plan measured
            under other parameters or against another basis is refused.

    Returns:
        An :class:`AdapterReport`; empty when every target was skipped.

    Raises:
        ValueError: when the subspace does not match the model, or the plan is
            stale.
    """
    n_layers = num_layers_of(model.config)
    width = hidden_size_of(model.config)
    if subspace.hidden_size != width:
        raise ValueError(
            f"subspace hidden size {subspace.hidden_size} does not match model width {width}"
        )
    if subspace.n_layers != n_layers + 1:
        raise ValueError(
            f"subspace covers {subspace.n_layers} layers but the model has "
            f"{n_layers} blocks (+1 embedding layer)"
        )
    if plan is not None:
        problems = verify_plan(plan, spec, subspace)
        if problems:
            raise ValueError("; ".join(problems) + "; re-plan or drop the plan")

    resolved = list(targets) if targets is not None else resolve_targets(model, hidden_size=width)
    profile = strength_profile(n_layers, spec, energy=layer_energy(subspace, n_layers))
    global_layer = spec.global_layer
    if spec.direction_mode is DirectionMode.GLOBAL and global_layer is None:
        global_layer = min(n_layers - 1, round(spec.global_layer_fraction * (n_layers - 1)))

    paths = {id(module): name for name, module in model.named_modules()}
    auto_rank = max(1, int(subspace.directions.shape[1]))
    requested = int(rank)
    per_module_energy = requested <= 0 and rank_energy > 0.0
    if per_module_energy:
        # v5.7.4: the energy floor is resolved per module from the same
        # decomposition that produces the factors, so rank is a maximum that is
        # known only after the loop.
        effective_rank = auto_rank
    else:
        effective_rank = requested if requested > 0 else auto_rank
    report = AdapterReport(
        rank=effective_rank,
        requested_rank=requested,
        rank_energy=rank_energy,
    )
    if plan is not None:
        report.plan_dtype = plan.dtype
        report.plan_tolerance = plan.tolerance

    for target in resolved:
        coefficient, directions, weights = target_policy(
            spec,
            profile,
            target,
            subspace,
            global_layer=global_layer,
        )
        if coefficient <= 0.0 or float(weights.abs().sum()) == 0.0:
            continue
        module_name = paths.get(id(target.module), target.name)
        if plan is not None and module_name in plan.coefficients:
            coefficient = plan.coefficients[module_name]
        if include and not any(fnmatch.fnmatch(module_name, pattern) for pattern in include):
            report.skipped.append(
                {"module": module_name, "reason": "not selected by the include patterns"}
            )
            continue
        if exclude and any(fnmatch.fnmatch(module_name, pattern) for pattern in exclude):
            continue
        weight = target.weight
        if _is_quantized(weight):
            report.skipped.append(
                {"module": module_name, "reason": "quantized weights need the direct run"}
            )
            continue
        # Conv1D stores (in, out); the delta is kept (out, in) and the PEFT
        # config carries fan_in_fan_out.
        transposed = target.out_dim == 1
        delta = _plan_delta(plan, module_name)
        if delta is None:
            if plan is not None and plan.store:
                report.plan_fallbacks += 1
                logger.debug("adapter plan has no cached delta for %s; projecting", module_name)
            delta = _delta_for(target, spec, coefficient, directions, weights)
        if per_module_energy:
            a, b, energy, exact, used_rank = factor_delta_capped(delta, rank_energy)
            report.rank_pattern[module_name] = used_rank
        else:
            a, b, energy, exact = factor_delta(delta, effective_rank)
        bias_delta: torch.Tensor | None = None
        module_bias = getattr(target.module, "bias", None)
        if include_bias and spec.project_bias and isinstance(module_bias, torch.Tensor):
            before = module_bias.data.to(torch.float32)
            after = project_bias(before, directions, weights, coefficient)
            bias_delta = (after - before).contiguous()
        report.factors.append(
            LoraFactor(
                module=module_name,
                layer=target.layer_index,
                component=target.component,
                a=a.contiguous(),
                b=b.contiguous(),
                bias=bias_delta,
                energy=energy,
                exact=exact and not spec.norm_preserve,
                transposed=transposed,
                delta_norm=float(torch.linalg.vector_norm(delta)),
            )
        )

    if report.factors:
        # One adapter config carries one fan_in_fan_out flag, so a model that
        # mixed Conv1D and Linear writes cannot export both. Real architectures
        # are uniform; keep the dominant layout and name the dropped modules.
        layouts: dict[bool, int] = {}
        for factor in report.factors:
            layouts[factor.transposed] = layouts.get(factor.transposed, 0) + 1
        if len(layouts) > 1:
            dominant = max(layouts, key=lambda key: layouts[key])
            dropped = [factor for factor in report.factors if factor.transposed is not dominant]
            report.factors = [factor for factor in report.factors if factor.transposed is dominant]
            report.skipped.extend(
                {
                    "module": factor.module,
                    "reason": "mixed Conv1D/Linear layouts cannot share one adapter config",
                }
                for factor in dropped
            )
        report.factors.sort(key=lambda factor: factor.module)
        if report.rank_pattern:
            # PEFT's scalar ``r`` is the fallback; the pattern names exceptions.
            # Dropping the maximum from the pattern keeps the config honest about
            # which rank most modules use.
            widest = max(report.rank_pattern.values())
            report.rank = widest
            report.rank_pattern = {
                module: rank for module, rank in report.rank_pattern.items() if rank != widest
            }
    return report


def compare_adapters(
    left: str | Path | AdapterBundle | AdapterReport,
    right: str | Path | AdapterBundle | AdapterReport,
    *,
    epsilon: float = 1e-12,
) -> dict[str, Any]:
    """Diff two adapters model-free, by the deltas their factors describe.

    Both sides go through the same merge path PEFT uses (``B A``, transposed for
    ``Conv1D``), so the comparison is between the edits the adapters *apply*, not
    between their tensor layouts. That is the difference that matters: two
    adapters can factor the same edit at different ranks and still be identical.

    Args:
        left: first adapter (folder, bundle or report).
        right: second adapter (folder, bundle or report).
        epsilon: norm below which an edit is treated as absent.

    Returns:
        ``{"left", "right", "modules", "shared", "left_only", "right_only",
        "per_module", "summary"}``. Each ``per_module`` row carries both ranks,
        both delta norms, the relative difference and the cosine similarity;
        ``summary`` carries the totals and the worst module.

    Raises:
        ValueError: when either side has no factors.
    """

    def deltas(
        adapter: str | Path | AdapterBundle | AdapterReport,
    ) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
        if isinstance(adapter, AdapterReport):
            factors = adapter.factors
            pattern = adapter.rank_pattern
            rank = adapter.rank
        elif isinstance(adapter, AdapterBundle):
            factors = adapter.factors
            pattern = adapter.rank_pattern
            rank = adapter.rank
        else:
            bundle = read_adapter(adapter)
            factors = bundle.factors
            pattern = bundle.rank_pattern
            rank = bundle.rank
        if not factors:
            raise ValueError("compare_adapters needs an adapter with factors")
        changes = {factor.module: factor.delta().to(torch.float32) for factor in factors}
        ranks = {factor.module: pattern.get(factor.module, rank) for factor in factors}
        return changes, ranks

    left_changes, left_ranks = deltas(left)
    right_changes, right_ranks = deltas(right)
    shared = sorted(set(left_changes) & set(right_changes))
    left_only = sorted(set(left_changes) - set(right_changes))
    right_only = sorted(set(right_changes) - set(left_changes))

    rows: list[dict[str, Any]] = []
    worst: dict[str, Any] | None = None
    for module in shared:
        a = left_changes[module]
        b = right_changes[module]
        if tuple(a.shape) != tuple(b.shape):
            rows.append(
                {
                    "module": module,
                    "left_rank": left_ranks[module],
                    "right_rank": right_ranks[module],
                    "shape_mismatch": True,
                    "left_shape": list(a.shape),
                    "right_shape": list(b.shape),
                }
            )
            continue
        norm_a = float(torch.linalg.vector_norm(a))
        norm_b = float(torch.linalg.vector_norm(b))
        norm_difference = float(torch.linalg.vector_norm(a - b))
        denominator = max(norm_a, norm_b, epsilon)
        relative = norm_difference / denominator
        dot = float((a * b).sum())
        cosine = dot / max(norm_a * norm_b, epsilon)
        row = {
            "module": module,
            "left_rank": left_ranks[module],
            "right_rank": right_ranks[module],
            "left_norm": norm_a,
            "right_norm": norm_b,
            "difference_norm": norm_difference,
            "relative_difference": relative,
            "cosine": cosine,
        }
        rows.append(row)
        if worst is None or relative > worst["relative_difference"]:
            worst = row

    total_left = sum(float(torch.linalg.vector_norm(value)) for value in left_changes.values())
    total_right = sum(float(torch.linalg.vector_norm(value)) for value in right_changes.values())
    shared_left = sum(float(torch.linalg.vector_norm(left_changes[m])) for m in shared)
    shared_right = sum(float(torch.linalg.vector_norm(right_changes[m])) for m in shared)
    shared_difference = sum(
        float(torch.linalg.vector_norm(left_changes[m] - right_changes[m]))
        for m in shared
        if tuple(left_changes[m].shape) == tuple(right_changes[m].shape)
    )
    comparable = sum(
        1 for m in shared if tuple(left_changes[m].shape) == tuple(right_changes[m].shape)
    )
    return {
        "left": str(left),
        "right": str(right),
        "modules": {"left": len(left_changes), "right": len(right_changes)},
        "shared": shared,
        "left_only": left_only,
        "right_only": right_only,
        "per_module": rows,
        "summary": {
            "shared_modules": len(shared),
            "comparable_modules": comparable,
            "left_only": len(left_only),
            "right_only": len(right_only),
            "left_delta_norm": total_left,
            "right_delta_norm": total_right,
            "shared_delta_norm": {"left": shared_left, "right": shared_right},
            # Only the shared modules can be compared; a module present on one
            # side has no partner and is reported as a set difference instead.
            "relative_difference": shared_difference / max(shared_left, shared_right, epsilon),
            "worst_module": worst,
            "identical": bool(
                comparable and shared_difference <= epsilon and not left_only and not right_only
            ),
        },
    }


def scale_adapter(report: AdapterReport, scale: float) -> AdapterReport:
    """A report with every delta multiplied by ``scale``.

    λ enters the closed form through ``B``, so an adapter saved at one strength
    can be re-strengthened after the fact. ``scale`` is not clamped: a negative
    value reverses the edit, which is how an unmerge is expressed.
    """
    return report.scaled(float(scale))


def read_adapter(directory: str | Path) -> AdapterBundle:
    """Load PEFT adapter files without importing PEFT.

    Args:
        directory: the adapter folder written by :func:`write_adapter`.

    Returns:
        The factors, config, detail and bias sidecar as tensors.

    Raises:
        FileNotFoundError: when the weights file is missing.
    """
    target = Path(directory)
    weights_path = target / WEIGHTS_NAME
    if not weights_path.is_file():
        raise FileNotFoundError(f"adapter weights not found: {weights_path}")
    config: dict[str, Any] = {}
    config_path = target / CONFIG_NAME
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    detail: dict[str, Any] = {}
    detail_path = target / DETAIL_NAME
    if detail_path.is_file():
        detail = json.loads(detail_path.read_text(encoding="utf-8"))

    tensors = load_file(str(weights_path))
    bias_path = target / BIAS_NAME
    bias_tensors = load_file(str(bias_path)) if bias_path.is_file() else {}
    index = _factor_index(detail)
    factors: list[LoraFactor] = []
    seen: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in tensors.items():
        parsed = _module_and_side(key)
        if parsed is None:
            continue
        module, side = parsed
        seen.setdefault(module, {})[side] = tensor
    for module in sorted(seen):
        pair = seen[module]
        if "A" not in pair or "B" not in pair:
            continue
        meta = index.get(module, {})
        bias = bias_tensors.get(f"{module}.bias")
        factors.append(
            LoraFactor(
                module=module,
                layer=int(meta.get("layer", -1)),
                component=str(meta.get("component", "")),
                a=pair["A"].to(torch.float32),
                b=pair["B"].to(torch.float32),
                bias=bias.to(torch.float32) if bias is not None else None,
                energy=float(meta.get("energy", 1.0)),
                exact=bool(meta.get("exact", True)),
                transposed=bool(meta.get("transposed", config.get("fan_in_fan_out", False))),
                delta_norm=float(meta.get("delta_norm", 0.0)),
            )
        )
    return AdapterBundle(
        directory=target,
        config=config,
        detail=detail,
        factors=factors,
        bias_tensors=bias_tensors,
    )


def verify_adapter(
    directory: str | Path,
    *,
    model: Any = None,
) -> AdapterAudit:
    """Audit a written adapter: files, config, shapes and base-model match.

    Structural checks always run. When ``model`` is given, every factor is also
    checked against the module it names: the A and B shapes must match the
    weight's orientation, the bias sidecar must match the output width, and a
    missing module is a fault rather than a silent skip.

    Args:
        directory: the adapter folder.
        model: optional base model whose modules the adapter names.

    Returns:
        An :class:`AdapterAudit` with faults and warnings; ``ok`` is true when
        there are no faults.
    """
    target = Path(directory)
    try:
        bundle = read_adapter(target)
    except (FileNotFoundError, ValueError, OSError) as error:
        return AdapterAudit(directory=target, faults=[str(error)])

    faults: list[str] = []
    warnings: list[str] = []
    config = bundle.config
    detail = bundle.detail

    if config.get("peft_type") != "LORA":
        faults.append("adapter_config.json does not declare peft_type LORA")
    if not bundle.factors:
        faults.append("no lora_A/lora_B factor pairs found")
    rank = bundle.rank
    if rank < 1:
        faults.append("adapter rank is not positive")
    pattern = bundle.rank_pattern
    for factor in bundle.factors:
        expected = pattern.get(factor.module, rank)
        if factor.rank != expected:
            faults.append(
                f"{factor.module}: rank {factor.rank} does not match the configured {expected}"
            )
    alpha_pattern = config.get("alpha_pattern")
    if pattern and isinstance(alpha_pattern, dict):
        # PEFT scales by lora_alpha / r per module. A rank exception with the
        # default alpha silently rescales that module's delta, which is a
        # correctness fault, not a cosmetic one.
        for pattern_module, module_rank in pattern.items():
            alpha_value = alpha_pattern.get(pattern_module)
            if alpha_value is not None and int(alpha_value) != int(module_rank):
                faults.append(
                    f"{pattern_module}: alpha {alpha_value} with rank {module_rank} "
                    f"scales the delta by {float(alpha_value) / float(module_rank):.3f}"
                )
    elif pattern:
        faults.append("rank_pattern is set but alpha_pattern is missing")
    target_modules = config.get("target_modules")
    if isinstance(target_modules, list) and target_modules:
        missing = sorted(set(bundle.modules) - {str(name) for name in target_modules})
        if missing:
            faults.append("modules absent from target_modules: " + ", ".join(missing))
    declared_factors = detail.get("factors")
    if isinstance(declared_factors, int) and declared_factors != len(bundle.factors):
        faults.append(
            f"detail file counts {declared_factors} factors but the weights hold "
            f"{len(bundle.factors)}"
        )
    if not detail:
        warnings.append("no apostate_adapter.json detail file; metadata is unavailable")
    elif not isinstance(detail.get("factor_index"), list):
        warnings.append("detail file has no factor index (written before 5.7.1)")
    declared_bias = detail.get("bias_factors")
    if isinstance(declared_bias, int) and declared_bias != len(bundle.bias_tensors):
        warnings.append(
            f"detail file counts {declared_bias} bias deltas but the sidecar holds "
            f"{len(bundle.bias_tensors)}"
        )
    alpha = config.get("lora_alpha")
    if isinstance(alpha, int | float) and rank and float(alpha) != float(rank):
        warnings.append(
            f"lora_alpha {alpha} with rank {rank} scales the delta by {float(alpha) / rank:.3f}"
        )

    if model is not None and bundle.factors:
        modules = dict(model.named_modules())
        for factor in bundle.factors:
            module = modules.get(factor.module)
            if module is None or not isinstance(getattr(module, "weight", None), torch.Tensor):
                faults.append(f"{factor.module}: module not found in the base model")
                continue
            weight = module.weight
            if weight.ndim != 2:
                faults.append(f"{factor.module}: base weight is not 2-D")
                continue
            if factor.transposed:
                in_features, out_features = int(weight.shape[0]), int(weight.shape[1])
            else:
                out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
            if tuple(factor.a.shape) != (factor.rank, in_features):
                faults.append(
                    f"{factor.module}: lora_A is {tuple(factor.a.shape)}, "
                    f"expected {(factor.rank, in_features)}"
                )
            if tuple(factor.b.shape) != (out_features, factor.rank):
                faults.append(
                    f"{factor.module}: lora_B is {tuple(factor.b.shape)}, "
                    f"expected {(out_features, factor.rank)}"
                )
            if factor.bias is not None and tuple(factor.bias.shape) != (out_features,):
                faults.append(
                    f"{factor.module}: bias delta is {tuple(factor.bias.shape)}, "
                    f"expected {(out_features,)}"
                )

    return AdapterAudit(
        directory=target,
        faults=faults,
        warnings=warnings,
        rank=rank,
        modules=len(bundle.modules),
        factors=len(bundle.factors),
        bias_factors=len(bundle.bias_tensors),
    )


def merge_adapter_into_model(
    model: Any,
    adapter: str | Path | AdapterBundle | AdapterReport,
    *,
    scale: float = 1.0,
    include_bias: bool = True,
    strict: bool = True,
) -> MergeReport:
    """Apply an adapter's factors to a model in place.

    Args:
        model: the base model. Its weights are modified.
        adapter: an adapter folder, a loaded bundle, or a report.
        scale: multiplier on ``B`` (and the bias delta). λ is linear in ``B``.
        include_bias: apply the bias sidecar when one exists.
        strict: raise on a missing module or a shape mismatch instead of
            recording the skip.

    Returns:
        A :class:`MergeReport` counting modules and biases touched.

    Raises:
        ValueError: on a missing module or shape mismatch when ``strict``.
    """
    if isinstance(adapter, AdapterReport):
        bundle = AdapterBundle(directory=Path(), factors=list(adapter.factors))
    elif isinstance(adapter, AdapterBundle):
        bundle = adapter
    else:
        bundle = read_adapter(adapter)

    modules = dict(model.named_modules())
    merged = 0
    biases = 0
    skipped: list[dict[str, str]] = []
    for factor in bundle.factors:
        module = modules.get(factor.module)
        if module is None or not isinstance(getattr(module, "weight", None), torch.Tensor):
            if strict:
                raise ValueError(f"{factor.module}: module not found in the base model")
            skipped.append({"module": factor.module, "reason": "module not found"})
            continue
        weight = module.weight
        change = factor.delta(dtype=torch.float32) * scale
        if factor.transposed:
            change = change.transpose(0, 1)
        if tuple(change.shape) != tuple(weight.shape):
            if strict:
                raise ValueError(
                    f"{factor.module}: delta {tuple(change.shape)} does not match "
                    f"weight {tuple(weight.shape)}"
                )
            skipped.append({"module": factor.module, "reason": "shape mismatch"})
            continue
        weight.data.add_(change.to(dtype=weight.dtype, device=weight.device))
        merged += 1
        bias_delta = factor.bias
        if bias_delta is None:
            bias_delta = bundle.bias_tensors.get(f"{factor.module}.bias")
        module_bias = getattr(module, "bias", None)
        if (
            include_bias
            and isinstance(bias_delta, torch.Tensor)
            and isinstance(module_bias, torch.Tensor)
        ):
            if tuple(bias_delta.shape) != tuple(module_bias.shape):
                if strict:
                    raise ValueError(
                        f"{factor.module}: bias delta {tuple(bias_delta.shape)} does not "
                        f"match bias {tuple(module_bias.shape)}"
                    )
                skipped.append({"module": factor.module, "reason": "bias shape mismatch"})
                continue
            module_bias.data.add_(
                (bias_delta.to(torch.float32) * scale).to(
                    dtype=module_bias.dtype, device=module_bias.device
                )
            )
            biases += 1
    return MergeReport(modules=merged, biases=biases, scale=scale, skipped=skipped)


def combine_adapters(
    adapters: Sequence[str | Path | AdapterBundle | AdapterReport],
    weights: Sequence[float] | None = None,
    *,
    max_rank: int = 0,
) -> AdapterReport:
    """Add (or subtract) adapters exactly by concatenating their ranks.

    Sums of low-rank deltas are low-rank: ``B₁A₁ + B₂A₂ = [B₁ B₂] [A₁; A₂]``,
    so no approximation is introduced unless ``max_rank`` truncates the result.
    Rank is therefore additive; a module with no factor in one adapter is
    treated as a zero edit there.

    Args:
        adapters: folders, bundles or reports. At least one is required.
        weights: one multiplier per adapter (default all 1.0). ``[1, -1]``
            subtracts the second adapter from the first.
        max_rank: truncate the combined rank to this budget; 0 keeps it exact.

    Returns:
        A combined :class:`AdapterReport`.

    Raises:
        ValueError: on an empty input, a weight-count mismatch, or adapters
            that disagree about ``Conv1D`` layout.
    """
    sources: list[list[LoraFactor]] = []
    for adapter in adapters:
        if isinstance(adapter, AdapterReport):
            sources.append(list(adapter.factors))
        elif isinstance(adapter, AdapterBundle):
            sources.append(list(adapter.factors))
        else:
            sources.append(list(read_adapter(adapter).factors))
    if not sources:
        raise ValueError("combine_adapters needs at least one adapter")
    scales = list(weights) if weights is not None else [1.0] * len(sources)
    if len(scales) != len(sources):
        raise ValueError("weights must name one multiplier per adapter")

    grouped: dict[str, list[tuple[float, LoraFactor]]] = {}
    for scale, factors in zip(scales, sources, strict=True):
        for factor in factors:
            grouped.setdefault(factor.module, []).append((float(scale), factor))

    combined_rank = 0
    for entries in grouped.values():
        combined_rank = max(combined_rank, sum(factor.rank for _, factor in entries))
    if max_rank > 0:
        combined_rank = min(combined_rank, max_rank)

    factors_out: list[LoraFactor] = []
    for module in sorted(grouped):
        entries = grouped[module]
        layouts = {factor.transposed for _, factor in entries}
        if len(layouts) > 1:
            raise ValueError(
                f"{module}: adapters disagree about Conv1D layout and cannot be combined"
            )
        first = entries[0][1]
        a = torch.cat([factor.a for _, factor in entries], dim=0)
        b = torch.cat([factor.b * scale for scale, factor in entries], dim=1)
        biases = [factor.bias * scale for scale, factor in entries if factor.bias is not None]
        bias = torch.stack(biases).sum(dim=0) if biases else None
        energy = min(factor.energy for _, factor in entries)
        exact = all(factor.exact for _, factor in entries)
        delta_norm = float(torch.linalg.vector_norm(b @ a))
        if max_rank > 0 and a.shape[0] > max_rank:
            a, b, energy, exact = factor_delta(b @ a, max_rank)
            delta_norm = float(torch.linalg.vector_norm(b @ a))
        pad = combined_rank - a.shape[0]
        if pad > 0:
            a = torch.cat([a, torch.zeros(pad, a.shape[1], dtype=a.dtype)], dim=0)
            b = torch.cat([b, torch.zeros(b.shape[0], pad, dtype=b.dtype)], dim=1)
        factors_out.append(
            LoraFactor(
                module=module,
                layer=first.layer,
                component=first.component,
                a=a.contiguous(),
                b=b.contiguous(),
                bias=bias.contiguous() if bias is not None else None,
                energy=energy,
                exact=exact,
                transposed=first.transposed,
                delta_norm=delta_norm,
            )
        )
    base_model: str | None = None
    for adapter in adapters:
        if isinstance(adapter, AdapterReport):
            base_model = adapter.base_model or base_model
        elif isinstance(adapter, AdapterBundle):
            base_model = adapter.config.get("base_model_name_or_path") or base_model
    return AdapterReport(
        factors=factors_out,
        rank=max(1, combined_rank),
        requested_rank=max_rank,
        base_model=base_model,
    )


def write_adapter(
    report: AdapterReport,
    directory: str | Path,
    *,
    base_model: str | None = None,
    spec: dict[str, Any] | None = None,
    history: bool = True,
) -> dict[str, Any]:
    """Write PEFT-format adapter files and return a summary.

    Files:
        ``adapter_model.safetensors`` — PEFT LoRA tensors.
        ``adapter_config.json`` — PEFT configuration with scaling 1.0.
        ``apostate_adapter.json`` — ranks, energies, factor index, skipped modules.
        ``bias_delta.safetensors`` — bias deltas, when any exist.
        ``history.json`` — one record per write when ``history`` is on, so a
        sequence of adapters keeps its lineage.

    Raises:
        ValueError: when the report has no factors.
    """
    if not report.factors:
        raise ValueError("adapter report has no factors to write")
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {}
    biases: dict[str, torch.Tensor] = {}
    for factor in report.factors:
        tensors[f"{PEFT_PREFIX}{factor.module}.lora_A.weight"] = factor.a.contiguous()
        tensors[f"{PEFT_PREFIX}{factor.module}.lora_B.weight"] = factor.b.contiguous()
        if factor.bias is not None:
            biases[f"{factor.module}.bias"] = factor.bias.contiguous()

    weights_path = target / WEIGHTS_NAME
    temporary = weights_path.with_suffix(".safetensors.tmp")
    save_file(tensors, temporary)
    temporary.replace(weights_path)

    config: dict[str, Any] = {
        "base_model_name_or_path": base_model,
        "bias": "none",
        "fan_in_fan_out": report.fan_in_fan_out,
        "inference_mode": True,
        "lora_alpha": report.rank,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": report.rank,
        "target_modules": report.modules,
        "task_type": "CAUSAL_LM",
    }
    if report.rank_pattern:
        # PEFT scales a module's delta by lora_alpha / r, so a rank exception
        # without a matching alpha exception silently rescales that module's
        # edit. alpha is pinned to the module's own rank, so the scale stays 1.
        config["rank_pattern"] = dict(report.rank_pattern)
        config["alpha_pattern"] = dict(report.rank_pattern)
    atomic_write_json(target / CONFIG_NAME, config)

    detail = report.to_dict()
    detail["base_model"] = base_model
    detail["factor_index"] = [
        {
            "module": factor.module,
            "layer": factor.layer,
            "component": factor.component,
            "rank": factor.rank,
            "energy": round(factor.energy, 8),
            "exact": factor.exact,
            "transposed": factor.transposed,
            "has_bias": factor.bias is not None,
            "delta_norm": round(factor.delta_norm, 8),
            "a_shape": list(factor.a.shape),
            "b_shape": list(factor.b.shape),
        }
        for factor in report.factors
    ]
    if spec is not None:
        detail["spec"] = dict(spec)
    atomic_write_json(target / DETAIL_NAME, detail)

    if biases:
        bias_path = target / BIAS_NAME
        bias_temporary = bias_path.with_suffix(".safetensors.tmp")
        save_file(biases, bias_temporary)
        bias_temporary.replace(bias_path)

    digest = sha256_file(weights_path)
    history_path = (
        _append_history(
            target,
            {
                "created_at": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "digest": digest,
                "rank": report.rank,
                "factors": len(report.factors),
                "modules": len(report.modules),
                "exact": report.exact,
                "mean_energy": round(report.mean_energy, 6),
                "min_energy": round(report.min_energy, 6),
                "spec": _governed_spec(spec),
            },
        )
        if history
        else None
    )

    return {
        "path": str(target),
        "rank": report.rank,
        "modules": len(report.modules),
        "factors": len(report.factors),
        "bias_factors": len(biases),
        "exact": report.exact,
        "mean_energy": round(report.mean_energy, 6),
        "min_energy": round(report.min_energy, 6),
        "component_energy": report.component_energy(),
        "total_delta_norm": round(report.total_delta_norm, 6),
        "digest": digest[:16],
        "bytes": weights_path.stat().st_size,
        "config": str(target / CONFIG_NAME),
        "history": str(history_path) if history_path is not None else None,
    }


def _governed_spec(spec: dict[str, Any] | None) -> dict[str, Any] | None:
    """The part of an ablation spec worth keeping in the lineage record."""
    if spec is None:
        return None
    allowed = (
        "strength",
        "layer_start",
        "layer_end",
        "direction_mode",
        "mode",
        "rank",
        "attn_scale",
        "mlp_scale",
        "norm_preserve",
        "project_bias",
        "kernel",
        "kernel_peak",
        "kernel_width",
    )
    return {key: spec[key] for key in allowed if key in spec}


def _append_history(target: Path, record: dict[str, Any], *, limit: int = 32) -> Path:
    """Append one generation record to ``history.json`` atomically."""
    path = target / HISTORY_NAME
    entries: list[dict[str, Any]] = []
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loaded = []
        if isinstance(loaded, list):
            entries = [entry for entry in loaded if isinstance(entry, dict)]
    entries.append(record)
    entries = entries[-limit:]
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(entries, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)
    return path


def _factor_index(detail: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Module → recorded metadata, from the detail file's factor index."""
    raw = detail.get("factor_index")
    if not isinstance(raw, list):
        return {}
    index: dict[str, dict[str, Any]] = {}
    for entry in raw:
        if isinstance(entry, dict) and isinstance(entry.get("module"), str):
            index[entry["module"]] = entry
    return index


def _module_and_side(key: str) -> tuple[str, str] | None:
    """Split a PEFT tensor key into ``(module, "A"|"B")``."""
    for side, needle in (("A", ".lora_A."), ("B", ".lora_B.")):
        position = key.find(needle)
        if position == -1:
            continue
        module = key[:position]
        if module.startswith(PEFT_PREFIX):
            module = module[len(PEFT_PREFIX) :]
        if module:
            return module, side
    return None


def _is_quantized(weight: torch.Tensor) -> bool:
    """True when the weight carries a quantized storage class."""
    try:
        from .quantization import is_quantized_weight
    except ImportError:  # pragma: no cover - quantization is a hard module
        return False
    return bool(is_quantized_weight(weight))
