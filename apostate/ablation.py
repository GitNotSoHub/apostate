"""Orthogonal projection engine.

The write matrices of a transformer block — the attention output projection and
the MLP down projection — both map into the residual stream. A refusal direction
``v`` in that stream is therefore a direction in the *output* space of those
matrices, and removing it is a rank-one (or rank-k) update:

    W' = W - λ · Vᵀ diag(w) V W

where the rows of ``V`` are orthonormal. This is exact, closed-form, and
reversible; no gradient ever touches the weights.

Everything in this module is architecture-agnostic: targets are discovered by
walking the block container and checking that a candidate matrix's output axis
matches the model's hidden size, which is what distinguishes a residual write
from an arbitrary linear layer.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import torch
from torch import nn

from .architectures import (
    COMPONENT_CHAINS,
    EXPERT_CHAINS,
    EXPERT_CONTAINERS,
    SHARED_EXPERT_PATHS,
    detect_architecture,
    merged_components,
    merged_expert_containers,
)
from .config import AblationMode, DirectionMode
from .extraction import RefusalSubspace
from .logging import get_logger, progress
from .quantization import QuantAblator, is_quantized_weight
from .surgery import SurgeryPolicy, preserve_row_norms, project_bias, project_matrix
from .utils import (
    empty_cache,
    hidden_size_of,
    linear_out_dim,
    num_layers_of,
    orthogonal_project,
)

__all__ = [
    "AblationReport",
    "AblationSpec",
    "ModuleTarget",
    "TargetReport",
    "WeightSnapshot",
    "abliterate_model",
    "apply_orthogonal_projection",
    "coefficient_for",
    "layer_energy",
    "low_rank_delta",
    "projected_matrix",
    "resolve_blocks",
    "resolve_targets",
    "strength_profile",
    "target_policy",
]

logger = get_logger(__name__)

#: Backwards-compatible aliases. The tables now live in :mod:`apostate.architectures`
#: so that the registry and the engine cannot drift apart.
_BLOCK_PATHS: tuple[str, ...] = (
    "model.layers",
    "transformer.h",
    "gpt_neox.layers",
    "model.decoder.layers",
    "transformer.blocks",
    "model.transformer.h",
    "model.model.layers",
    "model.language_model.layers",
    "language_model.model.layers",
    "backbone.layers",
    "model.blocks",
    "decoder.layers",
)
_COMPONENT_CHAINS = COMPONENT_CHAINS
_EXPERT_CONTAINERS = EXPERT_CONTAINERS
_EXPERT_CHAINS = EXPERT_CHAINS
_SHARED_EXPERT_PATHS = SHARED_EXPERT_PATHS


@dataclass(frozen=True)
class ModuleTarget:
    """A single weight matrix that writes into the residual stream."""

    layer_index: int
    component: str
    module: nn.Module
    name: str
    out_dim: int

    @property
    def weight(self) -> torch.Tensor:
        """The matrix, narrowed from ``nn.Module``'s ``Tensor | Module`` stubs.

        ``Module.__getattr__`` is typed as returning ``Tensor | Module``, so
        ``module.weight`` reads as a union everywhere it is used. The module
        came from a component chain that matched a linear layer, so the value is
        always a tensor; the ``isinstance`` check is what lets mypy agree.
        """
        weight = self.module.weight
        if not isinstance(weight, torch.Tensor):  # pragma: no cover - guarded upstream
            raise TypeError(f"{self.name} has no weight tensor")
        return weight

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.weight.shape)


@dataclass(frozen=True)
class AblationSpec:
    """What to ablate and how hard."""

    strength: float
    layer_start: int
    layer_end: int
    direction_mode: DirectionMode = DirectionMode.PER_LAYER
    global_layer: int | None = None
    global_layer_fraction: float = 0.6
    taper: int = 0
    mode: AblationMode = AblationMode.DIRECT
    rank: int = 64
    attn_scale: float = 1.0
    mlp_scale: float = 1.0
    norm_preserve: bool = False
    norm_max_gain: float = 1.5
    project_bias: bool = True
    #: Per-layer weight kernel (Heretic's shape idea, without the optimizer).
    kernel: str = "flat"
    kernel_peak: float = 0.5
    kernel_width: float = 0.5
    #: v6.0.7: re-project a direction transferred from another layer onto the
    #: target layer's harmless mean (biprojection).
    biproject: bool = False
    #: v6.0.7: N-to-M layer map: target model layer -> source model layer.
    layer_map: dict[int, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.layer_start < 0:
            raise ValueError("layer_start must be >= 0")
        if self.layer_end <= self.layer_start:
            raise ValueError("layer_end must be greater than layer_start")
        if self.strength < 0:
            raise ValueError("strength must be >= 0")
        if self.mode is AblationMode.LOW_RANK and self.rank < 1:
            raise ValueError("low-rank ablation needs rank >= 1")
        if self.attn_scale < 0 or self.mlp_scale < 0:
            raise ValueError("component scales must be >= 0")
        if self.norm_max_gain < 1.0:
            raise ValueError("norm_max_gain must be >= 1")
        if self.kernel not in ("flat", "triangle", "cosine", "energy"):
            raise ValueError("kernel must be flat, triangle, cosine or energy")
        if not 0.0 < self.kernel_peak < 1.0:
            raise ValueError("kernel_peak must be in (0, 1)")
        if not 0.0 < self.kernel_width <= 1.0:
            raise ValueError("kernel_width must be in (0, 1]")
        for target, source in self.layer_map.items():
            if (
                isinstance(target, bool)
                or isinstance(source, bool)
                or int(target) != target
                or int(source) != source
                or target < 0
                or source < 0
            ):
                raise ValueError("layer_map entries must be non-negative layer indices")


@dataclass
class TargetReport:
    """Per-module outcome of the ablation."""

    layer: int
    component: str
    module: str
    strength: float
    relative_delta: float
    quantized: bool
    mode: str = AblationMode.DIRECT.value
    rank: int | None = None
    energy: float = 1.0
    bias_delta: float | None = None


@dataclass
class AblationReport:
    """Summary of one :func:`abliterate_model` call."""

    spec: AblationSpec
    n_layers: int
    targets: list[TargetReport] = field(default_factory=list)

    @property
    def total_modules(self) -> int:
        return len(self.targets)

    @property
    def mean_relative_delta(self) -> float:
        if not self.targets:
            return 0.0
        return sum(target.relative_delta for target in self.targets) / len(self.targets)

    @property
    def max_relative_delta(self) -> float:
        return max((target.relative_delta for target in self.targets), default=0.0)

    @property
    def ablated_layers(self) -> list[int]:
        return sorted({target.layer for target in self.targets})

    def per_layer_norms(self) -> dict[int, float]:
        """Mean relative delta per layer, for verbose reporting."""
        buckets: dict[int, list[float]] = {}
        for target in self.targets:
            buckets.setdefault(target.layer, []).append(target.relative_delta)
        return {layer: sum(values) / len(values) for layer, values in sorted(buckets.items())}

    def to_dict(self) -> dict[str, Any]:
        return {
            "strength": self.spec.strength,
            "layer_start": self.spec.layer_start,
            "layer_end": self.spec.layer_end,
            "direction_mode": self.spec.direction_mode.value,
            "mode": self.spec.mode.value,
            "rank": self.spec.rank if self.spec.mode is AblationMode.LOW_RANK else None,
            "global_layer": self.spec.global_layer,
            "taper": self.spec.taper,
            "attn_scale": self.spec.attn_scale,
            "mlp_scale": self.spec.mlp_scale,
            "norm_preserve": self.spec.norm_preserve,
            "norm_max_gain": self.spec.norm_max_gain,
            "project_bias": self.spec.project_bias,
            "n_layers": self.n_layers,
            "total_modules": self.total_modules,
            "mean_relative_delta": self.mean_relative_delta,
            "max_relative_delta": self.max_relative_delta,
            "targets": [
                {
                    "layer": target.layer,
                    "component": target.component,
                    "module": target.module,
                    "strength": target.strength,
                    "relative_delta": target.relative_delta,
                    "quantized": target.quantized,
                    "mode": target.mode,
                    "rank": target.rank,
                    "energy": target.energy,
                }
                for target in self.targets
            ],
        }


# ---------------------------------------------------------------------------
# Architecture discovery
# ---------------------------------------------------------------------------


def resolve_blocks(model: nn.Module) -> Sequence[nn.Module]:
    """Return the list of transformer blocks, whatever the architecture calls it.

    The registry's paths for the detected family are tried first, then the
    generic list, then a structural scan. The order is what lets a known family
    resolve deterministically while an unknown one still runs.
    """
    architecture = detect_architecture(model)
    for path in dict.fromkeys((*architecture.block_paths, *_BLOCK_PATHS)):
        try:
            container = model.get_submodule(path)
        except AttributeError:
            continue
        if isinstance(container, (nn.ModuleList, nn.Sequential)) and len(container) > 0:
            return list(container)

    try:
        expected = num_layers_of(model.config)
    except (AttributeError, ValueError):
        expected = None

    candidates: list[Sequence[nn.Module]] = []
    for _name, module in model.named_modules():
        if isinstance(module, (nn.ModuleList, nn.Sequential)) and len(module) > 0:
            if expected is None or len(module) == expected:
                candidates.append(list(module))

    if candidates:
        # The deepest matching container is the block stack: outer wrappers such
        # as `model.layers` appear earlier in named_modules than their contents.
        chosen = candidates[-1]
        logger.debug("block stack resolved by fallback scan (%d blocks)", len(chosen))
        return chosen

    raise RuntimeError(
        "could not locate the transformer block stack. "
        f"Architecture: {type(model).__name__}. "
        "Open an issue with the model id; the block path needs adding to _BLOCK_PATHS."
    )


def _try_module(root: nn.Module, path: str) -> nn.Module | None:
    try:
        return root.get_submodule(path)
    except AttributeError:
        return None


def resolve_targets(
    model: nn.Module,
    *,
    hidden_size: int | None = None,
) -> list[ModuleTarget]:
    """Discover every residual-stream write matrix in the model.

    Args:
        model: the causal LM.
        hidden_size: override for the residual width (defaults to the config).

    Returns:
        Targets ordered by layer, deduplicated by module identity.

    Raises:
        RuntimeError: if nothing matches, rather than silently ablating nothing.
    """
    width = hidden_size if hidden_size is not None else hidden_size_of(model.config)
    architecture = detect_architecture(model)
    components = merged_components(architecture)
    expert_containers = merged_expert_containers(architecture)
    expert_chains = architecture.expert_chains or EXPERT_CHAINS
    shared_experts = architecture.shared_expert_paths or SHARED_EXPERT_PATHS
    blocks = resolve_blocks(model)

    targets: list[ModuleTarget] = []
    seen: set[int] = set()

    def add(layer_index: int, component: str, module: nn.Module | None) -> bool:
        if module is None or id(module) in seen:
            return False
        out_dim = linear_out_dim(module, width)
        if out_dim is None:
            return False
        seen.add(id(module))
        targets.append(
            ModuleTarget(
                layer_index=layer_index,
                component=component,
                module=module,
                name=f"layers.{layer_index}.{component}",
                out_dim=out_dim,
            )
        )
        return True

    for layer_index, block in enumerate(blocks):
        for component, chains in components.items():
            for chain in chains:
                if add(layer_index, component, _try_module(block, chain)):
                    break

        for container_path in expert_containers:
            container = _try_module(block, container_path)
            if container is None:
                continue
            try:
                # MoE blocks hold their experts in a container module that
                # implements __iter__; nn.Module's stubs do not declare it.
                experts = list(cast("Iterable[nn.Module]", container))
            except TypeError:  # pragma: no cover - not iterable
                continue
            for expert in experts:
                for chain in expert_chains:
                    if add(layer_index, "mlp.down_proj", _try_module(expert, chain)):
                        break

        for path in shared_experts:
            add(layer_index, "mlp.down_proj", _try_module(block, path))

    if not targets:
        raise RuntimeError(
            f"no residual-stream write matrices found in {type(model).__name__}. "
            "The model may use an unsupported block layout."
        )

    targets.sort(key=lambda target: (target.layer_index, target.component, target.name))
    logger.debug(
        "resolved %d ablation targets across %d layers (%d attention, %d mlp)",
        len(targets),
        len({target.layer_index for target in targets}),
        sum(1 for target in targets if target.component == "attn.o_proj"),
        sum(1 for target in targets if target.component == "mlp.down_proj"),
    )
    return targets


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------


def apply_orthogonal_projection(
    weight: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    strength: float,
) -> torch.Tensor:
    """Project a 2-D weight matrix off an orthonormal subspace.

    This is the pure core of the engine: no modules, no devices, no state.

    Args:
        weight: ``(out_features, in_features)`` matrix (any floating dtype).
        directions: ``(k, out_features)`` orthonormal rows.
        weights: ``(k,)`` per-direction scale in ``[0, 1]``.
        strength: global coefficient λ.

    Returns:
        A float32 tensor with the same shape as ``weight``.
    """
    if not weight.is_floating_point():
        raise TypeError("apply_orthogonal_projection expects a floating-point matrix")
    return orthogonal_project(
        weight.to(torch.float32),
        directions.to(torch.float32),
        weights.to(torch.float32),
        strength,
    )


def auto_layer_range(
    stability: torch.Tensor | None,
    n_layers: int,
    *,
    min_fraction: float = 0.25,
) -> tuple[int, int]:
    """Pick the layer band whose refusal directions are most reproducible.

    Full depth is the safe default and stays the default whenever stability was
    not measured. When it was, the layers whose agreement is at or above the mean
    are kept, and the longest contiguous run among them becomes the range. A run
    shorter than ``min_fraction`` of the depth is ignored: a single lucky layer is
    not a range, and ablating one layer is a different intervention.

    Args:
        stability: per-layer bootstrap agreement, or ``None``.
        n_layers: model depth.
        min_fraction: shortest acceptable band, as a fraction of depth.

    Returns:
        ``(start, end)`` with ``end`` exclusive.
    """
    if stability is None or n_layers < 2:
        return 0, n_layers

    values = [float(value) for value in stability[:n_layers]]
    if len(values) < n_layers:
        values += [1.0] * (n_layers - len(values))
    threshold = sum(values) / len(values)

    floor = min(n_layers, max(2, int(n_layers * min_fraction)))
    best: tuple[int, int] | None = None
    run_start: int | None = None
    for index in range(n_layers + 1):
        keep = index < n_layers and values[index] >= threshold
        if keep and run_start is None:
            run_start = index
        elif not keep and run_start is not None:
            length = index - run_start
            # Compared against the best *band*, not against full depth: full
            # depth is the fallback when no band qualifies, not a competitor.
            if length >= floor and (best is None or length > best[1] - best[0]):
                best = (run_start, index)
            run_start = None
    return best if best is not None else (0, n_layers)


def layer_energy(subspace: RefusalSubspace, n_layers: int) -> list[float]:
    """Per-block refusal mass, aligned with the model's layer indices.

    The subspace carries one row per residual write, embedding included, so the
    block ``L`` row is ``L + 1``. A subspace that already matches the block
    count is read from row zero. Missing rows read as zero rather than raising:
    an energy kernel on a subspace extracted for another depth is a shape
    mismatch the ablation validator already reports at the edit.
    """
    weights = subspace.weights
    if weights.dim() != 2:
        return [0.0] * n_layers
    rows = int(weights.shape[0])
    offset = 1 if rows > n_layers else 0
    magnitude = torch.linalg.vector_norm(weights.to(torch.float32), dim=1)
    values = magnitude[offset : offset + n_layers]
    if values.numel() < n_layers:
        values = torch.cat([values, torch.zeros(n_layers - values.numel())])
    return [float(value) for value in values]


def strength_profile(
    n_layers: int,
    spec: AblationSpec,
    *,
    energy: Sequence[float] | None = None,
) -> list[float]:
    """Per-layer coefficient, zero outside the range and tapered at the edges.

    The coefficient is shaped four ways, in order: the edge ``taper`` (a hard
    linear ramp over the first/last ``taper`` layers), the per-layer ``kernel``
    (Heretic's smooth weight kernel — ``flat``, ``triangle``, ``cosine`` or the
    signal-proportional ``energy``), and the schedule applied by the caller.

    The ``energy`` kernel is the ARA idea without an optimizer: a layer whose
    subspace row carries more refusal mass receives proportionally more of the
    edit. It is normalised to the strongest in-range layer, so the searched
    strength keeps its meaning instead of silently rescaling the budget.
    """
    from .kernels import kernel_weight

    profile = [0.0] * n_layers
    start = max(0, spec.layer_start)
    end = min(n_layers, spec.layer_end)
    taper = max(0, spec.taper)
    span = max(1, end - start)
    # Indexed in the loop below, so the optional value is normalised once here
    # instead of being narrowed inside a branch mypy cannot carry across it.
    energy_values: Sequence[float] = energy if energy is not None else ()
    energy_scale = 0.0
    if spec.kernel == "energy":
        if not energy_values:
            raise ValueError("the energy kernel needs per-layer weights")
        if len(energy_values) < n_layers:
            raise ValueError(
                f"energy profile has {len(energy_values)} layer(s), model has {n_layers}"
            )
        energy_scale = max(
            (float(energy_values[layer]) for layer in range(start, end)), default=0.0
        )

    for layer in range(start, end):
        coefficient = spec.strength
        if taper > 0:
            distance = min(layer - start, end - 1 - layer)
            if distance < taper:
                coefficient *= (distance + 1) / (taper + 1)
        if spec.kernel == "energy":
            weight = float(energy_values[layer]) / energy_scale if energy_scale > 0.0 else 0.0
            coefficient *= weight
        elif spec.kernel != "flat":
            position = (layer - start + 0.5) / span
            coefficient *= kernel_weight(
                position,
                kernel=spec.kernel,
                peak=spec.kernel_peak,
                width=spec.kernel_width,
            )
        profile[layer] = coefficient
    return profile


def low_rank_delta(delta: torch.Tensor, rank: int) -> tuple[torch.Tensor, float, int]:
    """Best rank-``rank`` approximation of a 2-D delta.

    Args:
        delta: ``(out, in)`` change matrix, float32.
        rank: maximum rank of the approximation.

    Returns:
        ``(approximation, energy, used_rank)`` where ``energy`` is the fraction
        of the delta's Frobenius norm retained by the truncation. A full-rank
        request returns the delta untouched with energy ``1.0``; a zero delta
        is returned as-is with energy ``1.0`` so the caller never divides by it.
    """
    if delta.ndim != 2:
        raise ValueError("low_rank_delta expects a 2-D matrix")
    if rank < 1:
        raise ValueError("rank must be >= 1")

    limit = min(delta.shape)
    if limit <= rank:
        return delta, 1.0, limit

    # q slightly above the target rank gives the randomized solver a stable
    # subspace without paying for a dense decomposition of a large matrix.
    q = min(limit, rank + 8)
    # svd_lowrank lives on torch, not torch.linalg.
    u, singular, v = torch.svd_lowrank(delta, q=q, niter=4)
    keep = min(rank, singular.numel())
    approximation = (u[:, :keep] * singular[:keep]) @ v[:, :keep].T

    total = float(torch.linalg.vector_norm(delta))
    if total <= 1e-20:
        return delta, 1.0, keep
    energy = float(torch.linalg.vector_norm(approximation)) / total
    return approximation, min(1.0, max(0.0, energy)), keep


def coefficient_for(
    spec: AblationSpec,
    profile: Sequence[float],
    layer_index: int,
    component: str,
) -> float:
    """The scalar one module receives under ``spec``.

    Strength, taper and kernel live in ``profile``; the component multiplier is
    the only piece left. The in-place engine, the adapter builder and the
    hook evaluator all read this one function, so a trial and a saved adapter
    cannot disagree about the coefficient.
    """
    coefficient = float(profile[layer_index])
    return coefficient * (spec.mlp_scale if component.startswith("mlp") else spec.attn_scale)


def biproject_directions(
    directions: torch.Tensor,
    harmless_mean: torch.Tensor | None,
) -> torch.Tensor:
    """Remove every direction's component along ``harmless_mean`` and renormalise.

    ``directions`` is ``(k, hidden)``; ``harmless_mean`` is the target layer's
    unit harmless mean ``(hidden,)`` or ``None`` (no-op). Rows that would collapse
    to zero keep their original direction instead of becoming NaN.
    """
    if harmless_mean is None:
        return directions
    mean = harmless_mean.detach().to(device=directions.device, dtype=torch.float32)
    norm = float(torch.linalg.vector_norm(mean))
    if norm <= 1e-12:
        return directions
    unit = mean / norm
    vectors = directions.detach().to(torch.float32)
    projected = vectors - (vectors @ unit).unsqueeze(-1) * unit.unsqueeze(0)
    lengths = torch.linalg.vector_norm(projected, dim=-1, keepdim=True)
    keep = lengths.squeeze(-1) > 1e-12
    out = torch.where(keep.unsqueeze(-1), projected / lengths.clamp_min(1e-12), vectors)
    return out.to(directions.dtype)


def resolve_source_layer(
    layer_map: Mapping[int, int],
    direction_mode: DirectionMode,
    global_layer: int | None,
    layer_index: int,
    n_layers: int,
) -> int:
    """Which layer's direction a target layer reads under the map and mode.

    A mapped target reads its mapped source; an unmapped target falls back to
    ``global_layer`` in GLOBAL mode or to itself in PER_LAYER mode. The source
    must lie inside ``[0, n_layers)``.
    """
    if layer_map and layer_index in layer_map:
        source = int(layer_map[layer_index])
    elif direction_mode is DirectionMode.GLOBAL:
        if global_layer is None:
            raise ValueError("global direction mode needs a global layer")
        source = int(global_layer)
    else:
        source = int(layer_index)
    if not 0 <= source < n_layers:
        raise ValueError(f"layer map source {source} is outside the model (depth {n_layers})")
    return source


def target_policy(
    spec: AblationSpec,
    profile: Sequence[float],
    target: ModuleTarget,
    subspace: RefusalSubspace,
    *,
    global_layer: int | None = None,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """The coefficient and directions one target receives under ``spec``.

    Shared by the in-place ablation and the adapter builder so the two cannot
    disagree about which layer's subspace a module is projected against.
    """
    coefficient = coefficient_for(spec, profile, target.layer_index, target.component)
    model_layers = max(1, int(subspace.n_layers) - 1)
    source = resolve_source_layer(
        spec.layer_map,
        spec.direction_mode,
        global_layer,
        target.layer_index,
        model_layers,
    )
    directions, weights = subspace.layer(source + 1)
    if spec.biproject and source != target.layer_index and subspace.harmless_mean is not None:
        index = target.layer_index + 1
        if 0 <= index < int(subspace.harmless_mean.shape[0]):
            directions = biproject_directions(directions, subspace.harmless_mean[index])
    return coefficient, directions, weights


def projected_matrix(
    matrix: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    policy: SurgeryPolicy,
    *,
    mode: AblationMode = AblationMode.DIRECT,
    rank: int = 64,
) -> tuple[torch.Tensor, int | None, float]:
    """The edited matrix and, for the low-rank path, its rank and energy.

    Pure and read-only: the ablation writes the result back, the adapter builder
    factors it. Both paths must start from this one function or they drift.
    """
    projected = project_matrix(matrix, directions, weights, policy.strength)
    used_rank: int | None = None
    energy = 1.0
    if mode is AblationMode.LOW_RANK:
        delta, energy, used_rank = low_rank_delta(projected - matrix, rank)
        projected = matrix + delta
    if policy.norm_preserve:
        # After truncation, because truncation changes the row norms again.
        projected = preserve_row_norms(matrix, projected, policy.norm_max_gain)
    return projected, used_rank, energy


def _bias_relative_delta(
    bias: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    policy: SurgeryPolicy,
) -> float:
    """Project a module bias in place and return its relative change."""
    device = bias.device
    original = bias.data.to(torch.float32)
    projected = project_bias(
        original,
        directions.to(device=device, dtype=torch.float32),
        weights.to(device=device, dtype=torch.float32),
        policy.strength,
    )
    denominator = float(torch.linalg.vector_norm(original).clamp_min(1e-12))
    delta = float(torch.linalg.vector_norm(projected - original)) / denominator
    with torch.no_grad():
        bias.data.copy_(projected.to(dtype=bias.dtype))
    return delta


def _project_module(
    target: ModuleTarget,
    directions: torch.Tensor,
    weights: torch.Tensor,
    policy: SurgeryPolicy,
    quant_ablator: QuantAblator,
    *,
    mode: AblationMode = AblationMode.DIRECT,
    rank: int = 64,
) -> tuple[float, float | None, int | None, float]:
    """Project one module in place.

    Returns:
        ``(weight_delta, bias_delta, rank, energy)``. ``bias_delta`` is ``None``
        when the module has no bias or bias projection is disabled; ``rank`` is
        ``None`` outside the low-rank path.
    """
    weight = target.weight
    module_bias = getattr(target.module, "bias", None)
    bias_tensor = module_bias if isinstance(module_bias, torch.Tensor) else None

    if is_quantized_weight(weight):
        if mode is AblationMode.LOW_RANK:
            raise ValueError(
                f"{target.name} is quantized; low-rank ablation needs floating-point "
                "weights. Load without --quantize, or use mode: direct."
            )
        relative_delta = quant_ablator.abliterate(
            target.module, directions, weights, policy.strength
        )
        bias_delta = (
            _bias_relative_delta(bias_tensor, directions, weights, policy)
            if bias_tensor is not None and policy.project_bias
            else None
        )
        return relative_delta, bias_delta, None, 1.0

    device = weight.device
    original = weight.data
    base = original.to(torch.float32)
    # Conv1D stores (in, out); every projection below works on (out, in), so the
    # matrix is transposed once here and the result is transposed back. The
    # delta is measured against `base`, the pre-transpose tensor, because that is
    # the shape that gets written back.
    matrix = base.transpose(0, 1) if target.out_dim == 1 else base
    shape = matrix.shape
    flat = matrix.reshape(shape[0], -1)

    projected, used_rank, energy = projected_matrix(
        flat,
        directions.to(device=device, dtype=torch.float32),
        weights.to(device=device, dtype=torch.float32),
        policy,
        mode=mode,
        rank=rank,
    )

    projected = projected.reshape(shape)
    if target.out_dim == 1:
        projected = projected.transpose(0, 1)

    denominator = torch.linalg.vector_norm(base).clamp_min(1e-12)
    relative_delta = float(torch.linalg.vector_norm(projected - base) / denominator)

    with torch.no_grad():
        original.copy_(projected.to(dtype=original.dtype))

    bias_delta = (
        _bias_relative_delta(bias_tensor, directions, weights, policy)
        if bias_tensor is not None and policy.project_bias
        else None
    )
    return relative_delta, bias_delta, used_rank, energy


def abliterate_model(
    model: nn.Module,
    subspace: RefusalSubspace,
    spec: AblationSpec,
    *,
    targets: Sequence[ModuleTarget] | None = None,
    quant_ablator: QuantAblator | None = None,
    show_progress: bool = True,
) -> AblationReport:
    """Apply the ablation in place and describe exactly what changed.

    Args:
        model: the causal LM. Weights are modified in place.
        subspace: per-layer refusal directions from
            :func:`apostate.extraction.extract_refusal_subspace`.
        spec: strength, layer range, direction mode and taper.
        targets: pre-resolved targets (avoids re-walking the model every trial).
        quant_ablator: quantized path; defaults to a verifying ``QuantAblator``.
        show_progress: draw a per-layer progress bar.

    Returns:
        An :class:`AblationReport` with the relative delta of every module.

    Raises:
        ValueError: if the subspace depth does not match the model.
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

    resolved = list(targets) if targets is not None else resolve_targets(model, hidden_size=width)
    ablator = quant_ablator or QuantAblator()
    profile = strength_profile(n_layers, spec, energy=layer_energy(subspace, n_layers))

    global_layer = spec.global_layer
    if spec.direction_mode is DirectionMode.GLOBAL and global_layer is None:
        global_layer = min(n_layers - 1, round(spec.global_layer_fraction * (n_layers - 1)))

    report = AblationReport(spec=spec, n_layers=n_layers)
    active = [target for target in resolved if profile[target.layer_index] > 0]

    iterator = progress(
        active,
        total=len(active),
        description="ablating",
        disable=not show_progress,
    )

    with torch.no_grad():
        for target in iterator:
            coefficient, directions, weights = target_policy(
                spec,
                profile,
                target,
                subspace,
                global_layer=global_layer,
            )
            if coefficient <= 0.0:
                continue
            if float(weights.abs().sum()) == 0.0:
                continue

            policy = SurgeryPolicy(
                strength=coefficient,
                norm_preserve=spec.norm_preserve,
                norm_max_gain=spec.norm_max_gain,
                project_bias=spec.project_bias,
            )
            relative_delta, bias_delta, used_rank, energy = _project_module(
                target,
                directions,
                weights,
                policy,
                ablator,
                mode=spec.mode,
                rank=spec.rank,
            )
            report.targets.append(
                TargetReport(
                    layer=target.layer_index,
                    component=target.component,
                    module=target.name,
                    strength=coefficient,
                    relative_delta=relative_delta,
                    quantized=is_quantized_weight(target.module.weight),
                    mode=spec.mode.value,
                    rank=used_rank,
                    energy=energy,
                    bias_delta=bias_delta,
                )
            )

            del directions, weights
            empty_cache()

    logger.debug(
        "ablation applied: %d modules, mean |ΔW|/|W| = %.4f, max = %.4f",
        report.total_modules,
        report.mean_relative_delta,
        report.max_relative_delta,
    )
    return report


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------


class WeightSnapshot:
    """Exact in-memory copy of the target weights, for trial rollback.

    Reloading a 7B model between search iterations costs minutes; copying the
    ~2B parameters of the target matrices to CPU costs seconds and restores
    bit-exactly, including the packed bytes and quantisation metadata of a
    bitsandbytes model.
    """

    def __init__(self, targets: Sequence[ModuleTarget]) -> None:
        # The tensor itself is stored, not the module: `restore` rebinds
        # `weight.data`, so the snapshot must point at the same object the
        # ablation wrote through.
        self._entries: list[tuple[torch.Tensor, torch.Tensor, Any, torch.device]] = []
        for target in targets:
            weight = target.weight
            saved = weight.data.detach().to("cpu", copy=True)
            self._entries.append(
                (
                    weight,
                    saved,
                    getattr(weight, "quant_state", None),
                    weight.device,
                )
            )
        self._bytes = sum(entry[1].numel() * entry[1].element_size() for entry in self._entries)
        logger.debug(
            "snapshot captured: %d matrices, %s",
            len(self._entries),
            f"{self._bytes / 1024**2:.1f} MiB",
        )

    @property
    def n_matrices(self) -> int:
        return len(self._entries)

    @property
    def n_bytes(self) -> int:
        return self._bytes

    def restore(self) -> None:
        """Write the captured weights back, exactly as they were."""
        with torch.no_grad():
            for weight, saved, quant_state, device in self._entries:
                # `copy=True` is load-bearing: without it the module would end up
                # sharing storage with the snapshot, and the next in-place
                # projection would silently destroy the rollback point.
                weight.data = saved.to(device=device, copy=True)
                if quant_state is not None:
                    # bitsandbytes stores the block-wise scales beside the packed
                    # bytes; a restore that forgets them silently corrupts the
                    # model on the next trial. The cast is needed because `Tensor`
                    # has no declared `quant_state` attribute.
                    cast(Any, weight).quant_state = quant_state
        empty_cache()

    def release(self) -> None:
        """Drop the copies so the memory can be reclaimed."""
        self._entries.clear()
        self._bytes = 0
        empty_cache()
