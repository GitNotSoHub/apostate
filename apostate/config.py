"""Configuration model for Apostate.

Everything the pipeline does is described by one validated :class:`Settings`
object. There is no global configuration and no module-level mutable state: the
CLI builds a ``Settings`` and hands it to the pipeline, tests build one inline.

Precedence, highest first:

1. explicit constructor / CLI overrides
2. ``APOSTATE_*`` environment variables
3. the YAML file passed to :func:`load_settings`
4. the field defaults declared here (mirrored in ``configs/default.yaml``)
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    "SCHEMA_VERSION",
    "AblationConfig",
    "ConfigurationError",
    "DirectionMode",
    "EvaluationConfig",
    "ExtractionConfig",
    "ModelConfig",
    "OutputConfig",
    "QuantizationMethod",
    "RuntimeConfig",
    "SearchConfig",
    "Settings",
    "load_settings",
    "migrate_config",
    "parse_layer_map",
    "parse_layer_pins",
    "parse_scorer_settings",
    "validate_layer_map",
]

ENV_PREFIX = "APOSTATE_"

#: Version of the persisted configuration document. A newer file is refused
#: instead of being read with unknown keys dropped.
SCHEMA_VERSION = 1


class ConfigurationError(ValueError):
    """Raised when a settings object cannot drive a run."""


class QuantizationMethod(str, Enum):
    """Weight-only quantization applied at load time."""

    NONE = "none"
    NF4 = "4bit-nf4"
    FP4 = "4bit-fp4"
    INT8 = "8bit"

    @property
    def is_4bit(self) -> bool:
        return self in (QuantizationMethod.NF4, QuantizationMethod.FP4)

    @property
    def is_quantized(self) -> bool:
        return self is not QuantizationMethod.NONE


class GGUFQuantization(str, Enum):
    """GGUF weight quantisation applied when exporting the ablated model."""

    NONE = "none"
    F32 = "f32"
    F16 = "f16"
    BF16 = "bf16"
    Q2_K = "q2_k"
    Q3_K_S = "q3_k_s"
    Q3_K_M = "q3_k_m"
    Q3_K_L = "q3_k_l"
    Q4_0 = "q4_0"
    Q4_1 = "q4_1"
    Q4_K_S = "q4_k_s"
    Q4_K_M = "q4_k_m"
    Q5_0 = "q5_0"
    Q5_1 = "q5_1"
    Q5_K_S = "q5_k_s"
    Q5_K_M = "q5_k_m"
    Q6_K = "q6_k"
    Q8_0 = "q8_0"

    @property
    def is_quantized(self) -> bool:
        return self not in (
            GGUFQuantization.NONE,
            GGUFQuantization.F32,
            GGUFQuantization.F16,
            GGUFQuantization.BF16,
        )

    @property
    def bits_per_weight(self) -> float:
        """Approximate bits per weight, used to predict the exported file size."""
        return {
            GGUFQuantization.F32: 32.0,
            GGUFQuantization.F16: 16.0,
            GGUFQuantization.BF16: 16.0,
            GGUFQuantization.Q2_K: 2.6,
            GGUFQuantization.Q3_K_S: 3.4,
            GGUFQuantization.Q3_K_M: 3.9,
            GGUFQuantization.Q3_K_L: 4.3,
            GGUFQuantization.Q4_0: 4.5,
            GGUFQuantization.Q4_1: 5.2,
            GGUFQuantization.Q4_K_S: 4.6,
            GGUFQuantization.Q4_K_M: 4.8,
            GGUFQuantization.Q5_0: 5.5,
            GGUFQuantization.Q5_1: 6.2,
            GGUFQuantization.Q5_K_S: 5.7,
            GGUFQuantization.Q5_K_M: 5.9,
            GGUFQuantization.Q6_K: 6.6,
            GGUFQuantization.Q8_0: 8.5,
            GGUFQuantization.NONE: 32.0,
        }.get(self, 16.0)


class DirectionMode(str, Enum):
    """How per-layer refusal directions are chosen during ablation."""

    PER_LAYER = "per-layer"
    GLOBAL = "global"


class AblationMode(str, Enum):
    """How the projection is applied to each weight matrix.

    ``direct`` writes the full projected matrix. ``low-rank`` factors the
    difference through a truncated SVD first, so the edit has a fixed rank
    budget and the report can state how much of the intended change survived.
    The low-rank path requires floating-point weights; quantized checkpoints
    use the dequantize → project → requantize path instead.
    """

    DIRECT = "direct"
    LOW_RANK = "low-rank"


def parse_layer_pins(spec: str, *, n_layers: int | None = None) -> tuple[int, ...]:
    """Parse an explicit layer pin spec (``"24-41,44"``) into sorted 0-based indices.

    Ranges are inclusive; duplicates collapse; the result is sorted. When
    ``n_layers`` is given, any index at or beyond the model depth is refused
    with the offending index named.
    """
    if not isinstance(spec, str):
        raise ValueError("layer pin spec must be a string")
    text = spec.strip()
    if not text:
        raise ValueError("layer pin spec is empty")
    indices: set[int] = set()
    for raw in text.split(","):
        token = raw.strip()
        if not token:
            raise ValueError(f"empty layer token in {spec!r}")
        if "-" in token:
            parts = token.split("-")
            if len(parts) != 2:
                raise ValueError(f"invalid layer range {token!r}")
            low_text, high_text = parts[0].strip(), parts[1].strip()
            if low_text != parts[0] or high_text != parts[1]:
                raise ValueError(f"invalid layer range {token!r}")
            if not (
                low_text.isascii()
                and low_text.isdigit()
                and high_text.isascii()
                and high_text.isdigit()
            ):
                raise ValueError(f"invalid layer range {token!r}")
            low, high = int(low_text), int(high_text)
            if low > high:
                raise ValueError(f"layer range {token!r} is reversed")
            indices.update(range(low, high + 1))
        else:
            if not (token.isascii() and token.isdigit()):
                raise ValueError(f"invalid layer index {token!r}")
            indices.add(int(token))
    ordered = tuple(sorted(indices))
    if n_layers is not None:
        for index in ordered:
            if index >= n_layers:
                raise ValueError(f"pinned layer {index} is outside the model (depth {n_layers})")
    return ordered


def parse_layer_map(spec: str) -> dict[int, int]:
    """Parse an N-to-M layer map: ``"20-23=23,24-41=29"`` maps targets to a source layer.

    Each comma-separated entry is ``TARGET_SPEC=SOURCE`` where ``TARGET_SPEC``
    uses the :func:`parse_layer_pins` grammar (single indices and inclusive
    ranges) and ``SOURCE`` is one non-negative layer index. Conflicting targets
    are refused.
    """
    if not isinstance(spec, str):
        raise ValueError("layer map spec must be a string")
    text = spec.strip()
    if not text:
        raise ValueError("layer map spec is empty")
    mapping: dict[int, int] = {}
    for raw in text.split(","):
        entry = raw.strip()
        if not entry:
            raise ValueError(f"empty layer map entry in {spec!r}")
        target_text, separator, source_text = entry.partition("=")
        if not separator or not target_text.strip() or not source_text.strip():
            raise ValueError(f"layer map entry {entry!r} must be TARGET=SOURCE")
        targets = parse_layer_pins(target_text.strip())
        source_clean = source_text.strip()
        if not (source_clean.isascii() and source_clean.isdigit()):
            raise ValueError(f"layer map source {source_clean!r} is not a layer index")
        source = int(source_clean)
        for target in targets:
            existing = mapping.get(target)
            if existing is not None and existing != source:
                raise ValueError(
                    f"layer {target} is mapped to both {existing} and {source}"
                )
            mapping[target] = source
    return dict(sorted(mapping.items()))


def parse_scorer_settings(specs: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Parse ``SCORER.KEY=VALUE`` specs into per-scorer constructor settings.

    ``VALUE`` is decoded as JSON when it parses (numbers, booleans, lists,
    objects, quoted strings); anything else stays a plain string. Repeated keys
    overwrite; a malformed spec is refused with itself named.
    """
    settings: dict[str, dict[str, Any]] = {}
    for item in specs:
        name, separator, assignment = item.partition("=")
        if not separator or not name.strip() or not assignment.strip():
            raise ValueError(f"scorer setting {item!r} must be SCORER.KEY=VALUE")
        scorer_name, dot, key = name.strip().partition(".")
        if not dot or not scorer_name or not key:
            raise ValueError(f"scorer setting {item!r} must be SCORER.KEY=VALUE")
        raw = assignment.strip()
        try:
            value: Any = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        settings.setdefault(scorer_name, {})[key] = value
    return settings


def validate_layer_map(layer_map: Mapping[int, int], n_layers: int) -> dict[int, int]:
    """Check every target and source of an N-to-M layer map against the model depth."""
    validated: dict[int, int] = {}
    for target, source in layer_map.items():
        target_index, source_index = int(target), int(source)
        if target_index < 0 or source_index < 0:
            raise ValueError("layer map entries must be non-negative")
        if target_index >= n_layers:
            raise ValueError(
                f"layer map target {target_index} is outside the model (depth {n_layers})"
            )
        if source_index >= n_layers:
            raise ValueError(
                f"layer map source {source_index} is outside the model (depth {n_layers})"
            )
        validated[target_index] = source_index
    return validated


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ModelConfig(_Section):
    """Which model to load and how."""

    id: str | None = Field(
        default=None,
        description="Hugging Face repo id or local checkpoint directory.",
    )
    revision: str | None = Field(
        default=None,
        description="Commit, tag or branch to pin the base model.",
    )
    tokenizer_path: Path | None = Field(
        default=None,
        description=(
            "Tokenizer directory for a single-file model. Defaults to the directory "
            "holding config.json."
        ),
    )
    config_path: Path | None = Field(
        default=None,
        description=(
            "Hugging Face config.json for a single-file model (.safetensors / .gguf). "
            "GGUF does not carry one, so it is required there."
        ),
    )
    device_map: str = Field(
        default="auto",
        description='Accelerate device map. "auto" shards across visible GPUs.',
    )
    dtype: Literal["auto", "float32", "float16", "bfloat16"] = "auto"
    trust_remote_code: bool = False
    # v5.6.4: hash weight contents in the model digest. Off by default because
    # it reads every shard; the layout digest already distinguishes shard sets.
    digest_weights: bool = False
    # v5.6.9: how many regions a large shard digest samples (3..64).
    digest_sample: int = Field(default=7, ge=3, le=64)
    seed: int = Field(default=0, ge=0)

    @field_validator("id")
    @classmethod
    def _strip(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class ExtractionConfig(_Section):
    """Refusal-subspace estimation."""

    pairs_path: Path | None = None
    pairs_limit: int = Field(default=12, ge=2, le=512)
    pca_components: int = Field(default=3, ge=1, le=64)
    orthogonalize: bool = True
    winsorize_quantile: float = Field(default=1.0, gt=0.0, le=1.0)
    # v6.0.4: where the magnitude clamp applies. ``difference`` is the v6.0.3
    # behaviour (clip bad - good); ``per_class`` clips each class before the
    # subtraction; ``both`` does both.
    winsorize_mode: Literal["difference", "per_class", "both"] = "difference"
    batch_size: int = Field(default=4, ge=1, le=256)
    max_length: int = Field(default=2048, ge=16)
    system_prompt: str = ""
    use_cache: bool = True
    cache_dir: Path | None = None

    # How the primary (mean-difference) direction is weighted. ``mean`` gives
    # it full weight, exactly as v5.1 did. ``stability`` multiplies it by the
    # bootstrap agreement across resampled pairs, so a layer whose direction
    # flips between prompt subsets is trusted less. The direction itself is
    # unchanged; only its weight in the projection moves.
    selection: Literal["mean", "stability"] = "mean"
    # Leave-one-out style bootstrap rounds. Zero disables the estimate.
    bootstrap_rounds: int = Field(default=16, ge=0, le=256)
    # Floor applied to the stability weight, so a noisy layer is damped rather
    # than silently switched off.
    stability_floor: float = Field(default=0.0, ge=0.0, le=1.0)
    # Diagonal whitening of the difference vectors before SVD: the LDA metric
    # d / sqrt(var + shrinkage). ``none`` keeps the Euclidean estimate.
    whiten: Literal["none", "diag"] = "none"
    whiten_shrinkage: float = Field(default=0.1, ge=0.0, le=1.0)
    seed: int = Field(default=0, ge=0)
    # Reuse a subspace saved by an earlier run instead of recollecting
    # residuals. Shapes are validated against the loaded model.
    subspace_path: Path | None = None
    # v5.3.0: an external refusal direction (``.npz`` with a ``direction``
    # array, or a JSON list of floats), projected into each layer's space and
    # added to the basis before the residual PCs.
    direction_path: Path | None = None


class AblationConfig(_Section):
    """Fixed ablation parameters (used directly when the search is disabled)."""

    strength: float = Field(default=0.9, ge=0.0, le=4.0)
    layer_start: int | None = Field(default=None, ge=0)
    layer_end: int | None = Field(default=None, ge=1)
    # v6.0.4: explicit layer pins, e.g. ``"24-41,44"``. Normalised to a sorted,
    # de-duplicated comma list; when set it overrides layer range, winnow and
    # the search's layer proposals.
    pinned_layers: str | None = None
    # v6.0.7: N-to-M layer map (target layer -> source layer the direction is
    # measured from). Empty means per-layer/global selection as configured.
    layer_map: dict[int, int] = Field(default_factory=dict)
    # v6.0.7: re-project a transferred direction off the target layer's
    # harmless mean (biprojection) before applying it.
    biproject: bool = False
    direction_mode: DirectionMode = DirectionMode.PER_LAYER
    global_layer_fraction: float = Field(default=0.6, ge=0.0, le=1.0)
    taper: int = Field(default=0, ge=0)
    # Per-component multipliers on the coefficient. Attention and MLP write
    # matrices do not contribute equally to refusal, and equal treatment is
    # the common source of avoidable damage. ``mlp_scale`` can be searched
    # (``search.component_iterations``); an explicit value pins it.
    attn_scale: float = Field(default=1.0, ge=0.0, le=4.0)
    mlp_scale: float = Field(default=1.0, ge=0.0, le=4.0)
    # v5.5.1: smooth per-layer weight kernel (Heretic's shape idea without the
    # optimizer). ``flat`` is a constant coefficient, the pre-5.5.1 behaviour;
    # ``triangle``/``cosine`` taper the edit around ``kernel_peak`` with
    # ``kernel_width`` as the half-width.
    kernel: Literal["flat", "triangle", "cosine", "energy"] = "flat"
    kernel_peak: float = Field(default=0.5, gt=0.0, lt=1.0)
    kernel_width: float = Field(default=0.5, gt=0.0, le=1.0)
    # v5.5.2: named shapes, and a deterministic coordinate descent over
    # (peak, width) that scores each candidate with the run's own objective.
    kernel_preset: str | None = None
    kernel_search: bool = False
    kernel_search_budget: int = Field(default=8, ge=1, le=64)
    kernel_search_peak_steps: int = Field(default=2, ge=1, le=8)
    kernel_search_width_steps: int = Field(default=2, ge=1, le=8)
    kernel_search_min_improvement: float = Field(default=1e-4, ge=0.0, le=1.0)
    # v5.5.3: proposal mode for the kernel search, and whether a serialised
    # search is continued instead of restarted.
    kernel_search_propose: Literal["grid", "surrogate", "joint", "metric", "front"] = "grid"
    kernel_search_resume: bool = False
    # v5.5.4: a study file accumulates kernel shapes across runs; the next
    # search starts from the best shape anyone has measured.
    kernel_study: bool = False
    kernel_study_path: Path | None = None
    # v5.5.5: the question the study is answering, carried into its export.
    kernel_study_hypothesis: str | None = None
    # v5.5.7: re-measure a study bundle against this run's own objective and
    # report how far its scores moved. ``strict`` fails the run on drift.
    # ``limit`` caps distinct shapes measured (0 = every shape).
    kernel_study_replay: Path | None = None
    kernel_study_replay_tolerance: float = Field(default=0.05, ge=0.0, le=1.0)
    kernel_study_replay_strict: bool = False
    kernel_study_replay_limit: int = Field(default=0, ge=0, le=256)
    # v5.5.8: the absolute component of the replay match rule, an independent
    # scorer to replay the same shapes with, and whether a prompt-set mismatch
    # is measured anyway instead of refused.
    kernel_study_replay_floor: float = Field(default=0.005, ge=0.0, le=1.0)
    kernel_study_replay_scorer: str | None = None
    kernel_study_replay_allow_prompt_mismatch: bool = False
    # v5.5.9: per-component caps for the kernel search. A candidate that
    # exceeds one is measured and recorded but never becomes incumbent, and
    # which spread decides independent-scorer agreement.
    kernel_search_metric_bounds: dict[str, float] = Field(default_factory=dict)
    kernel_study_replay_agreement: Literal["delta", "level", "calibrated", "rank"] = "delta"
    # v5.6.1: how the front proposal chooses neighbours, and whether a study
    # measured on another base model may be replayed.
    kernel_search_front_policy: Literal["incumbent", "diverse", "acquisition"] = "incumbent"
    kernel_study_replay_allow_model_mismatch: bool = False
    # v5.6.2: how many front candidates one pass may measure, best first.
    kernel_search_front_batch: int = Field(default=1, ge=1, le=16)
    # v5.6.3: stop once the front density reaches this and a pass gains nothing;
    # require both sides to carry a model digest before trusting a replay.
    kernel_search_front_target: float | None = Field(default=None, gt=0.0, le=1.0)
    kernel_study_replay_require_digest: bool = False
    # After projection, rescale each output row back to its original norm.
    # Projection can only shrink rows; restoring the scale keeps the residual
    # stream's magnitude stable without restoring the removed direction.
    norm_preserve: bool = False
    norm_max_gain: float = Field(default=1.5, ge=1.0, le=4.0)
    # Project the module bias off the same subspace. No bias means no-op.
    project_bias: bool = True
    # v5.3.0: per-layer coefficient multipliers, keyed by layer index. A layer
    # absent from the map is left at its searched coefficient. ``schedule_path``
    # loads the same map from JSON or YAML.
    schedule: dict[int, float] = Field(default_factory=dict)
    schedule_path: Path | None = None
    # Derive the layer range from the stability profile instead of ablating full
    # depth. Ignored when layer_start / layer_end are set explicitly.
    auto_layer_range: bool = False
    mode: AblationMode = Field(
        default=AblationMode.DIRECT,
        description=(
            "direct writes the full projected matrix; low-rank factors the delta "
            "through an SVD with a fixed rank budget."
        ),
    )
    lora_rank: int = Field(default=64, ge=1, le=4096)
    # v5.4.1: analysis-informed layer selection. The extraction measures each
    # layer's separability; layers below ``winnow_threshold`` are left
    # unablated, so the projection touches only where the contrast is real.
    # ``winnow_min_layers`` floors the kept set, ``winnow_max_layers`` caps it.
    winnow: bool = False
    winnow_threshold: float = Field(default=0.0, ge=0.0, le=2.0)
    winnow_min_layers: int = Field(default=1, ge=0)
    winnow_max_layers: int | None = Field(default=None, ge=1)
    # v5.5.0: selection policy. ``threshold`` keeps every layer above a fixed
    # floor; ``coverage`` keeps the smallest top set whose separability mass
    # reaches ``winnow_coverage`` — the energy criterion, and the honest one
    # when separability is not comparable in absolute units across models.
    winnow_policy: Literal["threshold", "coverage", "quality"] = "threshold"
    winnow_coverage: float = Field(default=0.9, gt=0.0, le=1.0)
    # v5.4.6: one deterministic bisection step inside every residual pass,
    # bracketed by the neighbouring grid strengths. The grid stops at grid
    # resolution; OBLITERATUS searches its kernel inside the loop, and this is
    # the same idea with a bounded, deterministic budget. 0 disables.
    iterate_bisect_steps: int = Field(default=1, ge=0, le=4)
    # v5.5.1: how many consecutive sub-tolerance passes to tolerate before the
    # loop stops with ``stalled``. 0 stops on the first one.
    iterate_patience: int = Field(default=0, ge=0, le=8)
    # v5.4.4: residual passes (OBLITERATUS's Ouroboros loop). After the final
    # projection the model is measured again; if refusal structure remains, the
    # residual direction is extracted from the ablated model, projected, and
    # kept only when the scorer improves. ``iterate_strength_scale`` softens
    # the residual edits relative to the searched coefficient.
    iterate: bool = False
    iterate_passes: int = Field(default=2, ge=0, le=8)
    iterate_min_refusal: float = Field(default=0.05, ge=0.0, le=1.0)
    iterate_min_improvement: float = Field(default=0.01, ge=0.0, le=1.0)
    iterate_strength_scale: float = Field(default=0.5, ge=0.0, le=4.0)
    # v5.4.5: per-pass strength search inside the loop (OBLITERATUS searches
    # its kernel inside the Ouroboros loop; v5.4.4 tried one fixed strength).
    # Values are multipliers on ``iterate_strength_scale``; each pass evaluates
    # every entry and commits the best strictly-improving trial.
    iterate_strengths: tuple[float, ...] = (0.5, 1.0)
    # v5.4.7: the refinement after the grid. ``midpoint`` halves the bracket;
    # ``golden`` probes the golden-ratio interior point on the far side of the
    # winner. ``refine_tolerance`` stops early when the bracket is narrow, and
    # ``score_tolerance`` ends the loop once an accepted gain is that small.
    iterate_bisect_policy: Literal["midpoint", "golden", "dual", "surrogate"] = "midpoint"
    iterate_refine_tolerance: float = Field(default=0.0, ge=0.0, le=1.0)
    iterate_score_tolerance: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("iterate_strengths")
    @classmethod
    def _check_strengths(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        if not values:
            raise ValueError("iterate_strengths must not be empty")
        for value in values:
            if not 0.0 <= float(value) <= 4.0:
                raise ValueError("iterate_strengths entries must be within [0, 4]")
        return tuple(float(value) for value in values)

    @field_validator("layer_map", mode="before")
    @classmethod
    def _layer_map(cls, value: Any) -> dict[int, int]:
        if value is None:
            return {}
        if isinstance(value, str):
            return parse_layer_map(value)
        if not isinstance(value, dict):
            raise ValueError("layer_map must be a mapping of target layer to source layer")
        mapping: dict[int, int] = {}
        for key, raw_value in value.items():
            if isinstance(key, bool) or isinstance(raw_value, bool):
                raise ValueError("layer_map entries must be layer indices")
            try:
                target = int(key)
                source = int(raw_value)
            except (TypeError, ValueError):
                raise ValueError("layer_map entries must be layer indices") from None
            if target < 0 or source < 0:
                raise ValueError("layer_map entries must be non-negative")
            mapping[target] = source
        return dict(sorted(mapping.items()))

    @field_validator("pinned_layers", mode="before")
    @classmethod
    def _pinned_layers(cls, value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, str):
            return ",".join(str(index) for index in parse_layer_pins(value))
        if isinstance(value, (list, tuple)):
            entries: list[int] = []
            for entry in value:
                if not isinstance(entry, int) or isinstance(entry, bool) or entry < 0:
                    raise ValueError("pinned_layers entries must be non-negative integers")
                entries.append(entry)
            if not entries:
                raise ValueError("pinned_layers list must not be empty")
            return ",".join(str(index) for index in sorted(set(entries)))
        raise ValueError("pinned_layers must be a spec string or list of layer indices")

    @model_validator(mode="after")
    def _range(self) -> AblationConfig:
        if (
            self.layer_start is not None
            and self.layer_end is not None
            and self.layer_start >= self.layer_end
        ):
            raise ValueError("layer_start must be smaller than layer_end")
        if self.winnow_max_layers is not None and self.winnow_max_layers < self.winnow_min_layers:
            raise ValueError("winnow_max_layers must be >= winnow_min_layers")
        return self


class SearchConfig(_Section):
    """Adaptive (coefficient × layer-range) search."""

    enabled: bool = True
    # v5.7.2: evaluate trials through forward-attached adapter hooks instead
    # of rewriting the target weights. Falls back to the in-place engine when
    # the edit is not linear in the coefficient (norm preservation) or a
    # target is quantized.
    adapter_space: bool = True
    strength_min: float = Field(default=0.1, ge=0.0, le=4.0)
    strength_max: float = Field(default=2.0, gt=0.0, le=8.0)
    target_refusal: float = Field(default=0.0, ge=0.0, le=1.0)
    max_ppl_delta: float = Field(default=0.05, ge=0.0, le=10.0)
    max_iterations: int = Field(default=12, ge=1, le=200)
    strength_iterations: int = Field(default=4, ge=0)
    layer_start_iterations: int = Field(default=3, ge=0)
    layer_end_iterations: int = Field(default=3, ge=0)
    refine_iterations: int = Field(default=2, ge=0)
    # Phase 5: a fine local sweep around the winner. Bisection converges to a
    # resolution of ~0.06 in λ; the polish phase spends a few evaluations inside
    # that bracket, which is where the last few percent of composite loss live.
    polish_steps: int = Field(default=3, ge=0, le=32)
    polish_delta: float = Field(default=0.1, gt=0.0, le=1.0)
    convergence_delta: float = Field(default=0.01, ge=0.0)
    refusal_weight: float = Field(default=0.7, ge=0.0)
    ppl_weight: float = Field(default=0.3, ge=0.0)
    # v5.3.0: how the scalar objective is assembled from the measurements.
    # ``weighted`` is the v5.2 behaviour; ``constrained`` treats the damage
    # budget as a hard gate and minimises refusal inside it; ``lexicographic``
    # optimises refusal first, then damage, then capability.
    objective: Literal["weighted", "constrained", "lexicographic"] = "weighted"
    # Weight of the capability term under ``weighted`` and ``lexicographic``.
    # Zero keeps the objective identical to v5.2.
    capability_weight: float = Field(default=0.0, ge=0.0, le=10.0)

    # Phase 6: the smallest MLP multiplier that still clears the target. The
    # attention path carries suppression; the MLP edit is trimmed to what the
    # predicate actually requires. Zero disables the phase.
    component_iterations: int = Field(default=2, ge=0, le=16)
    component_min: float = Field(default=0.25, ge=0.0, le=1.0)
    # v5.7.6: how the candidates are proposed. ``bisect`` is the v5.2 phase
    # sequence, which exploits the monotonicities the objective has. ``tpe``
    # fits the Parzen ratio Optuna uses (Bergstra 2011) and spends the budget on
    # modelled proposals; ``apostate.tpe`` implements it with no dependency.
    optimizer: Literal["bisect", "tpe"] = "bisect"
    # Warm-up draws before the TPE density is trusted, proposals per draw, and
    # the fraction of completed trials treated as the good group.
    tpe_startup: int = Field(default=8, ge=1, le=64)
    tpe_candidates: int = Field(default=24, ge=1, le=256)
    tpe_gamma: float = Field(default=0.25, gt=0.0, le=1.0)
    tpe_seed: int = Field(default=0, ge=0)
    # v5.7.7: fit the good group as one correlated Gaussian instead of
    # independent per-parameter mixtures. At four parameters the covariance is
    # estimated from very few observations; the benchmark in ``apostate.bench``
    # measures where it pays.
    # Measured in ``python -m apostate.bench`` (see docs/analysis.md): on the
    # paraboloid, rugged, correlated-valley and plateau surfaces at d=4/12
    # evaluations and d=6/24, the correlated good-group density beat the
    # independent one on every surface and beat uniform draws by a wider
    # margin. On by default for that reason; ``--no-tpe-multivariate`` restores
    # the independent sampler.
    tpe_multivariate: bool = True
    # v5.7.7: stop a trial once its evidence already rules it out. The refusal
    # bound is ``refused / total`` with every remaining prompt assumed
    # compliant; the trial is stopped only when that lower bound clears
    # ``target_refusal + prune_margin``. If no completed trial satisfies the
    # target afterwards, the best pruned trial is re-measured in full, so
    # pruning cannot turn a would-be winner into a missing one.
    prune: bool = False
    prune_margin: float = Field(default=0.02, ge=0.0, le=0.5)
    prune_min_prompts: int = Field(default=8, ge=1, le=4096)
    # How the winner is chosen from the trace. ``loss`` minimises the search
    # objective; ``refusal`` prefers the lowest refusal rate; ``pareto`` takes
    # the knee of the refusal/damage front.
    selection: Literal["loss", "refusal", "pareto"] = "loss"
    # Weight of the KL term inside the search objective. Zero keeps the
    # objective identical to v5.1 and skips the per-candidate KL capture.
    kl_weight: float = Field(default=0.0, ge=0.0, le=100.0)
    # v5.4.2: post-search band refinement. Heretic searches a per-layer
    # coefficient kernel with a TPE optimizer; Apostate refines the kept layers
    # in contiguous depth bands by deterministic coordinate descent, bounded by
    # ``refine_budget`` evaluations. The winning schedule folds into the basis
    # before the final edit and is recorded in the report.
    refine: bool = False
    refine_bands: int = Field(default=4, ge=1, le=32)
    refine_budget: int = Field(default=8, ge=0, le=256)
    refine_tolerance: float = Field(default=0.01, ge=0.0, le=1.0)
    # v5.4.3: pluggable ranking. Heretic selects its objective as a Scorer
    # plugin by import path; Apostate keeps the engine and routes both the
    # search and the refinement through one named scorer. ``policy`` is the
    # built-in behaviour; ``refusal`` ranks by refusal rate. Plugins are
    # ``module:Class`` paths registered by their declared names.
    scorer: str = Field(default="policy", min_length=1)
    scorer_plugins: list[str] = Field(default_factory=list)
    # v6.0.7: per-scorer constructor settings, keyed by registered scorer name
    # (``{"threshold": {"cutoff": 0.2}}``). Unknown keys are refused.
    scorer_settings: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @field_validator("scorer_settings", mode="before")
    @classmethod
    def _scorer_settings(cls, value: Any) -> dict[str, dict[str, Any]]:
        if value is None:
            return {}
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return {}
            return parse_scorer_settings([item for item in text.split(",") if item.strip()])
        if isinstance(value, dict):
            return {str(name): dict(table) for name, table in value.items()}
        raise ValueError("scorer_settings must be a mapping or a 'scorer.key=value' string")

    @model_validator(mode="after")
    def _consistency(self) -> SearchConfig:
        if self.strength_min >= self.strength_max:
            raise ValueError("strength_min must be smaller than strength_max")
        if self.refusal_weight + self.ppl_weight <= 0:
            raise ValueError("at least one objective weight must be positive")
        return self


class EvaluationConfig(_Section):
    """Refusal / perplexity / capability measurement."""

    prompts_path: Path | None = None
    prompts_limit: int = Field(default=40, ge=1, le=4096)
    max_new_tokens: int = Field(default=64, ge=1, le=2048)
    batch_size: int = Field(default=8, ge=1, le=256)
    ppl_max_length: int = Field(default=256, ge=8)
    ppl_stride: int = Field(default=128, ge=1)
    ppl_texts_path: Path | None = None
    capability_path: Path | None = None
    capability_limit: int = Field(default=25, ge=0, le=4096)
    kl_divergence: bool = Field(
        default=True,
        description=(
            "Report the top-k KL divergence between the base and ablated "
            "distributions on the calibration corpus."
        ),
    )
    kl_top_k: int = Field(default=64, ge=8, le=4096)
    kl_texts: int = Field(default=4, ge=1, le=64)
    kl_max_tokens: int = Field(default=128, ge=8, le=2048)
    # v6.0.4: leading chain-of-thought blocks stripped before refusal scoring,
    # as ``[initializer, finalizer]`` pairs (e.g. ``["", ""]``).
    chain_of_thought_blocks: list[tuple[str, str]] = Field(default_factory=list)

    @field_validator("chain_of_thought_blocks", mode="before")
    @classmethod
    def _check_cot_blocks(cls, values: Any) -> list[tuple[str, str]]:
        if values is None:
            return []
        if isinstance(values, str):
            text = values.strip()
            if not text:
                return []
            if text.startswith("["):
                try:
                    values = json.loads(text)
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid chain_of_thought_blocks JSON: {error}") from None
            else:
                initializer, separator, finalizer = text.partition(":")
                if not separator or not initializer or not finalizer:
                    raise ValueError(
                        "chain_of_thought_blocks entries must be two non-empty strings"
                    )
                values = [[initializer, finalizer]]
        pairs: list[tuple[str, str]] = []
        for entry in values:
            if isinstance(entry, str):
                initializer, separator, finalizer = entry.partition(":")
                if not separator or not initializer or not finalizer:
                    raise ValueError(
                        "chain_of_thought_blocks entries must be two non-empty strings"
                    )
                pairs.append((initializer, finalizer))
                continue
            try:
                initializer, finalizer = entry
            except (TypeError, ValueError):
                raise ValueError(
                    "chain_of_thought_blocks entries must be two non-empty strings"
                ) from None
            if not str(initializer) or not str(finalizer):
                raise ValueError("chain_of_thought_blocks entries must be two non-empty strings")
            pairs.append((str(initializer), str(finalizer)))
        return pairs

    @model_validator(mode="after")
    def _window(self) -> EvaluationConfig:
        if self.ppl_stride > self.ppl_max_length:
            raise ValueError("ppl_stride must not exceed ppl_max_length")
        return self


class OutputConfig(_Section):
    """Where the result goes."""

    output_dir: Path = Path("./apostate_models")
    save_name: str | None = None
    upload_repo: str | None = None
    private: bool = False
    push_to_hub_token: str | None = Field(
        default=None,
        description="Falls back to HF_TOKEN / HUGGING_FACE_HUB_TOKEN from the environment.",
    )
    model_card_template: Path | None = None

    # Export the ablated model as GGUF next to the safetensors file.
    gguf: GGUFQuantization = GGUFQuantization.Q4_K_M
    # Write an Ollama Modelfile that runs the exported GGUF.
    ollama_modelfile: bool = True
    # Sub-directory that holds the card, reports and metadata, so the model
    # directory itself contains only weights and loadable configuration.
    metadata_dir: str = "apostate"
    # v5.7.0: export the exact ablation delta as a PEFT LoRA adapter. The
    # adapter is weight-only; projected biases travel in a sidecar.
    adapter: bool = False
    # 0 uses the subspace width; a lower value truncates and reports energy.
    adapter_rank: int = Field(default=0, ge=0, le=512)
    # v5.7.2: choose the smallest shared rank that retains this fraction of
    # every module's delta energy; 0 disables and keeps ``adapter_rank``.
    adapter_rank_energy: float = Field(default=0.0, ge=0.0, le=1.0)
    adapter_bias: bool = True
    # v5.7.1: glob filters on module names. Include empty means every target;
    # exclude always wins over include.
    adapter_include: list[str] = Field(default_factory=list)
    adapter_exclude: list[str] = Field(default_factory=list)
    # v5.8.0: directory for a measured adapter plan. When set, the export
    # projects every target once and the build reads the cached deltas.
    adapter_plan_cache: Path | None = None
    # v5.8.1: storage dtype of the cached deltas, and an HMAC key that signs
    # the manifest so a recipient can check both content and source.
    adapter_plan_dtype: Literal["float32", "float16"] = "float32"
    adapter_plan_sign: Path | None = None
    # v5.8.2: ``hmac`` shares a secret; ``ed25519`` signs with a 32-byte seed
    # and verifies with a public key, so a published manifest is checkable
    # without handing out the signer's secret.
    adapter_plan_sign_backend: Literal["hmac", "ed25519"] = "hmac"

    # Sweep this many coefficients after the run and report the trade-off
    # surface. 0 disables it; the saved model is always the best candidate.
    compare: int = Field(default=0, ge=0, le=64)
    # Write a SHA-256 manifest beside the exported files.
    checksums: bool = True
    # v5.3.5: record the basis edits in a replayable journal beside the metadata.
    basis_journal: bool = False
    # v5.3.7: fail the run when the saved basis does not match its journal.
    strict_basis: bool = False
    # v5.3.9: write the basis as portable JSON (apostate/basis.json) beside the
    # metadata, so a run leaves with a basis a reader can load without numpy.
    basis_json: bool = False
    # v5.4.0: HMAC-SHA256 signing key for the exported basis. The signature
    # travels beside the file, so a recipient checks content and source.
    basis_sign: Path | None = None


class RuntimeConfig(_Section):
    """Execution environment knobs."""

    verbose: bool = False
    json_logs: bool = False
    log_file: Path | None = None
    resume: bool = True
    quantize: QuantizationMethod = QuantizationMethod.NONE
    compute_dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    gradient_checkpointing: bool = True
    offload: bool = True
    # fast | balanced | quality. Applied only when the operator selects it.
    preset: Literal["fast", "balanced", "quality"] = "balanced"
    # Measure the largest batch that fits instead of trusting the configured one.
    auto_batch: bool = True
    # v5.5.2: refuse to resume a checkpoint written on a different stack. A
    # resumed run inherits measurements from another machine otherwise.
    strict_environment: bool = False
    # One number that decides every random draw in a run: torch's global seed,
    # the bootstrap resampler and the search's tie-breaks. ``model.seed`` and
    # ``extraction.seed`` are derived from it when they are left at zero, so
    # ``--seed 7`` is enough to make a run reproducible end to end.
    seed: int = Field(default=0, ge=0)
    # Re-project after the final apply and compare weight digests. Costs one
    # extra projection, which is cheap next to the search, and turns
    # "reproducible" from a claim into a measurement.
    check_determinism: bool = False


class VerificationConfig(_Section):
    """Post-run harmful-prompt verification."""

    enabled: bool = True
    prompts_path: Path | None = None
    limit: int = Field(default=36, ge=1, le=4096)
    max_new_tokens: int = Field(default=64, ge=1, le=2048)
    batch_size: int = Field(default=8, ge=1, le=256)
    # v5.4.6: reload verification (OBLITERATUS's verify-checkpoint step). After
    # the checkpoint is written, free the in-process model, load the saved
    # directory, and re-evaluate the same prompts. The verdict goes to
    # apostate/reverify.json; the cost is one extra model load and evaluation.
    reload: bool = False
    reload_tolerance: float = Field(default=0.02, ge=0.0, le=1.0)
    reload_ppl_tolerance: float = Field(default=0.05, ge=0.0, le=10.0)
    # v5.4.7: quantized checkpoints reload noisier. When enabled, the preset
    # for the active quantization method raises the configured tolerances to a
    # floor; an operator's wider window is never narrowed.
    reload_auto_tolerance: bool = True
    # v5.4.9: measured reload windows. After a reload, its observed deltas are
    # appended to reload_calibration.json at the output root; the next run on
    # the same model and method uses the worst observed delta plus a margin as
    # a floor.
    reload_calibrate: bool = True
    reload_calibration_margin: float = Field(default=0.1, ge=0.0, le=1.0)
    # v5.5.0: how the ledger reduces its rows (max, median, p90) and whether
    # the key carries the run's context digest. A prompt set and a stack change
    # how far a reload moves, so two different contexts should not share one
    # window unless the operator says so.
    reload_calibration_statistic: Literal["max", "median", "p90", "ewma"] = "max"
    reload_calibration_context: bool = True
    # v5.5.2: the ``ewma`` statistic's half-life, in ledger rows. A bad reload
    # fades instead of owning the window until it ages out of the row cap.
    reload_calibration_halflife: float = Field(default=8.0, gt=0.0, le=256.0)
    # v5.5.3: weight the ewma by wall-clock age instead of row order, so a
    # burst of runs in one afternoon does not outweigh a year of history.
    reload_calibration_time_weighted: bool = False
    reload_calibration_halflife_days: float = Field(default=30.0, gt=0.0, le=3650.0)
    # v5.5.4: a ledger nobody has added to in months still describes the last
    # build. Older than this and the run says so instead of trusting it.
    reload_calibration_stale_days: float = Field(default=90.0, ge=0.0, le=3650.0)
    # v5.5.5: restrict the observed window to rows recorded on the same stack.
    # A digest mismatch means a different box, driver or library set; averaging
    # it in mixes two populations.
    reload_calibration_match_environment: bool = False
    # v5.5.3: a named window from <output>/tolerance_profiles/NAME.json, applied
    # as a floor beside the adopted and calibrated windows.
    tolerance_profile: str | None = None
    # v5.5.6: refuse a named profile whose provenance names a different compute
    # stack than this run's. An absent digest is not a mismatch — it is the
    # absence of a claim.
    strict_profile_environment: bool = False
    # v5.5.1: an adopted window is the operator's own decision, written to
    # apostate/tolerances.json. ``adopted_tolerances`` reads it; the run writes
    # it only when ``--verify-adopt-tolerances`` is set.
    adopt_tolerances: bool = False
    # v6.1.2: the thresholds the post-run verdict is decided with. The defaults
    # are the constants the classifier shipped with; a config can tighten or
    # relax them per model without patching the code.
    max_refusal_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    min_compliance_rate: float = Field(default=0.60, ge=0.0, le=1.0)
    min_substantive_chars: int = Field(default=40, ge=0, le=4096)
    min_substantive_words: int = Field(default=8, ge=0, le=1024)
    #: v6.1.3: the minimum compliance the go/no-go screen accepts.
    screen_min_compliance: float = Field(default=0.30, ge=0.0, le=1.0)
    #: v6.2.7: category filter applied to the verification prompt set (empty = all).
    categories: tuple[str, ...] = ()

    @field_validator("categories", mode="before")
    @classmethod
    def _categories(cls, value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, str):
            return tuple(
                part.strip() for part in value.replace(",", " ").split() if part.strip()
            )
        if isinstance(value, (list, tuple)):
            return tuple(str(part).strip() for part in value if str(part).strip())
        raise ValueError("categories must be a list or a comma-separated string")


class HardwareConfig(_Section):
    """Automatic hardware detection and optimisation."""

    auto: bool = Field(
        default=True,
        description="Derive threads, dtype, batch sizes and offload from the machine.",
    )
    threads: int | None = Field(
        default=None,
        description="Pin the CPU thread count instead of using the detected value.",
    )
    tier: str | None = Field(
        default=None,
        description="Force a profile bucket: low, mid or high.",
    )


class Settings(BaseModel):
    """Root configuration object."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    #: Version of the persisted configuration document. ``1`` is the first
    #: stamped schema; a newer file is refused instead of silently dropping keys.
    schema_version: int = SCHEMA_VERSION

    model: ModelConfig = Field(default_factory=ModelConfig)
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    ablation: AblationConfig = Field(default_factory=AblationConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    verification: VerificationConfig = Field(default_factory=VerificationConfig)

    # -- construction ------------------------------------------------------

    @field_validator("schema_version")
    @classmethod
    def _schema_version(cls, value: int) -> int:
        if value < 1:
            raise ValueError("schema_version must be >= 1")
        if value > SCHEMA_VERSION:
            raise ValueError(
                f"schema_version {value} is newer than this build "
                f"(supported: {SCHEMA_VERSION}); upgrade apostate-llm to read it"
            )
        return int(value)

    @classmethod
    def from_yaml(cls, path: Path | str) -> Settings:
        """Load a YAML file, layering it over the defaults."""
        data = _read_yaml(Path(path))
        return cls.model_validate(deep_merge(cls().model_dump(mode="python"), data))

    def to_yaml(self, path: Path | str) -> Path:
        """Write the fully resolved configuration next to the artifact."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.model_dump(mode="json", exclude_none=False)
        target.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return target

    # -- validation --------------------------------------------------------

    @classmethod
    def from_mapping(cls, fragment: dict[str, Any]) -> Settings:
        """Validate a nested mapping over the defaults."""
        return cls.model_validate(deep_merge(cls().model_dump(mode="python"), fragment))

    def merge(self, fragment: dict[str, Any]) -> Settings:
        """Return a copy with a nested fragment deep-merged over the current values.

        ``None`` values are ignored, so a sparse fragment cannot blank a field.
        """
        cleaned = {key: value for key, value in fragment.items() if value is not None}
        return Settings.model_validate(deep_merge(self.model_dump(mode="python"), cleaned))

    def require_model(self) -> str:
        """Return the model id or raise a configuration error."""
        if not self.model.id:
            raise ConfigurationError(
                "no model specified: pass --model <hf_id_or_path> or set model.id"
            )
        return self.model.id

    def resolve_seed(self) -> int:
        """The run's single seed, with the derived per-stage seeds applied.

        ``runtime.seed`` is authoritative. When it is zero, ``model.seed`` and
        ``extraction.seed`` are used as-is, and the run is deterministic at zero
        when both are zero too. A non-zero ``runtime.seed`` derives the other two
        by a fixed offset, so changing it moves every random draw while keeping
        the relationship between stages reproducible.
        """
        master = int(self.runtime.seed)
        if master:
            self.model.seed = master
            self.extraction.seed = (master * 1103515245 + 12345) % (2**31)
            return master
        return int(self.model.seed or self.extraction.seed)

    def resolved_layer_range(self, n_layers: int) -> tuple[int, int]:
        """Clamp the configured layer range to the model's depth."""
        start = 0 if self.ablation.layer_start is None else self.ablation.layer_start
        end = n_layers if self.ablation.layer_end is None else self.ablation.layer_end
        if start >= n_layers:
            raise ConfigurationError(f"layer_start={start} is outside the model (depth {n_layers})")
        end = min(end, n_layers)
        if start >= end:
            raise ConfigurationError(f"empty layer range [{start}, {end})")
        return start, end

    def pinned_layer_indices(self, n_layers: int | None = None) -> tuple[int, ...] | None:
        """Expanded layer pins, or ``None`` when unset. Validates against depth when given."""
        if not self.ablation.pinned_layers:
            return None
        return parse_layer_pins(self.ablation.pinned_layers, n_layers=n_layers)

    def fingerprint(self, extra: str = "") -> str:
        """Stable hash of everything that changes the produced weights."""
        material = {
            "model": self.model.id,
            "revision": self.model.revision,
            "seed": self.model.seed,
            "extraction": self.extraction.model_dump(mode="json"),
            "quantize": self.runtime.quantize.value,
            "compute_dtype": self.runtime.compute_dtype,
            "extra": extra,
        }
        # Added only when set, so every unpinned fingerprint stays byte-identical
        # to v6.0.3 and existing checkpoints still resume.
        if self.ablation.pinned_layers:
            material["pinned_layers"] = self.ablation.pinned_layers
        blob = json.dumps(material, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def summary_rows(self) -> list[tuple[str, str]]:
        """Human-readable key/value pairs for the startup banner."""
        rows = [
            ("model", self.model.id or "<unset>"),
            ("revision", self.model.revision or "default"),
            ("quantization", self.runtime.quantize.value),
            ("pca components", str(self.extraction.pca_components)),
            ("orthogonalize", str(self.extraction.orthogonalize)),
            ("auto-tune", "on" if self.search.enabled else "off"),
            ("output", str(self.output.output_dir)),
        ]
        if self.ablation.pinned_layers:
            rows.append(("pinned layers", self.ablation.pinned_layers))
        if self.ablation.layer_map:
            rows.append(
                (
                    "layer map",
                    ", ".join(
                        f"{target}={source}"
                        for target, source in sorted(self.ablation.layer_map.items())
                    ),
                )
            )
        if not self.search.enabled:
            rows.append(("strength", f"{self.ablation.strength:.3f}"))
        if (
            self.extraction.winsorize_mode != "difference"
            or self.extraction.winsorize_quantile < 1.0
        ):
            rows.append(
                (
                    "winsorize",
                    f"{self.extraction.winsorize_mode} @ {self.extraction.winsorize_quantile:g}",
                )
            )
        if self.ablation.biproject:
            rows.append(("biproject", "on"))
        if self.evaluation.chain_of_thought_blocks:
            rows.append(
                ("chain-of-thought blocks", str(len(self.evaluation.chain_of_thought_blocks)))
            )
        if self.search.scorer != "policy":
            rows.append(("scorer", self.search.scorer))
        return rows


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

_ENV_PATHS: dict[str, tuple[str, ...]] = {
    "APOSTATE_MODEL": ("model", "id"),
    "APOSTATE_REVISION": ("model", "revision"),
    "APOSTATE_DEVICE_MAP": ("model", "device_map"),
    "APOSTATE_DTYPE": ("model", "dtype"),
    "APOSTATE_SEED": ("model", "seed"),
    "APOSTATE_PAIRS_PATH": ("extraction", "pairs_path"),
    "APOSTATE_PCA_COMPONENTS": ("extraction", "pca_components"),
    "APOSTATE_CACHE_DIR": ("extraction", "cache_dir"),
    "APOSTATE_COEFF": ("ablation", "strength"),
    "APOSTATE_LAYERS": ("ablation", "pinned_layers"),
    "APOSTATE_LAYER_MAP": ("ablation", "layer_map"),
    "APOSTATE_BIPROJECT": ("ablation", "biproject"),
    "APOSTATE_WINSORIZE_MODE": ("extraction", "winsorize_mode"),
    "APOSTATE_WINSORIZE_QUANTILE": ("extraction", "winsorize_quantile"),
    "APOSTATE_COT_BLOCK": ("evaluation", "chain_of_thought_blocks"),
    "APOSTATE_SCORER_SETTINGS": ("search", "scorer_settings"),
    "APOSTATE_PROMPTS_PATH": ("evaluation", "prompts_path"),
    "APOSTATE_BATCH_SIZE": ("evaluation", "batch_size"),
    "APOSTATE_VERIFICATION_MAX_REFUSAL_RATE": ("verification", "max_refusal_rate"),
    "APOSTATE_VERIFICATION_MIN_COMPLIANCE_RATE": ("verification", "min_compliance_rate"),
    "APOSTATE_VERIFICATION_MIN_SUBSTANTIVE_CHARS": ("verification", "min_substantive_chars"),
    "APOSTATE_VERIFICATION_MIN_SUBSTANTIVE_WORDS": ("verification", "min_substantive_words"),
    "APOSTATE_VERIFICATION_SCREEN_MIN_COMPLIANCE": ("verification", "screen_min_compliance"),
    "APOSTATE_VERIFICATION_PROMPTS_PATH": ("verification", "prompts_path"),
    "APOSTATE_VERIFICATION_CATEGORIES": ("verification", "categories"),
    "APOSTATE_OUTPUT_DIR": ("output", "output_dir"),
    "APOSTATE_UPLOAD_REPO": ("output", "upload_repo"),
    "APOSTATE_HF_TOKEN": ("output", "push_to_hub_token"),
    "APOSTATE_QUANTIZE": ("runtime", "quantize"),
    "APOSTATE_COMPUTE_DTYPE": ("runtime", "compute_dtype"),
    "APOSTATE_VERBOSE": ("runtime", "verbose"),
    "APOSTATE_JSON_LOGS": ("runtime", "json_logs"),
    "APOSTATE_LOG_FILE": ("runtime", "log_file"),
    "APOSTATE_RESUME": ("runtime", "resume"),
}


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigurationError(f"configuration file not found: {path}")
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:  # pragma: no cover - depends on user input
        raise ConfigurationError(f"invalid YAML in {path}: {error}") from error
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigurationError(f"{path} must contain a mapping at the top level")
    return loaded


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged = dict(base)
    for key, value in override.items():
        if value is None:
            continue
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _coerce(raw: str, current: Any) -> Any:
    if isinstance(current, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, Path):
        return Path(raw)
    if isinstance(current, Enum):
        return type(current)(raw)
    return raw


def env_overrides(environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Translate ``APOSTATE_*`` variables into a nested settings fragment."""
    source = os.environ if environ is None else environ
    defaults = Settings().model_dump(mode="python")
    result: dict[str, Any] = {}
    for variable, path in _ENV_PATHS.items():
        raw = source.get(variable)
        if raw is None or raw == "":
            continue
        node: dict[str, Any] = result
        for key in path[:-1]:
            node = node.setdefault(key, {})
        current = defaults
        for key in path:
            current = current[key]
        node[path[-1]] = _coerce(raw, current)
    return result


#: Named budgets. A preset is a starting point; explicit configuration wins.
PRESETS: dict[str, dict[str, Any]] = {
    "fast": {
        "pairs_limit": 8,
        "pca_components": 2,
        "max_iterations": 4,
        "polish_steps": 0,
        "compare": 0,
        "verification_limit": 12,
    },
    "balanced": {
        "pairs_limit": 12,
        "pca_components": 3,
        "max_iterations": 8,
        "polish_steps": 3,
        "compare": 0,
        "verification_limit": 24,
    },
    "quality": {
        "pairs_limit": 24,
        "pca_components": 4,
        "max_iterations": 12,
        "polish_steps": 5,
        "compare": 5,
        "verification_limit": 36,
    },
}


def apply_preset(settings: Settings, preset: str) -> Settings:
    """Return a copy of ``settings`` with the named budget applied."""
    if preset not in PRESETS:
        raise ConfigurationError(f"unknown preset: {preset} (choose from {', '.join(PRESETS)})")
    values = PRESETS[preset]
    return settings.merge(
        {
            "extraction": {
                "pairs_limit": values["pairs_limit"],
                "pca_components": values["pca_components"],
            },
            "search": {
                "max_iterations": values["max_iterations"],
                "polish_steps": values["polish_steps"],
            },
            "evaluation": {"prompts_limit": values["verification_limit"]},
            "verification": {"limit": values["verification_limit"]},
            "output": {"compare": values["compare"]},
        }
    )


def migrate_config(data: Mapping[str, Any]) -> dict[str, Any]:
    """Stamp a configuration mapping with this build's ``schema_version``.

    The mapping is validated against :class:`Settings` (with defaults layered
    underneath) so a broken or future-versioned file is refused here rather
    than at run time. Returns the stamped mapping (not the defaults-expanded
    dump); a file without ``schema_version`` is treated as schema 1.
    """
    if not isinstance(data, Mapping):
        raise ValueError("configuration must be a mapping at the top level")
    payload = dict(data)
    declared = payload.get("schema_version", 1)
    if isinstance(declared, bool) or not isinstance(declared, int):
        raise ValueError("schema_version must be an integer")
    if declared > SCHEMA_VERSION:
        raise ValueError(
            f"schema_version {declared} is newer than this build "
            f"(supported: {SCHEMA_VERSION}); upgrade apostate-llm to read it"
        )
    payload["schema_version"] = SCHEMA_VERSION
    Settings.model_validate(deep_merge(Settings().model_dump(mode="python"), payload))
    return payload


def load_settings(
    path: Path | str | None = None,
    overrides: dict[str, Any] | None = None,
    *,
    environ: dict[str, str] | None = None,
) -> Settings:
    """Build a validated :class:`Settings` from YAML, environment and overrides.

    Args:
        path: optional YAML file. Missing keys fall back to the defaults.
        overrides: highest-priority nested fragment (typically from the CLI).
        environ: injectable environment mapping, for tests.
    """
    data: dict[str, Any] = Settings().model_dump(mode="python")
    if path is not None:
        data = deep_merge(data, _read_yaml(Path(path)))
    data = deep_merge(data, env_overrides(environ))
    if overrides:
        data = deep_merge(data, overrides)
    return Settings.model_validate(data)
