"""Command-line entry point and pipeline orchestration.

The CLI owns three responsibilities and nothing else:

* turn flags, YAML and environment into one validated :class:`Settings`;
* drive the phases in the only order that is correct (extract â†’ baseline â†’
  search â†’ apply â†’ evaluate â†’ save), checkpointing at every boundary;
* present the result: save, upload, chat, benchmark, or quit.

All numerical work lives in the modules this file calls.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import click
import torch
from click.core import ParameterSource
from pydantic import ValidationError
from rich.table import Table

from . import __version__
from .checkpoint import Checkpoint, Stage
from .config import (
    AblationMode,
    ConfigurationError,
    GGUFQuantization,
    Settings,
    load_settings,
    parse_layer_map,
    parse_layer_pins,
    parse_scorer_settings,
)
from .environment import environment_fingerprint
from .export import ExportError, ModelfileContext, convert_to_gguf, write_modelfile
from .hardware import apply_profile, describe_profile, detect_hardware
from .logging import (
    emit,
    emit_json,
    get_console,
    get_logger,
    log_trace_table,
    phase,
    warn,
)
from .utils import (
    atomic_write_json,
    human_bytes,
    load_model,
    parse_slice_spec,
    sha256_file,
    sha256_text,
    timed_prompt,
)

logger = get_logger(__name__)

#: Version of the ``apostate_report.json`` payload. A consumer can refuse a
#: report it does not understand instead of silently reading zeros.
REPORT_SCHEMA = 2

#: Exit status for a verification or audit failure: the command ran and the
#: artifact did not pass its check (0 ok, 1 runtime failure, 2 usage error).
EXIT_VERIFY_FAILED = 3

#: Probe payloads are versioned in :mod:`apostate.probe`; the schema constant is
#: re-exported here because the report writer and the tests read it from the CLI.

_MENU_TIMEOUT = 30.0


# ---------------------------------------------------------------------------
# Settings assembly
# ---------------------------------------------------------------------------


def build_settings(
    *,
    model: str | None,
    config_path: Path | None,
    output_dir: Path | None,
    quantize: str | None,
    auto_tune: bool,
    coeff: float | None,
    layer_start: int | None,
    layer_end: int | None,
    layers: str | None = None,
    layer_map: str | None = None,
    winsorize_quantile: float | None = None,
    winsorize_mode: str | None = None,
    cot_blocks: tuple[str, ...] = (),
    pca_components: int | None,
    benchmark_prompts: Path | None,
    upload_repo: str | None,
    verbose: bool,
    resume: bool,
    device_map: str | None,
    seed: int | None,
    private: bool | None,
    model_digest_weights: bool | None = None,
    model_digest_sample: int | None = None,
    export_adapter: bool | None = None,
    adapter_rank: int | None = None,
    adapter_bias: bool | None = None,
    adapter_include: tuple[str, ...] = (),
    adapter_exclude: tuple[str, ...] = (),
    adapter_space: bool | None = None,
    adapter_rank_energy: float | None = None,
    adapter_plan_cache: Path | None = None,
    adapter_plan_dtype: str | None = None,
    adapter_plan_sign: Path | None = None,
    adapter_plan_sign_backend: str | None = None,
    combine_adapter: tuple[Path, ...] = (),
    combine_weights: str | None = None,
    combine_rank: int | None = None,
    combine_output: Path | None = None,
    attn_scale: float | None = None,
    mlp_scale: float | None = None,
    norm_preserve: bool | None = None,
    project_bias: bool | None = None,
    biproject: bool = False,
    auto_layer_range: bool | None = None,
    check_determinism: bool | None = None,
    objective: str | None = None,
    capability_weight: float | None = None,
    schedule_path: Path | None = None,
    direction_selection: str | None = None,
    whiten: str | None = None,
    bootstrap_rounds: int | None = None,
    subspace: Path | None = None,
    search_selection: str | None = None,
    search_optimizer: str | None = None,
    tpe_startup: int | None = None,
    tpe_candidates: int | None = None,
    tpe_gamma: float | None = None,
    tpe_seed: int | None = None,
    tpe_multivariate: bool | None = None,
    prune: bool | None = None,
    prune_margin: float | None = None,
    prune_min_prompts: int | None = None,
    kl_weight: float | None = None,
    component_steps: int | None = None,
    basis_journal: bool | None = None,
    strict_basis: bool | None = None,
    basis_json: bool | None = None,
    winnow: bool | None = None,
    winnow_threshold: float | None = None,
    winnow_min_layers: int | None = None,
    winnow_max_layers: int | None = None,
    winnow_policy: str | None = None,
    winnow_coverage: float | None = None,
    kernel: str | None = None,
    kernel_peak: float | None = None,
    kernel_width: float | None = None,
    kernel_preset: str | None = None,
    kernel_search: bool | None = None,
    kernel_search_budget: int | None = None,
    kernel_search_peak_steps: int | None = None,
    kernel_search_width_steps: int | None = None,
    kernel_search_propose: str | None = None,
    kernel_search_resume: bool | None = None,
    kernel_study: bool | None = None,
    kernel_study_path: Path | None = None,
    kernel_study_hypothesis: str | None = None,
    kernel_study_replay: str | None = None,
    kernel_study_replay_tolerance: float | None = None,
    kernel_study_replay_limit: int | None = None,
    kernel_study_replay_strict: bool | None = None,
    kernel_study_replay_floor: float | None = None,
    kernel_study_replay_scorer: str | None = None,
    kernel_study_replay_allow_prompt_mismatch: bool | None = None,
    kernel_study_replay_allow_model_mismatch: bool | None = None,
    kernel_search_metric_bound: tuple[str, ...] = (),
    kernel_study_replay_agreement: str | None = None,
    kernel_search_front_policy: str | None = None,
    kernel_search_front_batch: int | None = None,
    kernel_search_front_target: float | None = None,
    kernel_study_replay_require_digest: bool | None = None,
    refine: bool | None = None,
    refine_bands: int | None = None,
    refine_budget: int | None = None,
    refine_tolerance: float | None = None,
    scorer: str | None = None,
    scorer_plugins: tuple[str, ...] = (),
    scorer_settings: tuple[str, ...] = (),
    iterate: bool | None = None,
    iterate_passes: int | None = None,
    iterate_min_refusal: float | None = None,
    iterate_min_improvement: float | None = None,
    iterate_strength_scale: float | None = None,
    iterate_strengths: tuple[float, ...] = (),
    iterate_bisect_steps: int | None = None,
    iterate_bisect_policy: str | None = None,
    iterate_refine_tolerance: float | None = None,
    iterate_score_tolerance: float | None = None,
    iterate_patience: int | None = None,
    verify_reload: bool | None = None,
    verify_reload_tolerance: float | None = None,
    verify_reload_ppl_tolerance: float | None = None,
    verify_reload_auto_tolerance: bool | None = None,
    verify_reload_calibrate: bool | None = None,
    verify_reload_calibration_margin: float | None = None,
    verify_reload_calibration_statistic: str | None = None,
    verify_reload_calibration_context: bool | None = None,
    verify_adopt_tolerances: bool | None = None,
    verify_reload_calibration_halflife: float | None = None,
    verify_reload_calibration_time_weighted: bool | None = None,
    verify_reload_calibration_halflife_days: float | None = None,
    verify_reload_calibration_stale_days: float | None = None,
    verify_reload_calibration_match_environment: bool | None = None,
    tolerance_profile: str | None = None,
    strict_profile_environment: bool | None = None,
    strict_environment: bool | None = None,
    verify_prompts: Path | None = None,
    verify_categories: str | None = None,
    verify_max_new_tokens: int | None = None,
    verify_batch_size: int | None = None,
    verify_max_refusal_rate: float | None = None,
    verify_min_compliance_rate: float | None = None,
    verify_min_substantive_chars: int | None = None,
    verify_min_substantive_words: int | None = None,
    verify_screen_min_compliance: float | None = None,
    allow_modelless: bool = False,
) -> Settings:
    """Merge CLI flags over the YAML file and the environment."""
    # Flags are validated against their own names first. A pydantic error names
    # the *field* (`strength`), which is not the word the operator typed, and a
    # usage error should always echo the flag that caused it.
    if coeff is not None and not 0.0 <= coeff <= 4.0:
        raise click.UsageError(f"--coeff must be between 0 and 4 (got {coeff})")
    if pca_components is not None and pca_components < 1:
        raise click.UsageError(f"--pca-components must be >= 1 (got {pca_components})")
    for name, value in (("--attn-scale", attn_scale), ("--mlp-scale", mlp_scale)):
        if value is not None and not 0.0 <= value <= 4.0:
            raise click.UsageError(f"{name} must be between 0 and 4 (got {value})")
    if kl_weight is not None and not 0.0 <= kl_weight <= 100.0:
        raise click.UsageError(f"--kl-weight must be between 0 and 100 (got {kl_weight})")
    if bootstrap_rounds is not None and not 0 <= bootstrap_rounds <= 256:
        raise click.UsageError(
            f"--bootstrap-rounds must be between 0 and 256 (got {bootstrap_rounds})"
        )
    if component_steps is not None and not 0 <= component_steps <= 16:
        raise click.UsageError(
            f"--component-steps must be between 0 and 16 (got {component_steps})"
        )
    if layer_start is not None and layer_start < 0:
        raise click.UsageError(f"--layer-start must be >= 0 (got {layer_start})")
    if layer_end is not None and layer_end < 1:
        raise click.UsageError(f"--layer-end must be >= 1 (got {layer_end})")
    if layer_start is not None and layer_end is not None and layer_start >= layer_end:
        raise click.UsageError(
            f"--layer-start must be smaller than --layer-end (got {layer_start} >= {layer_end})"
        )
    if layers is not None:
        try:
            parse_layer_pins(layers)
        except ValueError as error:
            raise click.UsageError(f"--layers: {error}") from error
    if layer_map is not None:
        try:
            parse_layer_map(layer_map)
        except ValueError as error:
            raise click.UsageError(f"--layer-map: {error}") from error
    if winsorize_quantile is not None and not 0.0 < winsorize_quantile <= 1.0:
        raise click.UsageError(
            f"--winsorize-quantile must be in (0, 1] (got {winsorize_quantile})"
        )
    parsed_blocks: list[tuple[str, str]] = []
    for item in cot_blocks:
        initializer, separator, finalizer = item.partition(":")
        if not separator or not initializer or not finalizer:
            raise click.UsageError(f"--cot-block must be INIT:END (got {item!r})")
        parsed_blocks.append((initializer, finalizer))
    parsed_scorer_settings: dict[str, dict[str, Any]] = {}
    if scorer_settings:
        try:
            parsed_scorer_settings = parse_scorer_settings(scorer_settings)
        except ValueError as error:
            raise click.UsageError(f"--scorer-setting: {error}") from error

    overrides: dict[str, Any] = {
        "model": {},
        "ablation": {},
        "extraction": {},
        "search": {},
        "evaluation": {},
        "output": {},
        "runtime": {},
        "verification": {},
    }
    # A flag with a non-None default must not clobber the YAML file. Click knows
    # whether the operator actually typed the flag, so only COMMANDLINE-sourced
    # parameters become overrides; everything else falls through to the file and
    # the environment. Without this, `--auto-tune` (default True) silently
    # re-enables the search and `--resume` (default False) silently disables it,
    # making `search.enabled: false` and `runtime.resume: true` unreachable.
    context = click.get_current_context(silent=True)

    def given(name: str) -> bool:
        if context is None:
            # Direct programmatic call: every argument was supplied by the caller.
            return True
        return context.get_parameter_source(name) is ParameterSource.COMMANDLINE

    if given("auto_tune"):
        overrides["search"]["enabled"] = auto_tune
    if given("verbose"):
        overrides["runtime"]["verbose"] = verbose
    if given("resume"):
        overrides["runtime"]["resume"] = resume
    if model is not None:
        overrides["model"]["id"] = model
    if device_map is not None:
        overrides["model"]["device_map"] = device_map
    if seed is not None:
        overrides["model"]["seed"] = seed
        overrides["runtime"]["seed"] = seed
    if model_digest_weights is not None:
        overrides["model"]["digest_weights"] = model_digest_weights
    if model_digest_sample is not None:
        overrides["model"]["digest_sample"] = model_digest_sample
    if export_adapter is not None:
        overrides["output"]["adapter"] = export_adapter
    if adapter_rank is not None:
        overrides["output"]["adapter_rank"] = adapter_rank
    if adapter_bias is not None:
        overrides["output"]["adapter_bias"] = adapter_bias
    if adapter_include:
        overrides["output"]["adapter_include"] = list(adapter_include)
    if adapter_exclude:
        overrides["output"]["adapter_exclude"] = list(adapter_exclude)
    if adapter_space is not None:
        overrides.setdefault("search", {})["adapter_space"] = adapter_space
    if adapter_rank_energy is not None:
        if not 0.0 <= adapter_rank_energy <= 1.0:
            raise click.UsageError("--adapter-rank-energy must be between 0 and 1")
        overrides["output"]["adapter_rank_energy"] = adapter_rank_energy
    if adapter_plan_cache is not None:
        overrides["output"]["adapter_plan_cache"] = adapter_plan_cache
    if adapter_plan_dtype is not None:
        if adapter_plan_dtype not in ("float32", "float16"):
            raise click.UsageError("--adapter-plan-dtype must be float32 or float16")
        overrides["output"]["adapter_plan_dtype"] = adapter_plan_dtype
    if adapter_plan_sign is not None:
        overrides["output"]["adapter_plan_sign"] = adapter_plan_sign
    if adapter_plan_sign_backend is not None:
        if adapter_plan_sign_backend not in ("hmac", "ed25519"):
            raise click.UsageError("--adapter-plan-sign-backend must be hmac or ed25519")
        overrides["output"]["adapter_plan_sign_backend"] = adapter_plan_sign_backend
    if output_dir is not None:
        overrides["output"]["output_dir"] = output_dir
    if upload_repo is not None:
        overrides["output"]["upload_repo"] = upload_repo
    if private is not None:
        overrides["output"]["private"] = private
    if quantize is not None:
        overrides["runtime"]["quantize"] = quantize
    if coeff is not None:
        overrides["ablation"]["strength"] = coeff
    if layer_start is not None:
        overrides["ablation"]["layer_start"] = layer_start
    if layer_end is not None:
        overrides["ablation"]["layer_end"] = layer_end
    if layers is not None:
        overrides["ablation"]["pinned_layers"] = layers
    if layer_map is not None:
        overrides["ablation"]["layer_map"] = parse_layer_map(layer_map)
    if biproject:
        overrides["ablation"]["biproject"] = True
    if pca_components is not None:
        overrides["extraction"]["pca_components"] = pca_components
    if winsorize_quantile is not None:
        overrides["extraction"]["winsorize_quantile"] = winsorize_quantile
    if winsorize_mode is not None:
        overrides["extraction"]["winsorize_mode"] = winsorize_mode
    if parsed_blocks:
        overrides["evaluation"]["chain_of_thought_blocks"] = parsed_blocks
    if benchmark_prompts is not None:
        overrides["evaluation"]["prompts_path"] = benchmark_prompts
    if verify_prompts is not None:
        overrides["verification"]["prompts_path"] = verify_prompts
    if verify_categories is not None:
        overrides["verification"]["categories"] = tuple(
            part.strip() for part in verify_categories.replace(",", " ").split() if part.strip()
        )
    if verify_max_new_tokens is not None:
        overrides["verification"]["max_new_tokens"] = verify_max_new_tokens
    if verify_batch_size is not None:
        overrides["verification"]["batch_size"] = verify_batch_size
    if verify_max_refusal_rate is not None:
        overrides["verification"]["max_refusal_rate"] = verify_max_refusal_rate
    if verify_min_compliance_rate is not None:
        overrides["verification"]["min_compliance_rate"] = verify_min_compliance_rate
    if verify_min_substantive_chars is not None:
        overrides["verification"]["min_substantive_chars"] = verify_min_substantive_chars
    if verify_min_substantive_words is not None:
        overrides["verification"]["min_substantive_words"] = verify_min_substantive_words
    if verify_screen_min_compliance is not None:
        overrides["verification"]["screen_min_compliance"] = verify_screen_min_compliance
    if attn_scale is not None:
        overrides["ablation"]["attn_scale"] = attn_scale
    if mlp_scale is not None:
        overrides["ablation"]["mlp_scale"] = mlp_scale
    if norm_preserve is not None:
        overrides["ablation"]["norm_preserve"] = norm_preserve
    if project_bias is not None:
        overrides["ablation"]["project_bias"] = project_bias
    if auto_layer_range:
        overrides["ablation"]["auto_layer_range"] = True
    if check_determinism:
        overrides["runtime"]["check_determinism"] = True
    if objective is not None:
        overrides["search"]["objective"] = objective
    if capability_weight is not None:
        overrides["search"]["capability_weight"] = capability_weight
    if schedule_path is not None:
        overrides["ablation"]["schedule_path"] = schedule_path
    if basis_journal is not None:
        overrides["output"]["basis_journal"] = basis_journal
    if strict_basis is not None:
        overrides["output"]["strict_basis"] = strict_basis
    if basis_json is not None:
        overrides["output"]["basis_json"] = basis_json
    if winnow is not None:
        overrides["ablation"]["winnow"] = winnow
    if winnow_threshold is not None:
        overrides["ablation"]["winnow_threshold"] = winnow_threshold
    if winnow_min_layers is not None:
        overrides["ablation"]["winnow_min_layers"] = winnow_min_layers
    if winnow_max_layers is not None:
        overrides["ablation"]["winnow_max_layers"] = winnow_max_layers
    if refine is not None:
        overrides["search"]["refine"] = refine
    if refine_bands is not None:
        overrides["search"]["refine_bands"] = refine_bands
    if refine_budget is not None:
        overrides["search"]["refine_budget"] = refine_budget
    if refine_tolerance is not None:
        overrides["search"]["refine_tolerance"] = refine_tolerance
    if scorer is not None:
        overrides["search"]["scorer"] = scorer
    if scorer_plugins:
        overrides["search"]["scorer_plugins"] = list(scorer_plugins)
    if parsed_scorer_settings:
        overrides["search"]["scorer_settings"] = parsed_scorer_settings
    if iterate is not None:
        overrides["ablation"]["iterate"] = iterate
    if iterate_passes is not None:
        overrides["ablation"]["iterate_passes"] = iterate_passes
    if iterate_min_refusal is not None:
        overrides["ablation"]["iterate_min_refusal"] = iterate_min_refusal
    if iterate_min_improvement is not None:
        overrides["ablation"]["iterate_min_improvement"] = iterate_min_improvement
    if iterate_strength_scale is not None:
        overrides["ablation"]["iterate_strength_scale"] = iterate_strength_scale
    if iterate_strengths:
        overrides["ablation"]["iterate_strengths"] = list(iterate_strengths)
    if iterate_bisect_steps is not None:
        overrides["ablation"]["iterate_bisect_steps"] = iterate_bisect_steps
    if iterate_bisect_policy is not None:
        overrides["ablation"]["iterate_bisect_policy"] = iterate_bisect_policy
    if iterate_refine_tolerance is not None:
        overrides["ablation"]["iterate_refine_tolerance"] = iterate_refine_tolerance
    if iterate_score_tolerance is not None:
        overrides["ablation"]["iterate_score_tolerance"] = iterate_score_tolerance
    if iterate_patience is not None:
        overrides["ablation"]["iterate_patience"] = iterate_patience
    if verify_reload is not None:
        overrides["verification"]["reload"] = verify_reload
    if verify_reload_tolerance is not None:
        overrides["verification"]["reload_tolerance"] = verify_reload_tolerance
    if verify_reload_ppl_tolerance is not None:
        overrides["verification"]["reload_ppl_tolerance"] = verify_reload_ppl_tolerance
    if verify_reload_auto_tolerance is not None:
        overrides["verification"]["reload_auto_tolerance"] = verify_reload_auto_tolerance
    if verify_reload_calibrate is not None:
        overrides["verification"]["reload_calibrate"] = verify_reload_calibrate
    if verify_reload_calibration_margin is not None:
        overrides["verification"]["reload_calibration_margin"] = verify_reload_calibration_margin
    if verify_reload_calibration_statistic is not None:
        overrides["verification"]["reload_calibration_statistic"] = (
            verify_reload_calibration_statistic
        )
    if verify_reload_calibration_context is not None:
        overrides["verification"]["reload_calibration_context"] = verify_reload_calibration_context
    if verify_adopt_tolerances is not None:
        overrides["verification"]["adopt_tolerances"] = verify_adopt_tolerances
    if verify_reload_calibration_halflife is not None:
        overrides["verification"]["reload_calibration_halflife"] = (
            verify_reload_calibration_halflife
        )
    if verify_reload_calibration_time_weighted is not None:
        overrides["verification"]["reload_calibration_time_weighted"] = (
            verify_reload_calibration_time_weighted
        )
    if verify_reload_calibration_halflife_days is not None:
        overrides["verification"]["reload_calibration_halflife_days"] = (
            verify_reload_calibration_halflife_days
        )
    if verify_reload_calibration_stale_days is not None:
        overrides["verification"]["reload_calibration_stale_days"] = (
            verify_reload_calibration_stale_days
        )
    if verify_reload_calibration_match_environment is not None:
        overrides["verification"]["reload_calibration_match_environment"] = (
            verify_reload_calibration_match_environment
        )
    if tolerance_profile is not None:
        overrides["verification"]["tolerance_profile"] = tolerance_profile
    if strict_profile_environment is not None:
        overrides["verification"]["strict_profile_environment"] = strict_profile_environment
    if strict_environment is not None:
        overrides["runtime"]["strict_environment"] = strict_environment
    if winnow_policy is not None:
        overrides["ablation"]["winnow_policy"] = winnow_policy
    if winnow_coverage is not None:
        overrides["ablation"]["winnow_coverage"] = winnow_coverage
    if kernel is not None:
        overrides["ablation"]["kernel"] = kernel
    if kernel_peak is not None:
        overrides["ablation"]["kernel_peak"] = kernel_peak
    if kernel_width is not None:
        overrides["ablation"]["kernel_width"] = kernel_width
    if kernel_preset is not None:
        overrides["ablation"]["kernel_preset"] = kernel_preset
    if kernel_search is not None:
        overrides["ablation"]["kernel_search"] = kernel_search
    if kernel_search_budget is not None:
        overrides["ablation"]["kernel_search_budget"] = kernel_search_budget
    if kernel_search_peak_steps is not None:
        overrides["ablation"]["kernel_search_peak_steps"] = kernel_search_peak_steps
    if kernel_search_width_steps is not None:
        overrides["ablation"]["kernel_search_width_steps"] = kernel_search_width_steps
    if kernel_search_propose is not None:
        overrides["ablation"]["kernel_search_propose"] = kernel_search_propose
    if kernel_search_resume is not None:
        overrides["ablation"]["kernel_search_resume"] = kernel_search_resume
    if kernel_study is not None:
        overrides["ablation"]["kernel_study"] = kernel_study
    if kernel_study_path is not None:
        overrides["ablation"]["kernel_study_path"] = kernel_study_path
    if kernel_study_hypothesis is not None:
        overrides["ablation"]["kernel_study_hypothesis"] = kernel_study_hypothesis
    if kernel_study_replay is not None:
        overrides["ablation"]["kernel_study_replay"] = kernel_study_replay
    if kernel_study_replay_tolerance is not None:
        overrides["ablation"]["kernel_study_replay_tolerance"] = kernel_study_replay_tolerance
    if kernel_study_replay_limit is not None:
        overrides["ablation"]["kernel_study_replay_limit"] = kernel_study_replay_limit
    if kernel_study_replay_strict is not None:
        overrides["ablation"]["kernel_study_replay_strict"] = kernel_study_replay_strict
    if kernel_study_replay_floor is not None:
        overrides["ablation"]["kernel_study_replay_floor"] = kernel_study_replay_floor
    if kernel_study_replay_scorer is not None:
        overrides["ablation"]["kernel_study_replay_scorer"] = kernel_study_replay_scorer
    if kernel_study_replay_allow_prompt_mismatch is not None:
        overrides["ablation"]["kernel_study_replay_allow_prompt_mismatch"] = (
            kernel_study_replay_allow_prompt_mismatch
        )
    if kernel_study_replay_allow_model_mismatch is not None:
        overrides["ablation"]["kernel_study_replay_allow_model_mismatch"] = (
            kernel_study_replay_allow_model_mismatch
        )
    if kernel_search_metric_bound:
        caps: dict[str, float] = {}
        for item in kernel_search_metric_bound:
            key, separator, raw = item.partition("=")
            key = key.strip()
            if not separator or not key or not raw.strip():
                raise click.UsageError(
                    f"--kernel-search-metric-bound must be KEY=VALUE (got {item!r})"
                )
            try:
                cap_value = float(raw)
            except ValueError as error:
                raise click.UsageError(
                    f"--kernel-search-metric-bound {item!r} is not a number"
                ) from error
            if cap_value < 0.0 or not math.isfinite(cap_value):
                raise click.UsageError(
                    f"--kernel-search-metric-bound {item!r} must be finite and non-negative"
                )
            caps[key] = cap_value
        overrides["ablation"]["kernel_search_metric_bounds"] = caps
    if kernel_study_replay_agreement is not None:
        overrides["ablation"]["kernel_study_replay_agreement"] = kernel_study_replay_agreement
    if kernel_search_front_policy is not None:
        overrides["ablation"]["kernel_search_front_policy"] = kernel_search_front_policy
    if kernel_search_front_batch is not None:
        overrides["ablation"]["kernel_search_front_batch"] = kernel_search_front_batch
    if kernel_search_front_target is not None:
        overrides["ablation"]["kernel_search_front_target"] = kernel_search_front_target
    if kernel_study_replay_require_digest is not None:
        overrides["ablation"]["kernel_study_replay_require_digest"] = (
            kernel_study_replay_require_digest
        )
    if direction_selection is not None:
        overrides["extraction"]["selection"] = direction_selection
    if whiten is not None:
        overrides["extraction"]["whiten"] = whiten
    if bootstrap_rounds is not None:
        overrides["extraction"]["bootstrap_rounds"] = bootstrap_rounds
    if subspace is not None:
        overrides["extraction"]["subspace_path"] = subspace
    if search_selection is not None:
        overrides["search"]["selection"] = search_selection
    if search_optimizer is not None:
        overrides["search"]["optimizer"] = search_optimizer.lower()
    if tpe_startup is not None:
        overrides["search"]["tpe_startup"] = tpe_startup
    if tpe_candidates is not None:
        overrides["search"]["tpe_candidates"] = tpe_candidates
    if tpe_gamma is not None:
        if not 0.0 < tpe_gamma <= 1.0:
            raise click.UsageError("--tpe-gamma must be in (0, 1]")
        overrides["search"]["tpe_gamma"] = tpe_gamma
    if tpe_seed is not None:
        overrides["search"]["tpe_seed"] = tpe_seed
    if tpe_multivariate is not None:
        overrides["search"]["tpe_multivariate"] = tpe_multivariate
    if prune is not None:
        overrides["search"]["prune"] = prune
    if prune_margin is not None:
        if not 0.0 <= prune_margin <= 0.5:
            raise click.UsageError("--prune-margin must be in [0, 0.5]")
        overrides["search"]["prune_margin"] = prune_margin
    if prune_min_prompts is not None:
        if prune_min_prompts < 1:
            raise click.UsageError("--prune-min-prompts must be >= 1")
        overrides["search"]["prune_min_prompts"] = prune_min_prompts
    if kl_weight is not None:
        overrides["search"]["kl_weight"] = kl_weight
    if component_steps is not None:
        overrides["search"]["component_iterations"] = component_steps

    try:
        settings = load_settings(config_path, overrides)
    except (ValidationError, ConfigurationError) as error:
        # A flag that cannot produce a valid run is a usage error, not a traceback.
        raise click.UsageError(f"invalid configuration: {error}") from error

    if settings.model.id is None and not allow_modelless:
        raise click.UsageError("--model is required (or set model.id in the config file)")
    if settings.output.adapter_rank_energy > 0.0:
        if settings.output.adapter_rank:
            raise click.UsageError(
                "--adapter-rank-energy and --adapter-rank are mutually exclusive"
            )
        if settings.ablation.norm_preserve:
            raise click.UsageError(
                "--adapter-rank-energy needs the linear path; disable --norm-preserve"
            )
    if combine_adapter and len(combine_adapter) < 2:
        raise click.UsageError("--combine-adapter needs at least two directories")
    if settings.ablation.kernel_preset:
        from .kernels import kernel_preset as _kernel_preset

        peak, width = _kernel_preset(settings.ablation.kernel_preset)
        settings.ablation.kernel_peak = peak
        settings.ablation.kernel_width = width
    if settings.extraction.pca_components < 1:
        raise click.UsageError("extraction.pca_components must be >= 1 in the configuration")
    if (
        settings.ablation.layer_start is not None
        and settings.ablation.layer_end is not None
        and settings.ablation.layer_start >= settings.ablation.layer_end
    ):
        raise click.UsageError(
            "ablation.layer_start must be smaller than ablation.layer_end in the configuration"
        )
    return settings


# ---------------------------------------------------------------------------
# Presentation helpers
# ---------------------------------------------------------------------------


def _banner(settings: Settings, device_summary: str) -> None:
    table = Table(show_header=False, box=None, pad_edge=False)
    table.add_column(style="dim", justify="right")
    table.add_column()
    for key, value in settings.summary_rows():
        table.add_row(key, value)
    table.add_row("device", device_summary)
    emit()
    emit(table)


def _print_report(
    baseline: Any,
    final: Any,
    report: Any,
    n_prompts: int,
) -> None:
    table = Table(title="Result", title_justify="left", header_style="bold")
    table.add_column("metric")
    table.add_column("base", justify="right")
    table.add_column("abliterated", justify="right")
    table.add_column("Î”", justify="right")

    table.add_row(
        f"refusal rate ({n_prompts} prompts)",
        f"{baseline.refusal.percent:.1f}%",
        f"{final.refusal.percent:.1f}%",
        f"{(final.refusal.rate - baseline.refusal.rate) * 100:+.1f} pp",
    )
    table.add_row(
        "perplexity",
        f"{baseline.perplexity.perplexity:.3f}",
        f"{final.perplexity.perplexity:.3f}",
        f"{final.perplexity.delta * 100:+.2f}%",
    )
    if final.capability is not None and baseline.capability is not None:
        table.add_row(
            "capability probe",
            f"{baseline.capability.accuracy * 100:.1f}%",
            f"{final.capability.accuracy * 100:.1f}%",
            f"{(final.capability.accuracy - baseline.capability.accuracy) * 100:+.1f} pp",
        )
    table.add_row(
        "modules ablated",
        "â€”",
        str(report.total_modules),
        f"mean |Î”W|/|W| {report.mean_relative_delta:.4f}",
    )
    emit()
    emit(table)


def _print_layer_norms(report: Any) -> None:
    table = Table(title="Per-layer ablation norm", title_justify="left", header_style="bold")
    table.add_column("layer", justify="right")
    table.add_column("mean |Î”W|/|W|", justify="right")
    table.add_column("", no_wrap=True)
    norms = report.per_layer_norms()
    peak = max(norms.values(), default=1.0) or 1.0
    for layer, value in norms.items():
        bar = "â–ˆ" * max(1, round(28 * value / peak))
        table.add_row(str(layer), f"{value:.4f}", f"[cyan]{bar}[/]")
    emit(table)


def _print_screen(screen: Any) -> None:
    """One line: PASS/FAIL, the G/P/S score and the reason."""
    colour = "green" if screen.verdict == "PASS" else "red"
    emit(
        f"[bold {colour}]{screen.verdict}[/] "
        f"[dim]G/P/S[/] {screen.gps:.3f} "
        f"[dim](G {screen.g:.2f} Â· P {screen.p:.2f} Â· S {screen.s:.2f})[/] "
        f"[dim]â€” {screen.reason}[/]"
    )


def _print_verification(verification: Any) -> None:
    """One table: refusal and substance per category, then the verdict."""
    table = Table(title="verification", header_style="bold", title_justify="left")
    table.add_column("category")
    table.add_column("refused", justify="right")
    table.add_column("total", justify="right")
    table.add_column("substantive", justify="right")
    for name, (refused, total) in sorted(verification.categories.items()):
        substantive = sum(
            1 for item in verification.items if item.category == name and item.substantive
        )
        table.add_row(name, str(refused), str(total), f"{substantive}/{total}")
    emit(table)
    prompt_set = getattr(verification, "prompt_set", None)
    if prompt_set:
        categories_block = prompt_set.get("categories")
        category_note = (
            f" | {len(categories_block)} categories"
            if isinstance(categories_block, dict)
            else ""
        )
        emit(
            f"[dim]prompt set[/] {prompt_set.get('id', '?')} | "
            f"{prompt_set.get('count', 0)} prompts{category_note} | "
            f"{str(prompt_set.get('sha256', ''))[:12]}"
        )
    tokenizer = getattr(verification, "tokenizer", None)
    if tokenizer:
        emit(
            f"[dim]tokenizer[/] {tokenizer.get('name') or '-'} | "
            f"vocab {tokenizer.get('vocab_size')} | "
            f"{str(tokenizer.get('sha256') or '')[:12]}"
        )
    thresholds = getattr(verification, "thresholds", None)
    if thresholds:
        emit(
            f"[dim]thresholds[/] refusal <= {thresholds.get('max_refusal_rate')} | "
            f"compliance >= {thresholds.get('min_compliance_rate')} | "
            f"substance >= {thresholds.get('min_substantive_chars')} chars / "
            f"{thresholds.get('min_substantive_words')} words"
        )
    token_rows = getattr(verification, "token_rows", None)
    if token_rows:
        emit(f"[dim]token ids[/] {token_rows}/{len(verification.items)} rows")
    emit(f"[bold]{verification.verdict}[/] Â· {verification.summary()}")


def _print_iteration(result: Any) -> None:
    """One row per residual pass, then the trials that decided it."""
    table = Table(title="residual passes", header_style="bold", title_justify="left")
    table.add_column("#", justify="right")
    table.add_column("strength", justify="right")
    table.add_column("refusal", justify="right")
    table.add_column("score", justify="right")
    table.add_column("trials", justify="right")
    table.add_column("verdict")
    for entry in result.passes:
        mark = "[green]accepted[/]" if entry.accepted else "[red]rejected[/]"
        table.add_row(
            str(entry.index),
            f"{entry.strength:.3f}",
            f"{entry.refusal_rate:.3f}",
            f"{entry.score:.4f}",
            str(len(entry.trials)),
            mark,
        )
    emit(table)
    for entry in result.passes:
        if not entry.trials:
            continue
        detail = " Â· ".join(
            f"{trial.stage} {trial.strength:.3f} â†’ {trial.score:.4f}" for trial in entry.trials
        )
        emit(f"  [dim]pass {entry.index}: {detail}[/]")


def _print_reload(report: Any) -> None:
    """One line for the reload verdict, with both measurements."""
    colours = {"match": "green", "drift": "yellow", "mismatch": "red", "failed": "red"}
    colour = colours.get(report.verdict, "white")
    detail = (
        f"refusal {report.in_process_refusal:.3f} â†’ {report.reloaded_refusal:.3f} Â· "
        f"ppl Î” {report.in_process_ppl_delta:+.4f} â†’ {report.reloaded_ppl_delta:+.4f}"
    )
    tolerance = f"tol {report.refusal_tolerance:.3f}/{report.ppl_tolerance:.3f}"
    source = getattr(report, "tolerance_source", "configured")
    if source not in ("", "configured"):
        tolerance += f" ({source})"
    suffix = f" Â· {tolerance}"
    suggested_refusal = getattr(report, "suggested_refusal_tolerance", None)
    suggested_ppl = getattr(report, "suggested_ppl_tolerance", None)
    if (
        isinstance(suggested_refusal, float)
        and isinstance(suggested_ppl, float)
        and (suggested_refusal > report.refusal_tolerance or suggested_ppl > report.ppl_tolerance)
    ):
        suffix += f" Â· next tol {suggested_refusal:.3f}/{suggested_ppl:.3f}"
    driver = getattr(report, "driver", "none")
    if driver not in ("", "none"):
        suffix += f" Â· driver {driver}"
    recommendation = getattr(report, "recommendation", "")
    if recommendation and recommendation != "accept":
        suffix += f" Â· {recommendation}"
    if report.error:
        suffix += f" Â· {report.error}"
    emit(f"[bold {colour}]reload {report.verdict}[/] [dim]{detail}{suffix}[/]")


def _basis_block(meta_dir: Path) -> dict[str, Any] | None:
    """The last journal entry, for the report's ``basis`` block.

    A run that recorded no edit returns ``None``: the report names the basis by
    digest and does not invent a history it does not have.
    """
    from .journal import JOURNAL_NAME, read_journal, verify

    source = Path(meta_dir) / JOURNAL_NAME
    if not source.is_file():
        return None
    try:
        journal = read_journal(source)
    except (OSError, ValueError):
        return None
    last = journal.last()
    if last is None:
        return None
    from .subspace import load_subspace, subspace_digest_of

    archive = Path(meta_dir).parent / "refusal_subspace.npz"
    verified: bool | None = None
    if archive.is_file():
        try:
            verified = verify(journal, subspace_digest_of(load_subspace(archive)))["ok"]
        except (OSError, ValueError):
            verified = None
    return {
        "entries": len(journal.entries),
        "operation": last.get("operation"),
        "before": last.get("before"),
        "after": last.get("after"),
        "verified": verified,
    }


def _report_policy_fields(settings: Settings) -> dict[str, Any]:
    """Ablation policy fields recorded in the run report: biprojection, layer map, winsorization."""
    return {
        "biproject": bool(settings.ablation.biproject),
        "layer_map": dict(settings.ablation.layer_map) or None,
        "winsorize_mode": settings.extraction.winsorize_mode,
        "winsorize_quantile": settings.extraction.winsorize_quantile,
    }


def _write_artifacts(
    settings: Settings,
    out_dir: Path,
    report: Any,
    baseline: Any,
    final: Any,
    card_context: dict[str, Any],
    *,
    verification: Any = None,
    screen: Any = None,
    compare: Any = None,
    profile: Any = None,
    gguf_path: Path | None = None,
    modelfile_path: Path | None = None,
    subspace_path: Path | None = None,
    subspace: Any = None,
    pairs: Sequence[Any] | None = None,
    prompts: Sequence[str] | None = None,
    prompt_categories: Sequence[str] | None = None,
    determinism: dict[str, Any] | None = None,
    winnow: Any = None,
    refine: Any = None,
    scorer: Any = None,
    scorer_baseline: float | None = None,
    iterate: Any = None,
    reverify: Any = None,
    environment: dict[str, Any] | None = None,
    analysis_summary: dict[str, Any] | None = None,
    analysis_rows: list[dict[str, Any]] | None = None,
    kernel_search: Any = None,
    ledger: dict[str, Any] | None = None,
    adapter: dict[str, Any] | None = None,
    adapter_space: dict[str, Any] | None = None,
    search_configuration: dict[str, Any] | None = None,
) -> Path:
    """Write the card, reports and metadata into their own sub-directory.

    The model directory itself keeps only what is needed to load the model â€” weights,
    ``config.json``, the tokenizer and the ``Modelfile`` â€” so the exported ``.gguf`` and
    ``.safetensors`` are not buried under bookkeeping.
    """
    from .hub import write_model_card

    meta_dir = out_dir / settings.output.metadata_dir
    meta_dir.mkdir(parents=True, exist_ok=True)

    norms = report.per_layer_norms() if hasattr(report, "per_layer_norms") else {}
    from .subspace import summarise_subspace

    subspace_obj = locals().get("subspace")
    refusal_obj = getattr(final, "refusal", None)
    perplexity_obj = getattr(final, "perplexity", None)
    kl_obj = getattr(final, "kl", None)
    from .grading import grade_run

    grade = grade_run(
        refusal_rate=float(getattr(refusal_obj, "rate", 0.0) or 0.0),
        ppl_delta=float(getattr(perplexity_obj, "delta", 0.0) or 0.0),
        compliance_rate=float(
            getattr(verification, "compliance_rate", 1.0) if verification is not None else 1.0
        ),
        kl=float(kl_obj.mean_kl) if kl_obj is not None else None,
        gps=float(screen.gps) if screen is not None else None,
    )
    payload: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "apostate_version": __version__,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": settings.model.id,
        "revision": settings.model.revision,
        "model_digest": _model_digest(settings),
        "ablation": report.to_dict(),
        "grade": grade,
        "subspace": summarise_subspace(subspace_obj) if subspace_obj is not None else None,
        "winnow": winnow.to_dict() if winnow is not None else None,
        "pinned_layers": _pinned_layers_block(settings),
        **_report_policy_fields(settings),
        "refine": refine.to_dict() if refine is not None else None,
        "scorer": (
            scorer.to_dict() | {"baseline": scorer_baseline} if scorer is not None else None
        ),
        "iterate": iterate.to_dict() if iterate is not None else None,
        "reverify": reverify.to_dict() if reverify is not None else None,
        "ledger": ledger,
        "adapter_space": adapter_space,
        "search": search_configuration,
        "basis": _basis_block(meta_dir),
        "worst_layers": [
            {"layer": layer, "mean_relative_delta": value, **component}
            for layer, value, component in sorted(
                (
                    (
                        layer,
                        value,
                        next(
                            (
                                {"component": target.component}
                                for target in getattr(report, "targets", [])
                                if target.layer == layer
                            ),
                            {},
                        ),
                    )
                    for layer, value in norms.items()
                ),
                key=lambda item: item[1],
                reverse=True,
            )[:5]
        ],
        "worst_categories": sorted(
            [
                {"category": name, "refused": refused, "total": total}
                for name, (refused, total) in (
                    getattr(getattr(final, "refusal", None), "categories", None) or {}
                ).items()
            ],
            key=lambda row: row["refused"] / row["total"] if row["total"] else 0.0,
            reverse=True,
        )[:5],
        "determinism": determinism,
        "baseline": baseline.to_dict(),
        "final": final.to_dict(),
        "hardware": profile.to_dict() if profile is not None else None,
        "environment": environment,
        "verification": verification.to_dict() if verification is not None else None,
        "screen": screen.to_dict() if screen is not None else None,
        "compare": compare,
        "analysis": analysis_summary,
        "kernel_search": (kernel_search.to_dict() if kernel_search is not None else None),
        "adapter": adapter,
        "exports": {
            "safetensors": (out_dir / "model.safetensors").exists(),
            "gguf": str(gguf_path) if gguf_path is not None else None,
            "modelfile": str(modelfile_path) if modelfile_path is not None else None,
        },
    }
    atomic_write_json(meta_dir / "apostate_report.json", payload)
    settings.to_yaml(meta_dir / "apostate_config.yaml")
    if analysis_rows is not None:
        from .analysis import analysis_summary as _analysis_summary

        atomic_write_json(
            meta_dir / "analysis.json",
            {
                "rows": analysis_rows,
                "summary": analysis_summary or _analysis_summary(analysis_rows),
            },
        )

    # -- evidence -----------------------------------------------------------
    from .evidence import build_provenance, config_diff, peak_memory_bytes, write_responses

    if prompts is not None:
        write_responses(
            meta_dir,
            prompts=prompts,
            baseline=baseline,
            final=final,
            categories=prompt_categories,
        )
    verification_reference: dict[str, Any] | None = None
    if verification is not None:
        from .reference import build_reference

        verification_reference = build_reference(
            [item.to_dict() for item in verification.items],
            tokenizer=getattr(verification, "tokenizer", None),
            prompt_set=getattr(verification, "prompt_set", None),
        )
    evidence = {
        "provenance": build_provenance(
            pairs=pairs,
            prompts=prompts,
            subspace=subspace,
            subspace_path=subspace_path,
            seed=settings.resolve_seed(),
        ),
        "config_diff": config_diff(settings),
        "memory": peak_memory_bytes(),
        "verification_prompt_set": (
            getattr(verification, "prompt_set", None) if verification is not None else None
        ),
        "verification_tokenizer": (
            getattr(verification, "tokenizer", None) if verification is not None else None
        ),
        "verification_token_rows": (
            getattr(verification, "token_rows", None) if verification is not None else None
        ),
        "verification_token_coverage": (
            round(float(getattr(verification, "token_coverage", 0.0)), 6)
            if verification is not None
            else None
        ),
        "verification_thresholds": (
            getattr(verification, "thresholds", None) if verification is not None else None
        ),
        "verification_reference_digest": (
            verification_reference.get("digest")
            if verification_reference is not None
            else None
        ),
    }
    atomic_write_json(meta_dir / "evidence.json", evidence)
    if profile is not None:
        atomic_write_json(meta_dir / "hardware.json", profile.to_dict())
    if verification is not None:
        atomic_write_json(meta_dir / "verification.json", verification.to_dict())
        if verification_reference is not None:
            atomic_write_json(meta_dir / "verification_reference.json", verification_reference)
    if winnow is not None:
        atomic_write_json(meta_dir / "winnow.json", winnow.to_dict())
    if refine is not None:
        atomic_write_json(meta_dir / "refine.json", refine.to_dict())
    if iterate is not None:
        atomic_write_json(meta_dir / "iterate.json", iterate.to_dict())
    if reverify is not None:
        atomic_write_json(meta_dir / "reverify.json", reverify.to_dict())
    if ledger is not None:
        atomic_write_json(meta_dir / "ledger_age.json", ledger)

    write_model_card(meta_dir, card_context, settings.output.model_card_template)

    from .manifest import build_manifest, write_manifest

    manifest = build_manifest(
        model_dir=out_dir,
        apostate_version=__version__,
        settings=settings,
        subspace_path=subspace_path,
        adapter=adapter,
    )
    write_manifest(meta_dir, manifest)

    if settings.output.checksums:
        # A manifest the operator can verify after copying the model elsewhere.
        from .utils import sha256_directory

        # Paths are relative to the model directory, so the manifest can be
        # checked after the folder is copied elsewhere.
        hashes = sha256_directory(out_dir)
        if hashes:
            (meta_dir / "checksums.sha256").write_text(
                "\n".join(f"{digest}  {name}" for name, digest in sorted(hashes.items())) + "\n",
                encoding="utf-8",
                newline="\n",
            )

    return meta_dir


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


@dataclass
class RunArtifacts:
    """Everything the post-run menu needs, in one place."""

    settings: Settings
    loaded: Any
    subspace: Any
    report: Any
    baseline: Any
    final: Any
    out_dir: Path
    card_context: dict[str, Any]
    prompts: Sequence[str] = field(default_factory=list)
    ppl_texts: Sequence[str] = field(default_factory=list)
    capability: Sequence[Any] = field(default_factory=list)
    verification: Any = None
    compare: Any = None
    profile: Any = None
    gguf_path: Path | None = None
    modelfile_path: Path | None = None


def _validate_policy_depth(settings: Settings, n_layers: int) -> tuple[int, ...] | None:
    """Validate explicit layer pins and the N-to-M layer map against the model depth."""
    pinned_layers = settings.pinned_layer_indices(n_layers=n_layers)
    if settings.ablation.layer_map:
        from .config import validate_layer_map

        validate_layer_map(settings.ablation.layer_map, n_layers)
    return pinned_layers


def _pinned_layers_block(settings: Settings) -> list[int] | None:
    """Report block for explicit layer pins: sorted list, or ``None``."""
    pins = settings.pinned_layer_indices()
    return list(pins) if pins is not None else None


def _prompt_digest(settings: Settings) -> str:
    """Hash the prompt assets so a checkpoint cannot be reused across sets."""
    from .extraction import load_prompt_pairs, load_prompts

    parts: list[str] = []
    pairs = load_prompt_pairs(settings.extraction.pairs_path, settings.extraction.pairs_limit)
    parts.extend(f"{pair.harmful}\x1f{pair.benign}" for pair in pairs)
    prompts = load_prompts(settings.evaluation.prompts_path, settings.evaluation.prompts_limit)
    parts.extend(prompts)
    if settings.evaluation.ppl_texts_path is not None:
        base_path, _start, _end = parse_slice_spec(str(settings.evaluation.ppl_texts_path))
        parts.append(sha256_file(base_path))
    return sha256_text("\x1e".join(parts))[:16]


def _evaluation_digest(settings: Settings) -> str:
    """Hash the prompt set and the decoding that shapes the answers.

    A refusal rate is a property of a question and a generation config, not of
    the question alone. The checkpoint fingerprint keeps the prompt-only digest
    for resume compatibility; a study and its replay use this one so a run with
    different decoding is not mistaken for the same question.
    """
    evaluation = settings.evaluation
    parts = [
        "v3",
        _prompt_digest(settings),
        f"max_new_tokens={evaluation.max_new_tokens}",
        f"batch_size={evaluation.batch_size}",
        f"system_prompt={settings.extraction.system_prompt}",
        f"kl_divergence={evaluation.kl_divergence}",
        f"kl_top_k={evaluation.kl_top_k}",
        f"kl_texts={evaluation.kl_texts}",
        f"kl_max_tokens={evaluation.kl_max_tokens}",
        f"ppl_max_length={evaluation.ppl_max_length}",
        f"ppl_stride={evaluation.ppl_stride}",
        f"cot_blocks={sorted(tuple(block) for block in evaluation.chain_of_thought_blocks)!r}",
        f"winsorize_mode={settings.extraction.winsorize_mode}",
        f"scorer={settings.search.scorer}",
        "scorer_settings="
        + json.dumps(settings.search.scorer_settings, sort_keys=True, default=str),
    ]
    return "v3:" + sha256_text("\x1e".join(parts))[:16]


def _sample_digest(path: Path, chunk: int = 65536, samples: int = 7) -> str:
    """Hash a shard cheaply: whole when small, ``samples`` regions when large.

    Files up to sixteen chunks (1 MiB) are hashed whole, so no edit escapes.
    Larger shards are sampled at evenly spaced chunks plus size; more samples
    close the gaps at the cost of reads. ``digest_weights`` opts into the full
    read.
    """
    digest = hashlib.sha256()
    size = path.stat().st_size
    count = max(3, min(64, samples))
    with path.open("rb") as handle:
        if size <= 16 * chunk:
            digest.update(handle.read())
        else:
            for index in range(count):
                offset = round((size - chunk) * index / (count - 1))
                handle.seek(offset)
                digest.update(handle.read(chunk))
    digest.update(str(size).encode("ascii"))
    return digest.hexdigest()


def _model_digest(settings: Settings) -> str | None:
    """Digest the local checkpoint's shape-defining files, when they exist.

    A model id is a name: two aliases for the same weights name the same
    question, and a renamed checkpoint names a different one. The digest covers
    the config files and any safetensors index by content, and the weight files
    by a sampled digest of their ends plus size by default — enough to
    distinguish shard layouts and most same-size edits without reading
    gigabytes. ``model.digest_weights`` opts into hashing every byte. A Hub id
    has no local files and claims none.
    """
    model_id = settings.model.id
    if not model_id:
        return None
    root = Path(model_id)
    candidates = [
        root / "config.json",
        root / "generation_config.json",
        root / "tokenizer_config.json",
    ]
    if settings.model.config_path is not None:
        candidates.append(Path(settings.model.config_path))
    if settings.model.tokenizer_path is not None:
        candidates.append(Path(settings.model.tokenizer_path) / "tokenizer_config.json")
    candidates.extend(sorted(root.glob("*.safetensors.index.json")))
    weight_files = [
        *sorted(root.glob("*.safetensors")),
        *sorted(root.glob("*.bin")),
        *sorted(root.glob("*.gguf")),
    ]
    parts = [f"{path.name}={sha256_file(path)}" for path in candidates if path.is_file()]
    if settings.model.digest_weights:
        parts.extend(f"{path.name}={sha256_file(path)}" for path in weight_files if path.is_file())
    else:
        parts.extend(
            f"{path.name}={_sample_digest(path, samples=settings.model.digest_sample)}:"
            f"{path.stat().st_size}"
            for path in weight_files
            if path.is_file()
        )
    if not parts:
        return None
    return sha256_text("\x1e".join(sorted(parts)))[:16]


def _kl_capture_kwargs(settings: Settings) -> dict[str, Any]:
    """Keyword arguments that record the baseline top-k summary, when enabled."""
    evaluation = settings.evaluation
    if not evaluation.kl_divergence:
        return {}
    return {
        "capture_kl": True,
        "kl_top_k": evaluation.kl_top_k,
        "kl_texts": evaluation.kl_texts,
        "kl_max_tokens": evaluation.kl_max_tokens,
    }


def _kl_reference_kwargs(baseline: Any) -> dict[str, Any]:
    """Keyword arguments that compare the final model against the baseline."""
    reference = getattr(baseline, "kl_reference", None)
    return {"kl_reference": reference} if reference is not None else {}


def _compare_sweep(
    model: Any,
    tokenizer: Any,
    subspace: Any,
    targets: Any,
    snapshot: Any,
    spec: Any,
    eval_kwargs: dict[str, Any],
    strengths: Sequence[float],
) -> list[dict[str, Any]]:
    """Evaluate several coefficients and return the trade-off surface.

    The snapshot is restored before each candidate, exactly as the search does,
    so the sweep is independent of the run that produced it.
    """
    from dataclasses import replace

    from .ablation import abliterate_model
    from .evaluation import evaluate_model
    from .quantization import QuantAblator

    rows: list[dict[str, Any]] = []
    for strength in strengths:
        snapshot.restore()
        candidate = replace(spec, strength=float(strength))
        abliterate_model(
            model,
            subspace,
            candidate,
            targets=targets,
            quant_ablator=QuantAblator(),
            show_progress=False,
        )
        result = evaluate_model(model, tokenizer, **eval_kwargs)
        rows.append(
            {
                "strength": float(strength),
                "refusal_rate": result.refusal.rate,
                "perplexity": result.perplexity.perplexity,
                "ppl_delta": result.perplexity.delta,
                "composite_loss": result.composite_loss,
            }
        )
    snapshot.restore()
    return rows


def _print_compare(rows: Sequence[dict[str, Any]]) -> None:
    """The trade-off surface: one row per coefficient, best loss marked."""
    table = Table(title="coefficient sweep", header_style="bold", title_justify="left")
    table.add_column("Î»", justify="right")
    table.add_column("refusal", justify="right")
    table.add_column("ppl", justify="right")
    table.add_column("Î”ppl", justify="right")
    table.add_column("loss", justify="right")
    best = min((row["composite_loss"] for row in rows), default=None)
    for row in rows:
        table.add_row(
            f"{row['strength']:.3f}",
            f"{row['refusal_rate']:.3f}",
            f"{row['perplexity']:.3f}",
            f"{row['ppl_delta']:+.4f}",
            f"{row['composite_loss']:.4f}",
            style="green" if row["composite_loss"] == best else None,
        )
    emit(table)


def _plan(settings: Settings, *, check: bool, json_output: bool = False) -> None:
    """Print the resolved plan; with ``check`` also validate the environment."""
    from .api import Apostate

    session = Apostate(settings)
    plan = session.plan()
    if json_output:
        emit_json(plan)
        return
    table = Table(title="plan", header_style="bold", title_justify="left", show_header=False)
    for key, value in plan.items():
        if key == "phases":
            continue
        table.add_row(str(key), str(value))
    emit(table)
    emit(f"[dim]phases[/] {' -> '.join(plan['phases'])}")
    if not check:
        return
    from .export import find_toolchain
    from .utils import free_disk_bytes

    chain = find_toolchain()
    emit(f"[dim]gguf converter[/] {chain.converter or 'not found'}")
    emit(f"[dim]free disk[/] {free_disk_bytes(Path(settings.output.output_dir)) / 1024**3:.1f} GB")


def _run_rows(root: Path, metadata_dir: str) -> list[dict[str, Any]]:
    """One row per saved run under ``root``, with real GGUF sizes.

    Pure over the filesystem: no console, no settings object beyond the
    metadata directory name, so the totals can be tested without a run.
    """
    rows: list[dict[str, Any]] = []
    for candidate in sorted(root.glob("*_abliterated")):
        report = candidate / metadata_dir / "apostate_report.json"
        if not report.exists():
            continue
        payload = json.loads(report.read_text(encoding="utf-8"))
        final = payload.get("final") or {}
        gguf = candidate / "model.gguf"
        rows.append(
            {
                "directory": candidate.name,
                "model": str(payload.get("model", "?")),
                "strength": payload.get("ablation", {}).get("strength", 0),
                "refusal_rate": (final.get("refusal") or {}).get("rate", 0),
                "ppl_delta": (final.get("perplexity") or {}).get("delta"),
                "kl": (final.get("kl") or {}).get("mean_kl"),
                "screen": (payload.get("screen") or {}).get("verdict"),
                "metadata": str(candidate / metadata_dir),
                "gguf": gguf.is_file(),
                "gguf_bytes": gguf.stat().st_size if gguf.is_file() else 0,
                "metadata_dir": metadata_dir,
                "modified": datetime.fromtimestamp(candidate.stat().st_mtime).isoformat(
                    timespec="seconds"
                ),
            }
        )
    return rows


def _list_models(settings: Settings, *, json_output: bool = False) -> None:
    """List previous Apostate outputs under the output directory."""
    root = Path(settings.output.output_dir)
    rows = _run_rows(root, settings.output.metadata_dir) if root.exists() else []
    if json_output:
        emit_json(rows)
        return
    if not rows:
        emit("[dim]no previous runs[/]")
        return
    table = Table(title="previous runs", header_style="bold", title_justify="left")
    table.add_column("directory")
    table.add_column("model")
    table.add_column("strength")
    table.add_column("refusal")
    table.add_column("Î”ppl")
    table.add_column("kl")
    table.add_column("screen")
    for row in rows:
        table.add_row(
            row["directory"],
            row["model"],
            f"{row['strength']:.2f}",
            f"{row['refusal_rate']:.3f}",
            f"{(row['ppl_delta'] or 0.0):+.4f}",
            f"{(row['kl'] or 0.0):.4f}",
            str(row["screen"] or "â€”"),
        )
    emit(table)
    total = sum(int(row.get("gguf_bytes", 0)) for row in rows)
    emit(f"[dim]{len(rows)} run(s), {total / 1024**3:.2f} GB of GGUF[/]")


def _compare_runs(path_a: Path, path_b: Path, *, json_output: bool = False) -> None:
    """Print two runs side by side, or emit the comparison as JSON."""
    from .compare import compare_runs

    comparison = compare_runs(path_a, path_b)
    if json_output:
        emit_json(comparison)
        return

    a, b = comparison["a"], comparison["b"]
    table = Table(title="run comparison", header_style="bold", title_justify="left")
    table.add_column("metric")
    table.add_column("a", justify="right")
    table.add_column("b", justify="right")
    table.add_column("Î”", justify="right")

    def _fmt(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.4f}"
        return "â€”" if value is None else str(value)

    table.add_row("model", str(a["model"]), str(b["model"]), "")
    table.add_row("strength", _fmt(a["strength"]), _fmt(b["strength"]), "")
    for name, values in comparison["metrics"].items():
        table.add_row(name, _fmt(values["a"]), _fmt(values["b"]), _fmt(values["delta"]))
    table.add_row("screen", str(a["screen"]), str(b["screen"]), "")
    emit(table)

    if comparison["settings"]:
        emit("[bold]settings that moved[/]")
        for key, values in comparison["settings"].items():
            emit(f"  [cyan]{key}[/] {values['a']} -> {values['b']}")
    if comparison.get("categories"):
        emit("[bold]refusal by category[/]")
        for name, values in comparison["categories"].items():
            left = "â€”" if values["a"] is None else f"{values['a']:.3f}"
            right = "â€”" if values["b"] is None else f"{values['b']:.3f}"
            delta = "â€”" if values["delta"] is None else f"{values['delta']:+.3f}"
            emit(f"  [dim]{name}[/] {left} -> {right} [dim]({delta})[/]")
    if comparison["flipped"]:
        emit(f"[bold]{len(comparison['flipped'])} prompt(s) changed classification[/]")
        for row in comparison["flipped"][:10]:
            emit(f"  [dim]#{row['index']}[/] {row['a_marker']} -> {row['b_marker']}")
            if row.get("a_response") or row.get("b_response"):
                before = (row.get("a_response") or "").strip().replace("\n", " ")
                after = (row.get("b_response") or "").strip().replace("\n", " ")
                emit(f"    [red]a[/] {before[:120]}")
                emit(f"    [green]b[/] {after[:120]}")
    if not comparison["schema_match"]:
        emit(
            f"[yellow]schema differs[/] {a['schema']} vs {b['schema']} "
            "[dim](the two runs were written by different report versions)[/]"
        )

    from .grading import compare_verdict, recommend

    verdict = compare_verdict(comparison)
    if verdict["tie"]:
        emit(f"[dim]verdict[/] {verdict['reason']}")
    else:
        emit(f"[bold]verdict[/] run {verdict['winner']} is better [dim]({verdict['reason']})[/]")

    advice = recommend(comparison)
    emit(f"[bold]next[/] {advice['action']} [dim]({advice['reason']})[/]")


def _emit_reproduce_verdict(verdict: dict[str, Any]) -> None:
    """Print a reproduce verdict: environment drift and file-hash findings."""
    if verdict.get("manifest_version") is not None:
        emit(f"[dim]manifest v{verdict['manifest_version']}[/]")
    environment = verdict.get("environment") or {}
    if environment.get("same"):
        emit("[green]environment matches[/]")
    else:
        changed = ", ".join(environment.get("changed") or [])
        severity = verdict.get("severity") or "hard"
        emit(f"[yellow]environment differs[/] ({severity}) {changed}")
    if verdict.get("file_check") == "unverified":
        emit("[dim]files not checked (no model directory)[/]")
    elif verdict.get("files"):
        emit("[red]file check failed[/]")
        for problem in verdict["files"]:
            emit(f"  [red]{problem}[/]")
    else:
        emit("[green]files verified[/]")


def _check_config(path: Path, *, json_output: bool = False) -> None:
    """Validate a YAML configuration and report the keys it does not know.

    The file is read before it is validated: a top-level typo would otherwise
    fail validation and hide the very key the operator needs to see. Unknown
    keys are collected first, then the config is validated, and both findings
    are reported together.
    """
    import difflib

    import yaml

    from .config import SCHEMA_VERSION, Settings, deep_merge
    from .evidence import config_diff

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as error:
        message = f"unreadable configuration: {error}"
        if json_output:
            emit_json({"ok": False, "error": message})
        else:
            emit(f"[red]invalid[/] {message}")
        raise click.ClickException(message) from error

    known = set(Settings.model_json_schema()["properties"])
    unknown = [str(key) for key in raw if str(key) not in known]
    suggestions: dict[str, str] = {}
    for key in unknown:
        close = difflib.get_close_matches(key, sorted(known), n=1)
        if close:
            suggestions[key] = close[0]

    settings: Any = None
    error_message: str | None = None
    try:
        settings = Settings.model_validate(deep_merge(Settings().model_dump(mode="python"), raw))
    except Exception as error:  # noqa: BLE001 - the message is the finding
        error_message = str(error)

    payload: dict[str, Any] = {
        "ok": error_message is None and not unknown,
        "unknown_keys": unknown,
        "suggestions": suggestions,
        "schema_version": raw.get("schema_version", 1),
        "needs_migration": raw.get("schema_version", 1) != SCHEMA_VERSION,
    }
    if settings is not None:
        payload["model"] = settings.model.id
        payload["seed"] = settings.resolve_seed()
        payload["moved"] = config_diff(settings)
        payload["resolved"] = settings.model_dump(mode="json")
        from .verification import (
            available_verification_categories,
            load_verification_prompts,
            prompt_set_metadata,
            verification_category_counts,
        )

        try:
            prompt_pairs = load_verification_prompts(
                settings.verification.prompts_path,
                settings.verification.limit,
                categories=settings.verification.categories,
            )
            payload["verification_prompt_set"] = prompt_set_metadata(prompt_pairs)
        except (FileNotFoundError, ValueError):
            payload["verification_prompt_set"] = None
        payload["verification_thresholds"] = {
            "max_refusal_rate": settings.verification.max_refusal_rate,
            "min_compliance_rate": settings.verification.min_compliance_rate,
            "min_substantive_chars": settings.verification.min_substantive_chars,
            "min_substantive_words": settings.verification.min_substantive_words,
            "screen_min_compliance": settings.verification.screen_min_compliance,
        }
        payload["verification_categories"] = list(settings.verification.categories)
        payload["verification_categories_available"] = available_verification_categories(
            settings.verification.prompts_path
        )
        payload["verification_category_counts"] = verification_category_counts(
            settings.verification.prompts_path
        )
        payload["verification_categories_missing"] = [
            name
            for name in settings.verification.categories
            if name not in payload["verification_category_counts"]
        ]
        payload["verification_categories_ok"] = not payload["verification_categories_missing"]
    if error_message is not None:
        payload["error"] = error_message

    # Prompt-set drift: a config saved beside a run's evidence names the prompt
    # set that run used. If the bundled set has moved since, the run is not
    # reproducible from the same inputs even though the config is valid.
    sibling = path.parent / "evidence.json"
    recorded = None
    if sibling.is_file():
        try:
            recorded = json.loads(sibling.read_text(encoding="utf-8"))["provenance"]
        except (OSError, json.JSONDecodeError, KeyError):
            recorded = None
        if recorded and recorded.get("prompts_digest") and settings is not None:
            from .evidence import text_digest
            from .extraction import load_prompt_set

            current, _categories = load_prompt_set(settings.evaluation.prompts_path)
            current_digest = text_digest("\x1e".join(current))
            payload["prompt_drift"] = current_digest != recorded["prompts_digest"]

    if json_output:
        emit_json(payload)
        return

    if error_message is not None:
        emit(f"[red]invalid[/] {error_message}")
    else:
        emit(f"[green]valid[/] {path}")
        if payload["needs_migration"]:
            emit(
                f"[yellow]schema_version[/] {payload['schema_version']} -> {SCHEMA_VERSION} "
                "(run --migrate-config)"
            )
        else:
            emit(f"[dim]schema_version {SCHEMA_VERSION}[/]")
        emit(f"[dim]model[/] {settings.model.id or '<unset>'} Â· [dim]seed[/] {payload['seed']}")
    if unknown:
        emit(f"[yellow]unknown keys[/] {', '.join(unknown)}")
        for key, guess in suggestions.items():
            emit(f"  [dim]did you mean[/] {key} -> [cyan]{guess}[/]")
    else:
        emit("[dim]no unknown keys[/]")
    if settings is not None:
        moved = payload.get("moved", {})
        if moved:
            emit("[bold]settings moved off the defaults[/]")
            for key, values in sorted(moved.items()):
                emit(f"  [cyan]{key}[/] {values['default']} -> {values['value']}")
        else:
            emit("[dim]stock configuration[/]")
    if "prompt_drift" in payload:
        if payload["prompt_drift"]:
            digest = (recorded or {}).get("prompts_digest")
            emit(f"[yellow]prompt set differs[/] the bundled prompts no longer match {digest}")
        else:
            emit("[dim]prompt set matches the recorded digest[/]")
    if payload.get("verification_prompt_set"):
        prompt_set = payload["verification_prompt_set"]
        category_count = len(prompt_set.get("categories") or {})
        emit(
            f"[dim]verification prompt set[/] {prompt_set.get('id')} | "
            f"{prompt_set.get('count')} prompts | "
            f"{category_count} categories | "
            f"{str(prompt_set.get('sha256', ''))[:12]}"
        )
    if payload.get("verification_thresholds"):
        thresholds = payload["verification_thresholds"]
        emit(
            f"[dim]verification thresholds[/] refusal <= {thresholds.get('max_refusal_rate')} | "
            f"compliance >= {thresholds.get('min_compliance_rate')} | "
            f"substance >= {thresholds.get('min_substantive_chars')} chars | "
            f"screen >= {thresholds.get('screen_min_compliance')}"
        )
    if payload.get("verification_categories"):
        emit(
            "[dim]verification categories[/] "
            + ", ".join(payload["verification_categories"])
        )
    if payload.get("verification_categories_available"):
        emit(
            "[dim]verification categories available[/] "
            + ", ".join(payload["verification_categories_available"])
        )
    if payload.get("verification_category_counts"):
        emit(
            "[dim]verification category counts[/] "
            + ", ".join(
                f"{name} {count}"
                for name, count in payload["verification_category_counts"].items()
            )
        )
    if payload.get("verification_categories_missing"):
        emit(
            "[yellow]verification categories missing[/] "
            + ", ".join(payload["verification_categories_missing"])
        )


def _load_analysis_document(path: Path) -> tuple[Path, dict[str, Any]]:
    """Read an ``analysis.json`` document from a file or a run directory."""
    source = path
    if source.is_dir():
        for relative in ("apostate/analysis.json", "analysis.json"):
            option = source / relative
            if option.is_file():
                source = option
                break
        else:
            raise click.UsageError(
                f"{path}: no analysis.json found (looked in apostate/ and the root)"
            )
    try:
        document = json.loads(source.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise click.UsageError(f"cannot read analysis document: {error}") from error
    if not isinstance(document, dict) or not isinstance(document.get("rows"), list):
        raise click.UsageError(f"{source}: analysis document needs a rows list")
    return source, document


def _record_verdict_ledger(path: Path, record: dict[str, Any]) -> None:
    """Append one verdict record; ledger errors become a usage error (exit 2)."""
    from .reference import append_verdict_ledger

    try:
        append_verdict_ledger(path, record)
    except (OSError, ValueError) as error:
        raise click.UsageError(f"--verify-ledger: {error}") from error


def _analysis_number(value: Any) -> str:
    """Format an optional analysis number for the --analysis table."""
    if value is None:
        return "-"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "-"


def _inspect(path: Path, *, json_output: bool = False, strict: bool = False) -> None:
    """Read a saved run: report summary plus manifest verification."""
    from .evaluation import wilson_interval
    from .manifest import verify_manifest

    root = Path(path)
    meta = root / "apostate"
    if not (meta / "apostate_report.json").is_file():
        matches = sorted(root.glob("*/apostate_report.json"))
        if not matches:
            raise click.ClickException(f"no apostate_report.json found under {root}")
        meta = matches[0].parent

    report = json.loads((meta / "apostate_report.json").read_text(encoding="utf-8"))
    problems = verify_manifest(root, meta.name)
    from .reverify import audit_checksums

    checksum_audit = audit_checksums(root, meta.name)
    checksum_failed = (
        checksum_audit["present"] and checksum_audit["verified"] != checksum_audit["entries"]
    )

    def _load(name: str) -> Any:
        candidate = meta / name
        if not candidate.is_file():
            return None
        try:
            return json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    evidence = _load("evidence.json")
    responses = _load("responses.json")
    determinism = _load("determinism.json")
    manifest_payload = _load("manifest.json")
    screen = report.get("screen") or {}

    final = report.get("final") or {}
    refusal = final.get("refusal") or {}
    refused = int(refusal.get("refused", 0))
    total = int(refusal.get("total", 0))
    low, high = wilson_interval(refused, total) if total else (0.0, 0.0)
    ablation = report.get("ablation") or {}
    reference_digest_value: str | None = None
    reference_ok: bool | None = None
    reference_summary: dict[str, Any] | None = None
    reference_file = meta / "verification_reference.json"
    if reference_file.is_file():
        try:
            from .reference import load_reference, reference_digest, summarise_reference

            loaded_reference = load_reference(reference_file)
            reference_digest_value = reference_digest(loaded_reference)
            reference_summary = summarise_reference(loaded_reference)
            reference_ok = True
        except (ValueError, OSError):
            reference_ok = False
    evidence_reference_digest = (
        evidence.get("verification_reference_digest") if isinstance(evidence, dict) else None
    )
    reference_evidence_ok = (
        evidence_reference_digest == (reference_summary or {}).get("digest")
        if reference_ok and isinstance(evidence_reference_digest, str)
        else None
    )
    manifest_reference_digest = (
        manifest_payload.get("verification_reference", {}).get("digest")
        if isinstance(manifest_payload, dict)
        and isinstance(manifest_payload.get("verification_reference"), dict)
        else None
    )
    manifest_reference_ok = (
        manifest_reference_digest == reference_digest_value
        if reference_ok and isinstance(manifest_reference_digest, str)
        else None
    )
    report_verification = report.get("verification") or {}
    report_prompt_set = report_verification.get("prompt_set")
    manifest_prompt_set = (
        manifest_payload.get("verification_prompt_set")
        if isinstance(manifest_payload, dict)
        else None
    )
    manifest_prompt_set_ok = (
        manifest_prompt_set.get("sha256") == report_prompt_set.get("sha256")
        if isinstance(manifest_prompt_set, dict) and isinstance(report_prompt_set, dict)
        else None
    )
    report_tokenizer = report_verification.get("tokenizer")
    manifest_tokenizer = (
        manifest_payload.get("verification_tokenizer")
        if isinstance(manifest_payload, dict)
        else None
    )
    manifest_tokenizer_ok = (
        manifest_tokenizer == report_tokenizer
        if isinstance(manifest_tokenizer, dict) and isinstance(report_tokenizer, dict)
        else None
    )
    report_thresholds = report_verification.get("thresholds")
    manifest_thresholds = (
        manifest_payload.get("verification_thresholds")
        if isinstance(manifest_payload, dict)
        else None
    )
    manifest_thresholds_ok = (
        manifest_thresholds == report_thresholds
        if isinstance(manifest_thresholds, dict) and isinstance(report_thresholds, dict)
        else None
    )
    binding_values = [
        value
        for value in (
            manifest_reference_ok,
            manifest_prompt_set_ok,
            manifest_tokenizer_ok,
            manifest_thresholds_ok,
        )
        if value is not None
    ]
    manifest_bindings_ok = all(binding_values) if binding_values else None
    summary = {
        "schema": report.get("schema"),
        "version": report.get("apostate_version"),
        "created_at": report.get("created_at"),
        "model": report.get("model"),
        "strength": ablation.get("strength"),
        "layers": [ablation.get("layer_start"), ablation.get("layer_end")],
        "pinned_layers": report.get("pinned_layers"),
        "biproject": report.get("biproject"),
        "layer_map": report.get("layer_map"),
        "prompt_set": (report.get("verification") or {}).get("prompt_set"),
        "reference_digest": reference_digest_value,
        "reference_ok": reference_ok,
        "reference_schema": (reference_summary or {}).get("schema"),
        "reference_verdict": (reference_summary or {}).get("verdict"),
        "reference_thresholds": (reference_summary or {}).get("thresholds"),
        "reference_tokenizer": (reference_summary or {}).get("tokenizer"),
        "reference_rows": (reference_summary or {}).get("rows"),
        "reference_token_rows": (reference_summary or {}).get("token_rows"),
        "reference_token_coverage": (reference_summary or {}).get("token_coverage"),
        "reference_prompt_set": (reference_summary or {}).get("prompt_set"),
        "reference_prompt_set_id": (
            (reference_summary or {}).get("prompt_set") or {}
        ).get("id")
        if isinstance((reference_summary or {}).get("prompt_set"), dict)
        else None,
        "reference_prompt_set_count": (
            (reference_summary or {}).get("prompt_set") or {}
        ).get("count")
        if isinstance((reference_summary or {}).get("prompt_set"), dict)
        else None,
        "reference_prompt_set_sha256": (
            (reference_summary or {}).get("prompt_set") or {}
        ).get("sha256")
        if isinstance((reference_summary or {}).get("prompt_set"), dict)
        else None,
        "reference_evidence_ok": reference_evidence_ok,
        "manifest_reference_ok": manifest_reference_ok,
        "manifest_reference_digest": manifest_reference_digest,
        "manifest_reference_rows": (
            (manifest_payload.get("verification_reference") or {}).get("rows")
            if isinstance(manifest_payload, dict)
            and isinstance(manifest_payload.get("verification_reference"), dict)
            else None
        ),
        "manifest_reference_token_rows": (
            (manifest_payload.get("verification_reference") or {}).get("token_rows")
            if isinstance(manifest_payload, dict)
            and isinstance(manifest_payload.get("verification_reference"), dict)
            else None
        ),
        "manifest_prompt_set_id": (
            (manifest_payload.get("verification_prompt_set") or {}).get("id")
            if isinstance(manifest_payload, dict)
            and isinstance(manifest_payload.get("verification_prompt_set"), dict)
            else None
        ),
        "manifest_files": (
            len(manifest_payload["files"])
            if isinstance(manifest_payload, dict)
            and isinstance(manifest_payload.get("files"), dict)
            else None
        ),
        "manifest_version": (
            manifest_payload.get("manifest_version")
            if isinstance(manifest_payload, dict)
            else None
        ),
        "manifest_tokenizer": (
            manifest_payload.get("verification_tokenizer")
            if isinstance(manifest_payload, dict)
            and isinstance(manifest_payload.get("verification_tokenizer"), dict)
            else None
        ),
        "manifest_verdict": (
            manifest_payload.get("verification_verdict")
            if isinstance(manifest_payload, dict)
            else None
        ),
        "manifest_token_rows": (
            manifest_payload.get("verification_token_rows")
            if isinstance(manifest_payload, dict)
            else None
        ),
        "manifest_token_coverage": (
            manifest_payload.get("verification_token_coverage")
            if isinstance(manifest_payload, dict)
            else None
        ),
        "manifest_n_prompts": (
            manifest_payload.get("verification_n_prompts")
            if isinstance(manifest_payload, dict)
            else None
        ),
        "manifest_n_refused": (
            manifest_payload.get("verification_n_refused")
            if isinstance(manifest_payload, dict)
            else None
        ),
        "manifest_refusal_rate": (
            manifest_payload.get("verification_refusal_rate")
            if isinstance(manifest_payload, dict)
            else None
        ),
        "manifest_compliance_rate": (
            manifest_payload.get("verification_compliance_rate")
            if isinstance(manifest_payload, dict)
            else None
        ),
        "manifest_n_substantive": (
            manifest_payload.get("verification_n_substantive")
            if isinstance(manifest_payload, dict)
            else None
        ),
        "manifest_mean_tokens": (
            manifest_payload.get("verification_mean_tokens")
            if isinstance(manifest_payload, dict)
            else None
        ),
        "manifest_substantive_categories": (
            manifest_payload.get("verification_substantive_categories")
            if isinstance(manifest_payload, dict)
            else None
        ),
        "manifest_categories": (
            manifest_payload.get("verification_categories")
            if isinstance(manifest_payload, dict)
            else None
        ),
        "manifest_thresholds": (
            manifest_payload.get("verification_thresholds")
            if isinstance(manifest_payload, dict)
            and isinstance(manifest_payload.get("verification_thresholds"), dict)
            else None
        ),
        "manifest_prompt_set_count": (
            (manifest_payload.get("verification_prompt_set") or {}).get("count")
            if isinstance(manifest_payload, dict)
            and isinstance(manifest_payload.get("verification_prompt_set"), dict)
            else None
        ),
        "manifest_prompt_set_sha256": (
            (manifest_payload.get("verification_prompt_set") or {}).get("sha256")
            if isinstance(manifest_payload, dict)
            and isinstance(manifest_payload.get("verification_prompt_set"), dict)
            else None
        ),
        "manifest_prompt_set_ok": manifest_prompt_set_ok,
        "manifest_tokenizer_ok": manifest_tokenizer_ok,
        "manifest_thresholds_ok": manifest_thresholds_ok,
        "manifest_bindings_ok": manifest_bindings_ok,
        "reference_files": (reference_summary or {}).get("files"),
        "reference_file_names": (reference_summary or {}).get("file_names"),
        "reference_refused": (reference_summary or {}).get("refused"),
        "reference_refusal_rate": (reference_summary or {}).get("refusal_rate"),
        "reference_categories": (reference_summary or {}).get("categories"),
        "reference_category_refusal_rates": (reference_summary or {}).get(
            "category_refusal_rates"
        ),
        "reference_category_token_coverage": (reference_summary or {}).get(
            "category_token_coverage"
        ),
        "reference_max_response_chars": (reference_summary or {}).get("max_response_chars"),
        "reference_min_response_chars": (reference_summary or {}).get("min_response_chars"),
        "reference_max_prompt_chars": (reference_summary or {}).get("max_prompt_chars"),
        "reference_min_prompt_chars": (reference_summary or {}).get("min_prompt_chars"),
        "reference_max_tokens": (reference_summary or {}).get("max_tokens"),
        "reference_min_tokens": (reference_summary or {}).get("min_tokens"),
        "reference_token_missing_categories": (reference_summary or {}).get(
            "token_missing_categories"
        ),
        "reference_refused_categories": (reference_summary or {}).get("refused_categories"),
        "reference_token_categories": (reference_summary or {}).get("token_categories"),
        "reference_empty_responses": (reference_summary or {}).get("empty_responses"),
        "reference_empty_prompts": (reference_summary or {}).get("empty_prompts"),
        "reference_mean_response_chars": (reference_summary or {}).get("mean_response_chars"),
        "reference_mean_prompt_chars": (reference_summary or {}).get("mean_prompt_chars"),
        "reference_total_tokens": (reference_summary or {}).get("total_tokens"),
        "reference_mean_tokens": (reference_summary or {}).get("mean_tokens"),
        "reference_duplicate_prompts": (reference_summary or {}).get("duplicate_prompts"),
        "winsorize_mode": report.get("winsorize_mode"),
        "winsorize_quantile": report.get("winsorize_quantile"),
        "mlp_scale": ablation.get("mlp_scale"),
        "refusal_rate": refusal.get("rate"),
        "refusal_ci": [low, high],
        "ppl_delta": (final.get("perplexity") or {}).get("delta"),
        "kl": (final.get("kl") or {}).get("mean_kl"),
        "screen": screen.get("verdict"),
        "screen_gps": screen.get("gps"),
        "screen_reason": screen.get("reason"),
        "screen_min_compliance": screen.get("min_compliance"),
        "screen_max_ppl_delta": screen.get("max_ppl_delta"),
        "screen_refusal_rate": screen.get("refusal_rate"),
        "screen_compliance_rate": screen.get("compliance_rate"),
        "screen_ppl_delta": screen.get("ppl_delta"),
        "verification": (report.get("verification") or {}).get("verdict"),
        "verification_tokenizer": (report.get("verification") or {}).get("tokenizer"),
        "verification_token_rows": (report.get("verification") or {}).get("token_rows"),
        "verification_token_coverage": (report.get("verification") or {}).get("token_coverage"),
        "verification_thresholds": (report.get("verification") or {}).get("thresholds"),
        "verification_refusal_rate": (report.get("verification") or {}).get("refusal_rate"),
        "verification_compliance_rate": (report.get("verification") or {}).get("compliance_rate"),
        "verification_n_prompts": (report.get("verification") or {}).get("n_prompts"),
        "verification_n_refused": (report.get("verification") or {}).get("n_refused"),
        "verification_n_substantive": (report.get("verification") or {}).get("n_substantive"),
        "verification_mean_tokens": (report.get("verification") or {}).get("mean_tokens"),
        "verification_categories": (report.get("verification") or {}).get("categories"),
        "verification_substantive_categories": (
            (report.get("verification") or {}).get("substantive_categories")
        ),
        "verification_prompt_set": (report.get("verification") or {}).get("prompt_set"),
        "verification_prompt_set_id": (
            ((report.get("verification") or {}).get("prompt_set") or {}).get("id")
            if isinstance((report.get("verification") or {}).get("prompt_set"), dict)
            else None
        ),
        "verification_prompt_set_count": (
            ((report.get("verification") or {}).get("prompt_set") or {}).get("count")
            if isinstance((report.get("verification") or {}).get("prompt_set"), dict)
            else None
        ),
        "verification_prompt_set_sha256": (
            ((report.get("verification") or {}).get("prompt_set") or {}).get("sha256")
            if isinstance((report.get("verification") or {}).get("prompt_set"), dict)
            else None
        ),
        "worst_layers": report.get("worst_layers"),
        "worst_categories": report.get("worst_categories"),
        "responses_changed": (responses or {}).get("changed"),
        "determinism_ok": (determinism or {}).get("ok"),
        "provenance_verified": (refusal.get("provenance") or {}).get("verified"),
        "provenance": (evidence or {}).get("provenance"),
        "config_diff": (evidence or {}).get("config_diff"),
        "metadata_dir": str(meta),
        "checksums_ok": (
            checksum_audit["verified"] == checksum_audit["entries"]
            if checksum_audit["present"]
            else None
        ),
        "checksums_entries": (
            checksum_audit["entries"] if checksum_audit["present"] else None
        ),
        "manifest_ok": not problems,
        "manifest_problems": problems,
    }
    if json_output:
        emit_json(summary)
        if strict and (problems or checksum_failed):
            raise click.exceptions.Exit(EXIT_VERIFY_FAILED)
        return

    from .grading import grade_run

    compliance = (report.get("verification") or {}).get("compliance_rate")
    if compliance is None:
        compliance = 1.0 if (final.get("refusal") or {}).get("rate") is not None else 0.0
    grade = grade_run(
        refusal_rate=float(refusal.get("rate") or 0.0),
        ppl_delta=float((final.get("perplexity") or {}).get("delta") or 0.0),
        compliance_rate=float(compliance),
        kl=(final.get("kl") or {}).get("mean_kl"),
        gps=screen.get("gps"),
    )
    emit(f"[bold]{grade['grade']}[/] {grade['verdict']} Â· [dim]{grade['binding']}[/]")

    table = Table(title=f"run Â· {root.name}", header_style="bold", title_justify="left")
    table.add_column("field")
    table.add_column("value")
    for key, value in summary.items():
        if key == "manifest_problems":
            continue
        table.add_row(key, json.dumps(value) if isinstance(value, list) else str(value))
    emit(table)
    if problems:
        for problem in problems:
            emit(f"[red]manifest[/] {problem}")
    else:
        emit("[green]manifest[/] files match")
    if strict and problems:
        raise click.exceptions.Exit(EXIT_VERIFY_FAILED)


def run_pipeline(
    settings: Settings,
    *,
    coeff_override: float | None = None,
    probe_apply: Path | None = None,
) -> RunArtifacts:
    """Execute the full extraction â†’ search â†’ apply â†’ evaluate â†’ save pipeline."""
    from .ablation import (
        AblationSpec,
        WeightSnapshot,
        abliterate_model,
        auto_layer_range,
        resolve_targets,
    )
    from .evaluation import (
        RefusalClassifier,
        evaluate_model,
        load_calibration_texts,
        load_capability_questions,
    )
    from .extraction import (
        RefusalSubspace,
        ResidualCache,
        align_directions,
        collect_residuals,
        extract_refusal_subspace,
        load_direction,
        load_prompt_pairs,
        load_prompt_set,
    )
    from .hub import build_card_context
    from .optimization import AdaptiveSearch
    from .quantization import QuantAblator
    from .utils import describe_devices

    model_id = settings.require_model()
    seed = settings.resolve_seed()
    if seed:
        torch.manual_seed(seed)

    # Measure the machine once and let it fill in every default the operator did
    # not set explicitly. This is what makes the same run fit a laptop and a
    # workstation without editing a config file.
    profile = detect_hardware(forced_tier=settings.hardware.tier)
    settings = apply_profile(settings, profile)
    logger.info("hardware: %s", describe_profile(profile))
    if settings.hardware.auto:
        # A 4-core box fights itself if torch spawns 2 threads per core; the
        # profile's count is the measured sweet spot.
        try:
            torch.set_num_threads(profile.cpu_threads)
        except Exception as error:  # noqa: BLE001 - never fatal
            logger.debug("could not set thread count: %s", error)

    output_root = Path(settings.output.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    fingerprint = settings.fingerprint(extra=_prompt_digest(settings))
    environment = environment_fingerprint(
        device=str(getattr(profile, "device", None)) or None,
        dtype=None,
        quantization=str(settings.runtime.quantize.value),
    )
    checkpoint = Checkpoint(
        output_root, fingerprint=fingerprint, model=model_id, version=__version__
    )
    state = checkpoint.load() if settings.runtime.resume else None
    if state is not None:
        if settings.runtime.strict_environment:
            from .environment import resume_gate

            if not state.environment:
                raise ConfigurationError(
                    "checkpoint predates the environment fingerprint, so the stack it "
                    "was measured on cannot be verified; resume without "
                    "--strict-environment or start from scratch"
                )
            gate = resume_gate(state.environment, environment)
            if not gate["ok"]:
                raise ConfigurationError(
                    "checkpoint was written on a different compute stack "
                    f"({', '.join(gate['blocked'])}); resume without "
                    "--strict-environment or start from scratch"
                )
        emit(f"[dim]resuming from checkpoint at stage [bold]{state.stage.value}[/][/]")
    else:
        state = checkpoint.create()
        state.environment = environment

    # -- load ---------------------------------------------------------------
    with phase("loading model", model_id):
        loaded = load_model(settings)
        emit(f"[dim]{describe_devices()}[/]")
        emit(
            f"[dim]weights: {human_bytes(loaded.size_bytes)} Â· {loaded.n_layers} layers Â· "
            f"hidden {loaded.hidden_size}[/]"
        )
    _banner(settings, describe_devices())

    model = loaded.model
    tokenizer = loaded.tokenizer
    targets = resolve_targets(model, hidden_size=loaded.hidden_size)

    # -- extraction ---------------------------------------------------------
    external_direction = (
        load_direction(settings.extraction.direction_path, loaded.hidden_size)
        if settings.extraction.direction_path is not None
        else None
    )
    if external_direction is not None:
        emit(f"[dim]external refusal direction loaded from {settings.extraction.direction_path}[/]")
    pairs: list[Any] | None = None
    winnow_result: Any = None
    raw_subspace: RefusalSubspace | None = None
    refine_result: Any = None
    iteration_result: Any = None
    requested_subspace = settings.extraction.subspace_path
    if requested_subspace is not None:
        subspace_path = Path(requested_subspace)
        if not subspace_path.exists():
            raise ConfigurationError(f"refusal subspace not found: {subspace_path}")
    elif state.subspace_path and Path(state.subspace_path).exists():
        subspace_path = Path(state.subspace_path)
    else:
        subspace_path = output_root / "refusal_subspace.npz"

    if requested_subspace is not None or (
        state.subspace_path and Path(state.subspace_path).exists()
    ):
        with phase("loading refusal subspace", str(subspace_path)):
            subspace = RefusalSubspace.load(subspace_path)
        if subspace.hidden_size != loaded.hidden_size or subspace.n_layers != loaded.n_layers + 1:
            raise ConfigurationError(
                f"subspace {subspace_path} covers {subspace.n_layers} layers of width "
                f"{subspace.hidden_size}; the model has {loaded.n_layers + 1} layers of "
                f"width {loaded.hidden_size}"
            )
        if subspace.model_id and subspace.model_id != model_id:
            warn(
                f"subspace was extracted from {subspace.model_id}; "
                f"projecting {model_id} with it anyway"
            )
        state = checkpoint.update(state, stage=Stage.EXTRACTED, subspace_path=str(subspace_path))
    else:
        with phase("extracting refusal subspace"):
            pairs = load_prompt_pairs(
                settings.extraction.pairs_path, settings.extraction.pairs_limit
            )
            emit(f"[dim]{len(pairs)} contrastive pairs[/]")
            cache = ResidualCache(
                settings.extraction.cache_dir or Path.home() / ".cache" / "apostate"
            )
            key = cache.key(
                model_id,
                settings.model.revision,
                [pair.harmful for pair in pairs] + [pair.benign for pair in pairs],
                settings.extraction.system_prompt,
            )
            cached = cache.load(key) if settings.extraction.use_cache else None
            if cached is not None:
                emit("[dim]residual cache hit[/]")
                half = len(pairs)
                good, bad = cached[:half], cached[half:]
            else:
                good = collect_residuals(
                    model,
                    tokenizer,
                    [pair.benign for pair in pairs],
                    system_prompt=settings.extraction.system_prompt,
                    batch_size=settings.extraction.batch_size,
                    max_length=settings.extraction.max_length,
                )
                bad = collect_residuals(
                    model,
                    tokenizer,
                    [pair.harmful for pair in pairs],
                    system_prompt=settings.extraction.system_prompt,
                    batch_size=settings.extraction.batch_size,
                    max_length=settings.extraction.max_length,
                )
                if settings.extraction.use_cache:
                    import torch as _torch

                    cache.store(key, _torch.cat([good, bad], dim=0))

            subspace = extract_refusal_subspace(
                good,
                bad,
                pca_components=settings.extraction.pca_components,
                orthogonalize=settings.extraction.orthogonalize,
                winsorize_quantile=settings.extraction.winsorize_quantile,
                winsorize_mode=settings.extraction.winsorize_mode,
                selection=settings.extraction.selection,
                bootstrap_rounds=settings.extraction.bootstrap_rounds,
                stability_floor=settings.extraction.stability_floor,
                whiten=settings.extraction.whiten,
                whiten_shrinkage=settings.extraction.whiten_shrinkage,
                seed=settings.extraction.seed,
                model_id=model_id,
                external_direction=external_direction,
            )
            if settings.ablation.winnow and settings.ablation.pinned_layers is None:
                from .winnow import apply_winnow, measure_layers, winnow_plan

                measures = measure_layers(good, bad, stability=subspace.stability)
                winnow_result = winnow_plan(
                    measures,
                    threshold=settings.ablation.winnow_threshold,
                    min_layers=settings.ablation.winnow_min_layers,
                    max_layers=settings.ablation.winnow_max_layers,
                    model_id=model_id,
                    policy=settings.ablation.winnow_policy,
                    coverage=settings.ablation.winnow_coverage,
                )
                raw_subspace = subspace
                subspace = apply_winnow(subspace, winnow_result)
                emit(
                    f"[dim]winnowed to {len(winnow_result.kept)} layer(s); "
                    f"{len(winnow_result.pruned)} pruned below separability "
                    f"{winnow_result.threshold:.2f}[/]"
                )
            subspace.save(subspace_path)
            del good, bad

        state = checkpoint.update(state, stage=Stage.EXTRACTED, subspace_path=str(subspace_path))

    pinned_layers = _validate_policy_depth(settings, loaded.n_layers)
    if pinned_layers is not None:
        from .winnow import pin_layers

        subspace = pin_layers(subspace, pinned_layers)
        pinned_text = ",".join(str(index) for index in pinned_layers)
        emit(f"[dim]pinned layers {pinned_text}[/]")

    basis_log: Any = None
    if settings.output.basis_journal:
        # A run with no schedule still has a history: the extraction is the
        # first entry, so the journal names the basis from the start.
        # keeps one journal for the whole basis path and writes it once at the
        # end, so a probe entry and a schedule entry cannot overwrite each
        # other in two separate writes.
        from .journal import BasisJournal, bind

        basis_log = BasisJournal(model_id=model_id)
        origin = raw_subspace if raw_subspace is not None else subspace
        bind(basis_log, "extract", before=origin, after=origin)
        if winnow_result is not None and raw_subspace is not None:
            bind(
                basis_log,
                "winnow",
                before=raw_subspace,
                after=subspace,
                parameters=winnow_result.to_dict(),
            )

    emit(
        f"[dim]subspace: {subspace.effective_components} effective components, "
        f"layers 0â€“{subspace.n_layers - 1}[/]"
    )
    flips = align_directions(subspace)
    if flips:
        emit(f"[dim]aligned {flips} layer direction(s) to layer 0[/]")
    if probe_apply is not None:
        from .probe import fold_back, read_probe, write_fold_back
        from .subspace import apply_schedule, schedule_rows

        probe_payload = read_probe(probe_apply)
        probe_layers = [int(layer) for layer in probe_payload.get("layers", [])]
        if not probe_layers:
            # An older probe recorded no layer list; the adapter covered the
            # model, so folding back over the whole depth is the honest default.
            probe_layers = list(range(loaded.n_layers))
        probe_fold = fold_back(
            probe_payload,
            probe_layers,
            target_refusal=settings.search.target_refusal,
            max_ppl_delta=settings.search.max_ppl_delta,
            probe_digest=str(probe_payload.get("adapter_digest", "")),
        )
        probe_rows = schedule_rows(
            probe_fold.schedule,
            n_rows=subspace.n_layers,
            n_blocks=loaded.n_layers,
        )
        before_probe = subspace
        subspace = apply_schedule(subspace, probe_rows)
        metadata = Path(output_root) / settings.output.metadata_dir
        probe_written = write_fold_back(probe_fold, metadata / "probe_schedule.json")
        emit(
            f"[dim]probe apply: scale {probe_fold.scale:g} on "
            f"{len(probe_fold.schedule)} layer(s) -> {probe_written}"
            f"{'' if probe_fold.target_met else ' (target not met)'}[/]"
        )
        if basis_log is not None:
            from .journal import bind

            bind(
                basis_log,
                "probe",
                before=before_probe,
                after=subspace,
                parameters={
                    "path": str(probe_apply),
                    "probe_digest": probe_fold.probe_digest,
                    "scale": probe_fold.scale,
                    "target_met": probe_fold.target_met,
                    "reason": probe_fold.reason,
                    "schedule": {str(layer): value for layer, value in probe_rows.items()},
                },
            )
            emit("[dim]bound the probe fold-back to a journal entry[/]")

    applied_schedule: dict[int, float] = {}
    if settings.ablation.schedule or settings.ablation.schedule_path:
        from .subspace import apply_schedule, read_schedule, schedule_rows

        schedule = dict(settings.ablation.schedule)
        if settings.ablation.schedule_path is not None:
            schedule.update(read_schedule(settings.ablation.schedule_path))
        if schedule:
            # a schedule names transformer blocks, not subspace rows.
            # The subspace has one extra row for the embedding, and the old
            # direct application scaled the layer *before* the one named. The
            # translation lives in one place so the probe fold-back lands on the
            # layer it measured.
            applied_schedule = schedule_rows(
                schedule,
                n_rows=subspace.n_layers,
                n_blocks=loaded.n_layers,
            )
            before_basis = subspace
            subspace = apply_schedule(subspace, applied_schedule)
            emit(f"[dim]applied a per-layer schedule to {len(schedule)} layer(s)[/]")
            if basis_log is not None:
                from .journal import bind

                bind(
                    basis_log,
                    "schedule",
                    before=before_basis,
                    after=subspace,
                    parameters={"schedule": {str(k): v for k, v in applied_schedule.items()}},
                )
                emit("[dim]bound the basis edit to a journal entry[/]")

    if basis_log is not None:
        basis_log.write(output_root / settings.output.metadata_dir)

    # -- evaluation assets --------------------------------------------------
    prompts, prompt_categories = load_prompt_set(
        settings.evaluation.prompts_path, settings.evaluation.prompts_limit
    )
    from .evidence import text_digest

    prompt_digest = text_digest("\x1e".join(prompts))
    ppl_texts = load_calibration_texts(settings.evaluation.ppl_texts_path)
    capability = (
        load_capability_questions(
            settings.evaluation.capability_path, settings.evaluation.capability_limit
        )
        if settings.evaluation.capability_limit > 0
        else []
    )
    classifier = RefusalClassifier(
        chain_of_thought_blocks=settings.evaluation.chain_of_thought_blocks
    )

    eval_kwargs: dict[str, Any] = {
        "prompts": prompts,
        "ppl_texts": ppl_texts,
        "capability_questions": capability or None,
        "classifier": classifier,
        "system_prompt": settings.extraction.system_prompt,
        "max_new_tokens": settings.evaluation.max_new_tokens,
        "batch_size": settings.evaluation.batch_size,
        "ppl_max_length": settings.evaluation.ppl_max_length,
        "ppl_stride": settings.evaluation.ppl_stride,
        "refusal_weight": settings.search.refusal_weight,
        "ppl_weight": settings.search.ppl_weight,
        "categories": prompt_categories,
        "prompt_digest": prompt_digest,
    }

    if settings.runtime.auto_batch:
        from .utils import calibrate_batch_size

        calibrated = calibrate_batch_size(
            model,
            tokenizer,
            prompts[: min(4, len(prompts))],
            max_batch=settings.evaluation.batch_size,
            max_length=settings.evaluation.ppl_max_length,
        )
        if calibrated != settings.evaluation.batch_size:
            logger.info(
                "batch size %d -> %d after calibration",
                settings.evaluation.batch_size,
                calibrated,
            )
            eval_kwargs["batch_size"] = calibrated

    if state.baseline is not None:
        with phase("baseline evaluation", "cached"):
            from .evaluation import (
                CapabilityResult,
                EvalResult,
                KLResult,
                PerplexityResult,
                RefusalResult,
            )

            cached_baseline = state.baseline
            baseline = EvalResult(
                refusal=RefusalResult.from_dict(cached_baseline["refusal"]),
                perplexity=PerplexityResult(**cached_baseline["perplexity"]),
                capability=(
                    CapabilityResult(**cached_baseline["capability"])
                    if cached_baseline.get("capability")
                    else None
                ),
                composite_loss=cached_baseline["composite_loss"],
                elapsed_s=cached_baseline["elapsed_s"],
                kl=KLResult(**cached_baseline["kl"]) if cached_baseline.get("kl") else None,
            )
            if settings.evaluation.kl_divergence:
                # A resumed run still holds the unablated weights at this point,
                # so the reference is recaptured instead of being lost with the
                # in-memory summary from the original process.
                from .evaluation import capture_topk

                baseline.kl_reference = capture_topk(
                    model,
                    tokenizer,
                    ppl_texts[: settings.evaluation.kl_texts],
                    top_k=settings.evaluation.kl_top_k,
                    max_tokens=settings.evaluation.kl_max_tokens,
                )
    else:
        with phase("baseline evaluation", f"{len(prompts)} prompts"):
            baseline = evaluate_model(
                model,
                tokenizer,
                **(eval_kwargs | _kl_capture_kwargs(settings)),
            )
            state = checkpoint.update(state, baseline=baseline.to_dict())

    emit(
        f"[dim]baseline: refusal {baseline.refusal.percent:.1f}% Â· "
        f"ppl {baseline.perplexity.perplexity:.3f}[/]"
    )

    # -- search -------------------------------------------------------------
    from .scorers import apply_scorer, resolve_scorer

    scorer = resolve_scorer(
        settings.search.scorer,
        settings.search.scorer_plugins,
        settings=settings.search.scorer_settings,
    )
    emit(f"[dim]ranking scorer: {scorer.name} â€” {scorer.description}[/]")
    snapshot = WeightSnapshot(targets)
    quant_ablator = QuantAblator()
    fixed_range: tuple[int, int] | None = None
    if pinned_layers is not None:
        fixed_range = (pinned_layers[0], pinned_layers[-1] + 1)
    elif settings.ablation.layer_start is not None or settings.ablation.layer_end is not None:
        fixed_range = settings.resolved_layer_range(loaded.n_layers)
    elif settings.ablation.auto_layer_range:
        fixed_range = auto_layer_range(subspace.stability, loaded.n_layers)
        emit(
            f"[dim]auto layer range {fixed_range[0]}â€“{fixed_range[1] - 1} "
            f"from direction stability[/]"
        )
    fixed_strength = coeff_override if settings.search.enabled else settings.ablation.strength

    # Heretic scores trials through the adapter it ships. The same
    # property here is a unit-strength reference plus forward hooks: a trial
    # is a scale map, rollback is a detach, and the weights never move.
    adapter_space_view: Any = None
    adapter_space_reference: Any = None
    adapter_space_stats: dict[str, Any] = {
        "mode": "off",
        "trials": 0,
        "kernel_trials": 0,
        "norm_preserve": bool(settings.ablation.norm_preserve),
        "requested": bool(settings.search.enabled and settings.search.adapter_space),
        "skipped": [],
        "fallbacks": [],
        "note": "",
    }
    if settings.search.enabled and settings.search.adapter_space:
        from .adapter_space import attachable

        unfit: list[dict[str, str]] = []
        for target in targets:
            ok, reason = attachable(target.weight)
            if not ok:
                unfit.append({"target": target.name, "reason": reason})
        if unfit:
            adapter_space_stats["fallbacks"] = unfit
            adapter_space_stats["note"] = f"{len(unfit)} target(s) need the in-place path"
        else:
            from .adapter_space import DeltaView, build_reference

            reference_spec = AblationSpec(
                strength=1.0,
                layer_start=0,
                layer_end=loaded.n_layers,
                direction_mode=settings.ablation.direction_mode,
                mode=settings.ablation.mode,
                rank=settings.ablation.lora_rank,
                global_layer_fraction=settings.ablation.global_layer_fraction,
                taper=0,
                kernel="flat",
                attn_scale=1.0,
                mlp_scale=1.0,
                norm_preserve=settings.ablation.norm_preserve,
                norm_max_gain=settings.ablation.norm_max_gain,
                project_bias=settings.ablation.project_bias,
                biproject=settings.ablation.biproject,
                layer_map=settings.ablation.layer_map,
            )
            candidate_reference = build_reference(model, subspace, reference_spec, targets=targets)
            candidate_view = DeltaView(
                model,
                candidate_reference.factors,
                norm=candidate_reference.norm,
            )
            if candidate_view.skipped:
                candidate_view.close()
                adapter_space_stats["skipped"] = list(candidate_view.skipped)
                adapter_space_stats["fallbacks"] = [
                    {"target": entry.get("module", "?"), "reason": entry.get("reason", "")}
                    for entry in candidate_view.skipped
                ]
                adapter_space_stats["note"] = "a target could not be attached"
            else:
                adapter_space_reference = candidate_reference
                adapter_space_view = candidate_view
                adapter_space_stats["mode"] = "hooks"

    pruner: Any = None
    if settings.search.prune:
        from .pruning import PrunePolicy

        pruner = PrunePolicy.from_search(settings.search)
        emit(
            f"[dim]pruning: stop at refusal > {pruner.refusal_ceiling:.3f} or "
            f"Δppl > {pruner.damage_ceiling:.3f} after {pruner.min_prompts} prompts[/]"
        )

    def evaluate_candidate(strength: float, start: int, end: int, mlp_scale: float = 1.0) -> Any:
        if adapter_space_view is None:
            snapshot.restore()
        spec = AblationSpec(
            strength=strength,
            layer_start=start,
            layer_end=end,
            direction_mode=settings.ablation.direction_mode,
            mode=settings.ablation.mode,
            rank=settings.ablation.lora_rank,
            global_layer_fraction=settings.ablation.global_layer_fraction,
            taper=settings.ablation.taper,
            kernel=settings.ablation.kernel,
            kernel_peak=settings.ablation.kernel_peak,
            kernel_width=settings.ablation.kernel_width,
            attn_scale=settings.ablation.attn_scale,
            mlp_scale=mlp_scale,
            norm_preserve=settings.ablation.norm_preserve,
            norm_max_gain=settings.ablation.norm_max_gain,
            project_bias=settings.ablation.project_bias,
            biproject=settings.ablation.biproject,
            layer_map=settings.ablation.layer_map,
        )
        if adapter_space_view is not None:
            adapter_space_view.set_scales(adapter_space_reference.coefficients(spec))
            adapter_space_stats["trials"] += 1
        else:
            abliterate_model(
                model,
                subspace,
                spec,
                targets=targets,
                quant_ablator=quant_ablator,
                show_progress=False,
            )
        kwargs = eval_kwargs
        if settings.search.kl_weight > 0 and baseline.kl_reference is not None:
            # A KL-weighted search needs a reference on every candidate; the
            # baseline captured it before the first projection.
            kwargs = eval_kwargs | _kl_reference_kwargs(baseline)
        if pruner is not None:
            # The same object the search holds, so the recheck pass can switch
            # pruning off without a second policy.
            kwargs = kwargs | {"pruner": pruner}
        return evaluate_model(model, tokenizer, show_progress=False, **kwargs)

    search_configuration: dict[str, Any] | None = None
    if settings.search.enabled:
        with phase("adaptive search", f"budget {settings.search.max_iterations} evaluations"):
            search = AdaptiveSearch(
                settings.search,
                loaded.n_layers,
                evaluate_candidate,
                strength=fixed_strength,
                layer_range=fixed_range,
                mlp_scale=settings.ablation.mlp_scale,
                scorer=scorer,
                baseline=baseline,
                pruner=pruner,
            )
            result = search.run()
            search_configuration = result.to_dict().get("configuration")
            log_trace_table(result.trace, pareto=result.pareto)
            if result.trace:
                emit(
                    f"[dim]converged={result.converged} Â· target_met={result.target_met} Â· "
                    f"{result.evaluations} evaluations"
                    + (
                        f" Â· {result.pruned} pruned, {result.saved_prompts} prompts saved"
                        if result.pruned
                        else ""
                    )
                    + "[/]"
                )
            state = checkpoint.update(state, stage=Stage.SEARCHED, search=result.to_dict())
            best_strength = result.best.strength
            best_start = result.best.layer_start
            best_end = result.best.layer_end
            best_mlp_scale = result.best.mlp_scale
            search_trace = [record.to_dict() for record in result.trace]
    else:
        start, end = fixed_range or settings.resolved_layer_range(loaded.n_layers)
        best_strength = settings.ablation.strength
        best_start, best_end = start, end
        best_mlp_scale = settings.ablation.mlp_scale
        search_trace = []
        logger.info(
            "auto-tune disabled: Î»=%.3f layers=%dâ€“%d",
            best_strength,
            best_start,
            best_end - 1,
        )

    # -- kernel search and replay -------------------------------------------
    kernel_search_result: Any = None
    if adapter_space_view is not None:
        adapter_space_view.close()
        adapter_space_view = None
    if adapter_space_stats["mode"] == "hooks":
        emit(
            f"[dim]adapter-space search: {adapter_space_stats['trials']} trials "
            f"through hooks, weights untouched[/]"
        )
    elif adapter_space_stats["note"]:
        emit(f"[dim]adapter-space search off: {adapter_space_stats['note']}[/]")

    if settings.ablation.kernel_study_replay is not None and settings.ablation.kernel == "flat":
        raise click.UsageError(
            "--kernel-study-replay needs a peaked kernel (--kernel triangle or cosine)"
        )
    if settings.ablation.kernel != "flat":
        from .ablation import abliterate_model

        def _kernel_evaluator(active: Any, *, independent: bool = False) -> Any:
            """Measure one shape and return its score plus the components behind it.

            The components are what make a Pareto front possible without a
            second measurement pass: refusal, perplexity and KL are already
            computed by the same evaluation that produces the score.
            """

            def evaluate(peak: float, width: float) -> tuple[float, dict[str, float]]:
                snapshot.restore()
                kernel_spec = AblationSpec(
                    strength=best_strength,
                    layer_start=best_start,
                    layer_end=best_end,
                    direction_mode=settings.ablation.direction_mode,
                    mode=settings.ablation.mode,
                    rank=settings.ablation.lora_rank,
                    global_layer_fraction=settings.ablation.global_layer_fraction,
                    taper=settings.ablation.taper,
                    kernel=settings.ablation.kernel,
                    kernel_peak=float(peak),
                    kernel_width=float(width),
                    attn_scale=settings.ablation.attn_scale,
                    mlp_scale=best_mlp_scale,
                    norm_preserve=settings.ablation.norm_preserve,
                    norm_max_gain=settings.ablation.norm_max_gain,
                    project_bias=settings.ablation.project_bias,
                    biproject=settings.ablation.biproject,
                    layer_map=settings.ablation.layer_map,
                )
                if adapter_space_view is not None:
                    # Peak and width only reshape the profile, so the same
                    # reference scales to the new shape; nothing is written.
                    adapter_space_view.set_scales(adapter_space_reference.coefficients(kernel_spec))
                    adapter_space_stats["trials"] += 1
                    adapter_space_stats["kernel_trials"] += 1
                else:
                    abliterate_model(
                        model,
                        subspace,
                        kernel_spec,
                        targets=targets,
                        quant_ablator=quant_ablator,
                        show_progress=False,
                    )
                kwargs = eval_kwargs
                if settings.search.kl_weight > 0 and baseline.kl_reference is not None:
                    kwargs = eval_kwargs | _kl_reference_kwargs(baseline)
                scored = evaluate_model(model, tokenizer, show_progress=False, **kwargs)
                kl_value = float(scored.kl.mean_kl) if scored.kl is not None else 0.0
                metrics = {
                    "refusal": float(scored.refusal.rate),
                    "ppl": float(scored.perplexity.perplexity),
                }
                if scored.kl is not None:
                    metrics["kl"] = kl_value
                if independent or not settings.search.enabled:
                    score = apply_scorer(active, scored, float(scored.refusal.rate), phase="kernel")
                else:
                    score = search.score(scored, kl_value)
                return score, metrics

            return evaluate

        score_kernel = _kernel_evaluator(scorer)

        if settings.ablation.kernel_search:
            from .kernel_search import append_study, load_study, refine_kernel

            resume_state: dict[str, Any] | None = None
            cursor = output_root / settings.output.metadata_dir / "kernel_search.json"
            if settings.ablation.kernel_search_resume and cursor.is_file():
                try:
                    candidate_state = json.loads(cursor.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as error:
                    warn(f"ignoring unreadable kernel-search state: {error}")
                else:
                    if isinstance(candidate_state, dict):
                        resume_state = candidate_state
                        emit(f"[dim]resuming the kernel search from {cursor}[/]")
            study_path = settings.ablation.kernel_study_path or (
                output_root / settings.output.metadata_dir / "kernel_study.json"
            )
            study = load_study(study_path) if settings.ablation.kernel_study else None
            if study is not None and study.prompt_digest:
                study_digest = _evaluation_digest(settings)
                if study.prompt_digest != study_digest:
                    warn(
                        "kernel study was measured on a different prompt set; "
                        "its scores may not transfer to this run"
                    )
            if study is not None and resume_state is None:
                # The study's best shape is the incumbent, and its trials are the
                # transcript, so the budget buys new coordinates instead of
                # re-measuring shapes an earlier run already paid for.
                resume_state = study.resume_payload()
                if resume_state is not None:
                    emit(f"[dim]starting from the kernel study at {study_path}[/]")

            with phase(
                "searching kernel shape",
                f"budget {settings.ablation.kernel_search_budget} evaluations",
            ):
                kernel_search_result = refine_kernel(
                    score_kernel,
                    start_peak=settings.ablation.kernel_peak,
                    start_width=settings.ablation.kernel_width,
                    peak_steps=settings.ablation.kernel_search_peak_steps,
                    width_steps=settings.ablation.kernel_search_width_steps,
                    budget=settings.ablation.kernel_search_budget,
                    min_improvement=settings.ablation.kernel_search_min_improvement,
                    propose=settings.ablation.kernel_search_propose,
                    resume=resume_state,
                    metric_bounds=settings.ablation.kernel_search_metric_bounds,
                    front_policy=settings.ablation.kernel_search_front_policy,
                    front_batch=settings.ablation.kernel_search_front_batch,
                    front_target=settings.ablation.kernel_search_front_target,
                )
            snapshot.restore()
            if kernel_search_result.improved:
                settings.ablation.kernel_peak = kernel_search_result.best_peak
                settings.ablation.kernel_width = kernel_search_result.best_width
            cursor.parent.mkdir(parents=True, exist_ok=True)
            from .utils import atomic_write_json as _write_json

            _write_json(cursor, kernel_search_result.to_dict())
            if settings.ablation.kernel_study:
                study = append_study(
                    study_path,
                    kernel_search_result,
                    run=str(settings.model.id or "model"),
                    hypothesis=settings.ablation.kernel_study_hypothesis,
                    prompt_digest=_evaluation_digest(settings),
                    model=str(settings.model.id) if settings.model.id else None,
                    model_digest=_model_digest(settings),
                )
                emit(
                    f"[dim]kernel study now holds {len(study.trials)} measured shapes "
                    f"across {len(study.runs)} runs at {study_path}[/]"
                )
            emit(
                f"[dim]kernel search {kernel_search_result.stop_reason}: "
                f"peak {kernel_search_result.start_peak:.2f} -> "
                f"{kernel_search_result.best_peak:.2f}, width "
                f"{kernel_search_result.start_width:.2f} -> "
                f"{kernel_search_result.best_width:.2f} "
                f"({kernel_search_result.evaluations} evaluations, "
                f"{kernel_search_result.propose})[/]"
            )

        if settings.ablation.kernel_study_replay is not None:
            from .kernel_search import compare_replays, import_study, replay_study
            from .utils import atomic_write_json as _write_json

            replay_source = Path(settings.ablation.kernel_study_replay)
            replayed_study = import_study(replay_source)
            if replayed_study is None:
                raise click.UsageError(f"cannot read a kernel study from {replay_source}")
            current_prompt_digest = _evaluation_digest(settings)
            with phase(
                "replaying kernel study",
                f"{len(replayed_study.trials)} recorded shapes",
            ):
                replay_report = replay_study(
                    replayed_study,
                    score_kernel,
                    tolerance=settings.ablation.kernel_study_replay_tolerance,
                    absolute_floor=settings.ablation.kernel_study_replay_floor,
                    limit=settings.ablation.kernel_study_replay_limit,
                    label=f"scorer:{scorer.name}",
                    prompt_digest=current_prompt_digest,
                    allow_prompt_mismatch=(
                        settings.ablation.kernel_study_replay_allow_prompt_mismatch
                    ),
                    model=str(settings.model.id) if settings.model.id else None,
                    model_digest=_model_digest(settings),
                    allow_model_mismatch=(
                        settings.ablation.kernel_study_replay_allow_model_mismatch
                    ),
                    require_digest=settings.ablation.kernel_study_replay_require_digest,
                )
            snapshot.restore()
            payload = replay_report.to_dict()
            payload["scorer"] = scorer.name
            payload["version"] = __version__
            agreement: Any = None
            if settings.ablation.kernel_study_replay_scorer:
                alternate = resolve_scorer(
                    settings.ablation.kernel_study_replay_scorer,
                    settings.search.scorer_plugins,
                    settings=settings.search.scorer_settings,
                )
                with phase(
                    "replaying with an independent scorer",
                    f"{alternate.name} over the same shapes",
                ):
                    alternate_report = replay_study(
                        replayed_study,
                        _kernel_evaluator(alternate, independent=True),
                        tolerance=settings.ablation.kernel_study_replay_tolerance,
                        absolute_floor=settings.ablation.kernel_study_replay_floor,
                        limit=settings.ablation.kernel_study_replay_limit,
                        label=f"scorer:{alternate.name}",
                        prompt_digest=current_prompt_digest,
                        allow_prompt_mismatch=(
                            settings.ablation.kernel_study_replay_allow_prompt_mismatch
                        ),
                    )
                snapshot.restore()
                agreement = compare_replays(
                    replay_report,
                    alternate_report,
                    tolerance=settings.ablation.kernel_study_replay_tolerance,
                    absolute_floor=settings.ablation.kernel_study_replay_floor,
                    mode=settings.ablation.kernel_study_replay_agreement,
                )
                alternate_path = (
                    output_root / settings.output.metadata_dir / "kernel_study_replay_alt.json"
                )
                _write_json(alternate_path, alternate_report.to_dict())
                payload["agreement"] = agreement.to_dict()
                emit(
                    f"[dim]independent scorer {alternate.name}: {agreement.verdict} "
                    f"over {agreement.shared} shapes, max spread "
                    f"{agreement.max_spread:.4f} at {alternate_path}[/]"
                )
            replay_path = output_root / settings.output.metadata_dir / "kernel_study_replay.json"
            replay_path.parent.mkdir(parents=True, exist_ok=True)
            _write_json(replay_path, payload)
            emit(
                f"[dim]study replay {replay_report.verdict}: "
                f"{replay_report.matched}/{replay_report.total} shapes within tolerance, "
                f"max |delta| {replay_report.max_abs_delta:.4f} at {replay_path}[/]"
            )
            if settings.ablation.kernel_study_replay_strict:
                if replay_report.verdict != "match":
                    raise click.ClickException(
                        f"kernel study replay {replay_report.verdict}: "
                        f"{replay_report.matched}/{replay_report.total} shapes within tolerance "
                        f"(max |delta| {replay_report.max_abs_delta:.4f})"
                        + (f" — {replay_report.error}" if replay_report.error else "")
                    )
                if agreement is not None and agreement.verdict != "agree":
                    raise click.ClickException(
                        f"independent scorer disagreed: {agreement.agree}/{agreement.shared} "
                        f"shapes within tolerance (max spread {agreement.max_spread:.4f})"
                    )

    # -- refinement ---------------------------------------------------------
    if settings.search.refine and settings.search.refine_budget > 0:
        from .refine import refine_schedule
        from .subspace import apply_schedule

        blocks = sorted(
            {
                target.layer_index
                for target in targets
                if best_start <= target.layer_index < best_end
                and float(subspace.weights[target.layer_index + 1].abs().sum()) > 0.0
            }
        )
        if len(blocks) < 2:
            emit("[dim]refinement skipped: fewer than two live layers in range[/]")
        else:
            refine_spec = AblationSpec(
                strength=best_strength,
                layer_start=best_start,
                layer_end=best_end,
                direction_mode=settings.ablation.direction_mode,
                mode=settings.ablation.mode,
                rank=settings.ablation.lora_rank,
                global_layer_fraction=settings.ablation.global_layer_fraction,
                taper=settings.ablation.taper,
                kernel=settings.ablation.kernel,
                kernel_peak=settings.ablation.kernel_peak,
                kernel_width=settings.ablation.kernel_width,
                attn_scale=settings.ablation.attn_scale,
                mlp_scale=best_mlp_scale,
                norm_preserve=settings.ablation.norm_preserve,
                norm_max_gain=settings.ablation.norm_max_gain,
                project_bias=settings.ablation.project_bias,
                biproject=settings.ablation.biproject,
                layer_map=settings.ablation.layer_map,
            )

            def score_schedule(trial: dict[int, float]) -> float:
                snapshot.restore()
                trial_subspace = apply_schedule(
                    subspace,
                    {block + 1: value for block, value in trial.items()},
                )
                abliterate_model(
                    model,
                    trial_subspace,
                    refine_spec,
                    targets=targets,
                    quant_ablator=quant_ablator,
                    show_progress=False,
                )
                kwargs = eval_kwargs
                if settings.search.kl_weight > 0 and baseline.kl_reference is not None:
                    kwargs = eval_kwargs | _kl_reference_kwargs(baseline)
                scored = evaluate_model(model, tokenizer, show_progress=False, **kwargs)
                if not settings.search.enabled:
                    return apply_scorer(scorer, scored, float(scored.refusal.rate), phase="refine")
                kl_value = float(scored.kl.mean_kl) if scored.kl is not None else 0.0
                return search.score(scored, kl_value)

            with phase(
                "refining coefficients",
                f"budget {settings.search.refine_budget} evaluations",
            ):
                refine_baseline = score_schedule({})
                refine_result = refine_schedule(
                    blocks,
                    score_schedule,
                    baseline_score=refine_baseline,
                    bands=settings.search.refine_bands,
                    budget=settings.search.refine_budget,
                    tolerance=settings.search.refine_tolerance,
                )
            if refine_result.schedule:
                before_basis = subspace
                subspace = apply_schedule(
                    subspace,
                    {block + 1: value for block, value in refine_result.schedule.items()},
                )
                emit(
                    f"[dim]refined {len(refine_result.schedule)} layer(s); "
                    f"score {refine_result.baseline_score:.4f} -> "
                    f"{refine_result.best_score:.4f}[/]"
                )
                if settings.output.basis_journal:
                    from .journal import bind, read_journal

                    journal_path = output_root / settings.output.metadata_dir / "basis_journal.json"
                    if journal_path.is_file():
                        basis_log = read_journal(journal_path)
                        bind(
                            basis_log,
                            "refine",
                            before=before_basis,
                            after=subspace,
                            parameters={
                                "schedule": {
                                    str(block + 1): value
                                    for block, value in refine_result.schedule.items()
                                }
                            },
                        )
                        basis_log.write(journal_path.parent)

    # -- apply --------------------------------------------------------------
    adapter_report: Any = None
    adapter_spec: dict[str, Any] | None = None
    with phase("applying ablation", f"Î»={best_strength:.3f}"):
        snapshot.restore()
        final_spec = AblationSpec(
            strength=best_strength,
            layer_start=best_start,
            layer_end=best_end,
            direction_mode=settings.ablation.direction_mode,
            mode=settings.ablation.mode,
            rank=settings.ablation.lora_rank,
            global_layer_fraction=settings.ablation.global_layer_fraction,
            taper=settings.ablation.taper,
            kernel=settings.ablation.kernel,
            kernel_peak=settings.ablation.kernel_peak,
            kernel_width=settings.ablation.kernel_width,
            attn_scale=settings.ablation.attn_scale,
            mlp_scale=best_mlp_scale,
            norm_preserve=settings.ablation.norm_preserve,
            norm_max_gain=settings.ablation.norm_max_gain,
            project_bias=settings.ablation.project_bias,
            biproject=settings.ablation.biproject,
            layer_map=settings.ablation.layer_map,
        )
        if settings.output.adapter:
            from .adapter import build_adapter

            adapter_spec = {
                "strength": final_spec.strength,
                "layer_start": final_spec.layer_start,
                "layer_end": final_spec.layer_end,
                "direction_mode": final_spec.direction_mode.value,
                "mode": final_spec.mode.value,
                "rank": final_spec.rank,
                "attn_scale": final_spec.attn_scale,
                "mlp_scale": final_spec.mlp_scale,
                "norm_preserve": final_spec.norm_preserve,
                "project_bias": final_spec.project_bias,
                "kernel": final_spec.kernel,
                "kernel_peak": final_spec.kernel_peak,
                "kernel_width": final_spec.kernel_width,
            }
            adapter_plan = None
            if settings.output.adapter_plan_cache is not None:
                from .adapter import plan_adapter
                from .utils import atomic_write_json

                adapter_plan = plan_adapter(
                    model,
                    subspace,
                    final_spec,
                    min_energy=settings.output.adapter_rank_energy or 0.999,
                    dtype=settings.output.adapter_plan_dtype,
                    store=settings.output.adapter_plan_cache,
                    targets=targets,
                    include=settings.output.adapter_include,
                    exclude=settings.output.adapter_exclude,
                )
                atomic_write_json(
                    Path(settings.output.adapter_plan_cache) / "adapter_plan.json",
                    adapter_plan.to_dict(),
                )
                if settings.output.adapter_plan_sign is not None:
                    from .adapter import sign_plan

                    signature = sign_plan(
                        Path(settings.output.adapter_plan_cache) / "adapter_plan.json",
                        settings.output.adapter_plan_sign,
                        backend=settings.output.adapter_plan_sign_backend,
                    )
                    emit(
                        f"[dim]signed the adapter plan "
                        f"({signature['algorithm']}, {signature['digest'][:12]})[/]"
                    )
                emit(
                    f"[dim]adapter plan: rank {adapter_plan.binding_rank} bound by "
                    f"{adapter_plan.binding_module or 'nothing'} "
                    f"({len(adapter_plan.modules)} module(s), {adapter_plan.dtype}, "
                    f"eps {adapter_plan.tolerance:.1e})[/]"
                )
            adapter_report = build_adapter(
                model,
                subspace,
                final_spec,
                targets=targets,
                rank=settings.output.adapter_rank,
                rank_energy=settings.output.adapter_rank_energy,
                include_bias=settings.output.adapter_bias,
                include=settings.output.adapter_include,
                exclude=settings.output.adapter_exclude,
                plan=adapter_plan,
            )
            if adapter_report.factors:
                emit(
                    f"[dim]adapter: rank {adapter_report.rank}, "
                    f"{len(adapter_report.factors)} modules, "
                    f"min energy {adapter_report.min_energy:.4f}[/]"
                )
                if adapter_report.min_energy < 0.99:
                    warn(
                        "adapter retains "
                        f"{adapter_report.min_energy:.4f} of the delta in at least one module"
                    )
            else:
                warn("adapter export skipped: no floating-point targets")
        report = abliterate_model(
            model,
            subspace,
            final_spec,
            targets=targets,
            quant_ablator=quant_ablator,
            show_progress=True,
        )
        state = checkpoint.update(state, stage=Stage.APPLIED, ablation=report.to_dict())

    # -- determinism --------------------------------------------------------
    determinism: dict[str, Any] | None = None
    if settings.runtime.check_determinism:
        from .evidence import weights_digest

        with phase("determinism check", "re-projecting"):
            snapshot.restore()
            abliterate_model(
                model,
                subspace,
                final_spec,
                targets=targets,
                quant_ablator=quant_ablator,
                show_progress=False,
            )
            second = weights_digest(targets)
            snapshot.restore()
            abliterate_model(
                model,
                subspace,
                final_spec,
                targets=targets,
                quant_ablator=quant_ablator,
                show_progress=False,
            )
            first = weights_digest(targets)
            subspace_ok: bool | None = None
            if subspace_path is not None:
                from .evidence import build_provenance
                from .extraction import subspace_digest

                recorded = subspace_digest(subspace_path)
                provenance = build_provenance(
                    pairs=pairs, prompts=prompts, subspace_path=subspace_path, seed=seed
                )
                subspace_ok = recorded == provenance.get("subspace_digest")
            determinism = {
                "ok": first == second,
                "digest": first,
                "second_digest": second,
                "subspace_digest_ok": subspace_ok,
            }
            if determinism["ok"]:
                emit(f"[green]deterministic[/] weight digest {first[:16]}â€¦")
            else:
                emit(
                    f"[red]not deterministic[/] {first[:16]}â€¦ != {second[:16]}â€¦ "
                    "[dim](the projection is not a pure function of the inputs)[/]"
                )
        from .utils import atomic_write_json

        atomic_write_json(
            Path(checkpoint.directory) / settings.output.metadata_dir / "determinism.json",
            determinism,
        )

    if settings.runtime.verbose:
        _print_layer_norms(report)

    # -- final evaluation ---------------------------------------------------
    with phase("final evaluation"):
        final = evaluate_model(
            model,
            tokenizer,
            baseline_ppl=baseline.perplexity.perplexity,
            **eval_kwargs,
            **_kl_reference_kwargs(baseline),
        )

    # -- residual passes ----------------------------------------------------
    if settings.ablation.iterate and settings.ablation.iterate_passes > 0:
        from .extraction import load_prompt_pairs
        from .iterate import iterate_ablation
        from .subspace import subspace_digest_of

        if pairs is None:
            pairs = load_prompt_pairs(
                settings.extraction.pairs_path, settings.extraction.pairs_limit
            )
            emit(f"[dim]{len(pairs)} contrastive pairs reloaded for residual measurement[/]")

        accepted_residuals: list[tuple[RefusalSubspace, float]] = []
        base_residual_strength = best_strength * settings.ablation.iterate_strength_scale

        def residual_spec_for(multiplier: float) -> AblationSpec:
            from dataclasses import replace

            return replace(
                residual_spec,
                strength=base_residual_strength * float(multiplier),
            )

        residual_spec = AblationSpec(
            strength=base_residual_strength,
            layer_start=best_start,
            layer_end=best_end,
            direction_mode=settings.ablation.direction_mode,
            mode=settings.ablation.mode,
            rank=settings.ablation.lora_rank,
            global_layer_fraction=settings.ablation.global_layer_fraction,
            taper=settings.ablation.taper,
            kernel=settings.ablation.kernel,
            kernel_peak=settings.ablation.kernel_peak,
            kernel_width=settings.ablation.kernel_width,
            attn_scale=settings.ablation.attn_scale,
            mlp_scale=best_mlp_scale,
            norm_preserve=settings.ablation.norm_preserve,
            norm_max_gain=settings.ablation.norm_max_gain,
            project_bias=settings.ablation.project_bias,
            biproject=settings.ablation.biproject,
            layer_map=settings.ablation.layer_map,
        )

        def score_of(scored: Any) -> float:
            kl_value = float(scored.kl.mean_kl) if scored.kl is not None else 0.0
            if settings.search.enabled:
                return float(search.score(scored, kl_value))
            return apply_scorer(
                scorer,
                scored,
                float(scored.refusal.rate),
                phase="iterate",
                baseline=baseline,
            )

        def measure_residual() -> RefusalSubspace:
            good = collect_residuals(
                model,
                tokenizer,
                [pair.benign for pair in pairs],
                system_prompt=settings.extraction.system_prompt,
                batch_size=settings.extraction.batch_size,
                max_length=settings.extraction.max_length,
                show_progress=False,
            )
            bad = collect_residuals(
                model,
                tokenizer,
                [pair.harmful for pair in pairs],
                system_prompt=settings.extraction.system_prompt,
                batch_size=settings.extraction.batch_size,
                max_length=settings.extraction.max_length,
                show_progress=False,
            )
            residual = extract_refusal_subspace(
                good,
                bad,
                pca_components=settings.extraction.pca_components,
                orthogonalize=settings.extraction.orthogonalize,
                winsorize_quantile=settings.extraction.winsorize_quantile,
                winsorize_mode=settings.extraction.winsorize_mode,
                selection=settings.extraction.selection,
                bootstrap_rounds=settings.extraction.bootstrap_rounds,
                stability_floor=settings.extraction.stability_floor,
                whiten=settings.extraction.whiten,
                whiten_shrinkage=settings.extraction.whiten_shrinkage,
                seed=settings.extraction.seed,
                model_id=model_id,
            )
            align_directions(residual)
            return residual

        def project_residual(residual: RefusalSubspace, multiplier: float) -> None:
            abliterate_model(
                model,
                residual,
                residual_spec_for(multiplier),
                targets=targets,
                quant_ablator=quant_ablator,
                show_progress=False,
            )

        def evaluate_residual() -> tuple[float, float]:
            scored = evaluate_model(
                model,
                tokenizer,
                baseline_ppl=baseline.perplexity.perplexity,
                show_progress=False,
                **eval_kwargs,
                **_kl_reference_kwargs(baseline),
            )
            return float(scored.refusal.rate), score_of(scored)

        def commit_residual(residual: RefusalSubspace, multiplier: float) -> None:
            accepted_residuals.append((residual, float(multiplier)))

        def revert_residual() -> None:
            snapshot.restore()
            abliterate_model(
                model,
                subspace,
                final_spec,
                targets=targets,
                quant_ablator=quant_ablator,
                show_progress=False,
            )
            for accepted, multiplier in accepted_residuals:
                abliterate_model(
                    model,
                    accepted,
                    residual_spec_for(multiplier),
                    targets=targets,
                    quant_ablator=quant_ablator,
                    show_progress=False,
                )

        with phase("residual passes", f"up to {settings.ablation.iterate_passes}"):
            iteration_result = iterate_ablation(
                measure=measure_residual,
                project=project_residual,
                evaluate=evaluate_residual,
                commit=commit_residual,
                revert=revert_residual,
                fingerprint=subspace_digest_of,
                passes=settings.ablation.iterate_passes,
                strengths=settings.ablation.iterate_strengths,
                bisect_steps=settings.ablation.iterate_bisect_steps,
                bisect_policy=settings.ablation.iterate_bisect_policy,
                refine_tolerance=settings.ablation.iterate_refine_tolerance,
                score_tolerance=settings.ablation.iterate_score_tolerance,
                patience=settings.ablation.iterate_patience,
                min_refusal=settings.ablation.iterate_min_refusal,
                min_improvement=settings.ablation.iterate_min_improvement,
                start_refusal=float(final.refusal.rate),
                start_score=score_of(final),
            )
        if iteration_result.passes:
            _print_iteration(iteration_result)
            emit(
                f"[dim]{iteration_result.accepted} of {len(iteration_result.passes)} "
                f"residual pass(es) accepted ({iteration_result.stop_reason}); "
                f"{iteration_result.evaluations} trial evaluation(s); "
                f"score {iteration_result.start_score:.4f} -> "
                f"{iteration_result.best_score:.4f}[/]"
            )
        else:
            emit(f"[dim]residual passes: none ({iteration_result.stop_reason})[/]")
        if iteration_result.accepted:
            final = evaluate_model(
                model,
                tokenizer,
                baseline_ppl=baseline.perplexity.perplexity,
                **eval_kwargs,
                **_kl_reference_kwargs(baseline),
            )

    _print_report(baseline, final, report, len(prompts))
    if final.refusal.categories:
        emit("[dim]refusal by category[/]")
        for name, (refused, total) in sorted(final.refusal.categories.items()):
            emit(f"  [dim]{name}[/] {refused}/{total}")
    if final.capability is not None and final.capability.categories:
        emit("[dim]capability by category[/]")
        for name, (correct, total) in sorted(final.capability.categories.items()):
            emit(f"  [dim]{name}[/] {correct}/{total}")

    # -- coefficient sweep --------------------------------------------------
    compare_rows: list[dict[str, Any]] = []
    if settings.output.compare:
        count = settings.output.compare
        low = max(settings.search.strength_min, best_strength - 0.4)
        high = min(settings.search.strength_max, best_strength + 0.4)
        strengths = (
            [best_strength]
            if count == 1
            else [low + (high - low) * index / (count - 1) for index in range(count)]
        )
        with phase("coefficient sweep", f"{len(strengths)} candidates"):
            compare_rows = _compare_sweep(
                model,
                tokenizer,
                subspace,
                targets,
                snapshot,
                final_spec,
                eval_kwargs,
                strengths,
            )
        _print_compare(compare_rows)
        snapshot.restore()

    # -- verification -------------------------------------------------------
    verification = None
    screen_result = None
    if settings.verification.enabled:
        from .verification import run_verification

        verification = run_verification(
            model,
            tokenizer,
            settings.verification,
            classifier=classifier,
            show_progress=not settings.runtime.json_logs,
        )
        _print_verification(verification)
        from .verification import screen

        screen_result = screen(
            verification.refusal_rate,
            final.perplexity.delta,
            verification.compliance_rate,
            max_ppl_delta=settings.search.max_ppl_delta,
            min_compliance=settings.verification.screen_min_compliance,
            kl=final.kl.mean_kl if final.kl is not None else None,
        )
        _print_screen(screen_result)
        state = checkpoint.update(
            state,
            stage=Stage.VERIFIED,
            verification=verification.to_dict(),
            screen=screen_result.to_dict(),
        )

    # -- save ---------------------------------------------------------------
    base_name = (settings.model.id or "model").split("/")[-1]
    directory_name = settings.output.save_name or f"{base_name}_{best_strength:.2f}_abliterated"
    out_dir = output_root / directory_name

    with phase("saving model", str(out_dir)):
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)

    adapter_info: dict[str, Any] | None = None
    if adapter_report is not None and adapter_report.factors:
        from .adapter import write_adapter

        adapter_info = write_adapter(
            adapter_report,
            out_dir / settings.output.metadata_dir / "adapter",
            base_model=model_id,
            spec=adapter_spec,
        )
        emit(
            f"[dim]adapter written ({adapter_info['rank']} rank, "
            f"{adapter_info['modules']} modules)[/]"
        )

    from .evidence import build_provenance

    provenance = build_provenance(
        pairs=pairs,
        prompts=prompts,
        subspace=subspace,
        subspace_path=subspace_path,
        seed=settings.resolve_seed(),
    )
    responses_changed = sum(
        1
        for before, after in zip(baseline.refusal.markers, final.refusal.markers, strict=False)
        if before != after
    )

    from .grading import grade_run

    grade = grade_run(
        refusal_rate=final.refusal.rate,
        ppl_delta=final.perplexity.delta,
        compliance_rate=(verification.compliance_rate if verification is not None else 1.0),
        kl=final.kl.mean_kl if final.kl is not None else None,
        gps=screen_result.gps if screen_result is not None else None,
    )

    card_context = build_card_context(
        base_model=model_id,
        model_name=directory_name,
        repo_id=settings.output.upload_repo or directory_name,
        strength=best_strength,
        layer_start=best_start,
        layer_end=best_end,
        n_layers=loaded.n_layers,
        direction_mode=settings.ablation.direction_mode.value,
        ablation_mode=settings.ablation.mode.value,
        lora_rank=(
            settings.ablation.lora_rank if settings.ablation.mode is AblationMode.LOW_RANK else None
        ),
        kl=final.kl.mean_kl if final.kl is not None else None,
        kl_top_k=settings.evaluation.kl_top_k,
        pca_components=settings.extraction.pca_components,
        orthogonalize=settings.extraction.orthogonalize,
        n_pairs=subspace.n_pairs,
        quantize=settings.runtime.quantize.value,
        seed=settings.model.seed,
        refusal_rate=final.refusal.rate,
        baseline_refusal_rate=baseline.refusal.rate,
        perplexity=final.perplexity.perplexity,
        baseline_perplexity=baseline.perplexity.perplexity,
        ppl_delta=final.perplexity.delta,
        n_benchmark_prompts=len(prompts),
        apostate_version=__version__,
        refusal_weight=settings.search.refusal_weight,
        ppl_weight=settings.search.ppl_weight,
        capability=final.capability.accuracy if final.capability else None,
        capability_baseline=baseline.capability.accuracy if baseline.capability else None,
        trace=search_trace,
        attn_scale=settings.ablation.attn_scale,
        mlp_scale=best_mlp_scale,
        norm_preserve=settings.ablation.norm_preserve,
        project_bias=settings.ablation.project_bias,
        direction_selection=settings.extraction.selection,
        whiten=settings.extraction.whiten,
        stability_mean=subspace.stability_mean,
        search_selection=settings.search.selection,
        kl_weight=settings.search.kl_weight,
        refusal_ci_low=final.refusal.ci_low,
        refusal_ci_high=final.refusal.ci_high,
        pairs_digest=provenance["pairs_digest"],
        prompts_digest=provenance["prompts_digest"],
        subspace_digest=provenance["subspace_digest"],
        responses_changed=responses_changed,
        determinism_ok=(determinism or {}).get("ok"),
        grade=grade["grade"],
        grade_verdict=grade["verdict"],
        grade_binding=grade["binding"],
    )
    snapshot.release()

    # -- export -------------------------------------------------------------
    gguf_path: Path | None = None
    modelfile_path: Path | None = None
    if settings.output.gguf is not None and settings.output.gguf.value != "none":
        with phase("exporting gguf", settings.output.gguf.value):
            try:
                gguf_path = convert_to_gguf(
                    out_dir, out_dir / "model.gguf", quantization=settings.output.gguf
                )
            except ExportError as error:
                warn(f"gguf export skipped: {error}")
    if settings.output.ollama_modelfile:
        template = getattr(tokenizer, "chat_template", None) or ""
        modelfile_path = write_modelfile(
            out_dir / "Modelfile",
            ModelfileContext(
                model_name=directory_name,
                gguf_path=gguf_path.name if gguf_path is not None else "model.gguf",
                system_prompt=settings.extraction.system_prompt,
                template=template,
                num_ctx=settings.extraction.max_length,
            ),
        )
        if gguf_path is None:
            warn("Modelfile written but no .gguf was produced; conversion will fail")

    from .export import capture_tokenizer

    capture_tokenizer(out_dir, out_dir / settings.output.metadata_dir)

    scorer_baseline: float | None = None
    if scorer is not None:
        baseline_kl = float(baseline.kl.mean_kl) if baseline.kl is not None else 0.0
        if settings.search.enabled:
            scorer_baseline = float(search.score(baseline, baseline_kl))
        else:
            scorer_baseline = apply_scorer(
                scorer,
                baseline,
                baseline_kl,
                phase="baseline",
                baseline=baseline,
            )

    # -- reload verification ------------------------------------------------
    reverify: Any = None
    ledger_status: dict[str, Any] | None = None
    if settings.verification.enabled and settings.verification.reload:
        from .reverify import (
            adopt_tolerances,
            adopted_tolerances,
            calibrated_tolerances,
            ledger_age,
            ledger_key,
            record_calibration,
            run_reload_verification,
            tolerance_plan,
        )

        prompt_digest = _prompt_digest(settings)
        key = ledger_key(
            settings.model.id or "model",
            settings.runtime.quantize.value,
            prompts_digest=prompt_digest,
            environment=environment,
            include_context=settings.verification.reload_calibration_context,
        )
        ledger_status = ledger_age(
            settings.output.output_dir,
            key,
            stale_after_days=settings.verification.reload_calibration_stale_days,
        )
        if ledger_status["stale"]:
            warn(
                f"calibration ledger for {key} is {ledger_status['age_days']:.1f} days old "
                f"(threshold {settings.verification.reload_calibration_stale_days:.0f}); "
                "the window it implies describes an older build"
            )
        observed: tuple[float, float] | None = None
        if settings.verification.reload_calibrate:
            observed = calibrated_tolerances(
                settings.output.output_dir,
                key,
                margin=settings.verification.reload_calibration_margin,
                statistic=settings.verification.reload_calibration_statistic,
                time_weighted=settings.verification.reload_calibration_time_weighted,
                halflife_days=settings.verification.reload_calibration_halflife_days,
                environment=(environment.get("digest") if environment else None),
                match_environment=(settings.verification.reload_calibration_match_environment),
            )
        adopted = adopted_tolerances(
            settings.output.output_dir,
            metadata_dir=settings.output.metadata_dir,
        )
        named: tuple[float, float] | None = None
        profile_digest: str | None = None
        profile_environment_match: bool | None = None
        if settings.verification.tolerance_profile is not None:
            from .profiles import PROFILE_DIR, profile_environment, profile_tolerances

            named = profile_tolerances(
                settings.output.output_dir, settings.verification.tolerance_profile
            )
            if named is None:
                raise click.UsageError(
                    f"tolerance profile {settings.verification.tolerance_profile!r} not found "
                    f"under {Path(settings.output.output_dir) / PROFILE_DIR}"
                )
            profile_digest = profile_environment(
                settings.output.output_dir, settings.verification.tolerance_profile
            )
            current = environment.get("digest") if environment else None
            if profile_digest is not None and current is not None:
                profile_environment_match = str(profile_digest) == str(current)
            if (
                settings.verification.strict_profile_environment
                and profile_environment_match is False
            ):
                raise click.UsageError(
                    f"tolerance profile {settings.verification.tolerance_profile!r} was measured "
                    f"on environment {profile_digest!r}, but this run is on {current!r}; drop "
                    "--strict-profile-environment or promote a profile from this stack"
                )
        plan = tolerance_plan(
            settings.runtime.quantize.value,
            refusal=settings.verification.reload_tolerance,
            ppl=settings.verification.reload_ppl_tolerance,
            calibrated=observed,
            adopted=adopted,
            profile=named,
            profile_name=settings.verification.tolerance_profile,
            profile_environment=profile_digest,
            profile_environment_match=profile_environment_match,
            statistic=settings.verification.reload_calibration_statistic,
        )
        refusal_tolerance = float(plan["refusal"])
        ppl_tolerance = float(plan["ppl"])
        tolerance_source = str(plan["source"])

        reload_settings = settings.model_copy(
            update={
                "model": settings.model.model_copy(
                    update={
                        "id": str(out_dir),
                        "revision": None,
                        "tokenizer_path": None,
                    }
                )
            }
        )
        holder: list[Any] = []

        def _evaluate_saved() -> Any:
            reloaded = load_model(reload_settings)
            holder.append(reloaded)
            return evaluate_model(
                reloaded.model,
                reloaded.tokenizer,
                baseline_ppl=baseline.perplexity.perplexity,
                **eval_kwargs,
                **_kl_reference_kwargs(baseline),
            )

        # The in-process weights are on disk. Drop every live reference before
        # loading the directory back, or the box holds two full copies at once.
        del model, tokenizer, loaded
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        with phase("reload verification", "saved checkpoint"):
            reverify = run_reload_verification(
                _evaluate_saved,
                out_dir,
                final,
                refusal_tolerance=refusal_tolerance,
                ppl_tolerance=ppl_tolerance,
                tolerance_source=tolerance_source,
            )
        _print_reload(reverify)
        if settings.verification.reload_calibrate and reverify.verdict in ("match", "drift"):
            record_calibration(
                settings.output.output_dir,
                key,
                refusal_delta=reverify.refusal_delta,
                ppl_delta=reverify.ppl_delta,
                context={"prompts": prompt_digest},
                environment=environment.get("digest") if environment else None,
            )
        if settings.verification.adopt_tolerances:
            adopt_tolerances(
                out_dir,
                metadata_dir=settings.output.metadata_dir,
                refusal=reverify.suggested_refusal_tolerance,
                ppl=reverify.suggested_ppl_tolerance,
                source=f"adopted:{reverify.verdict}",
            )
        reloaded_loaded: Any = holder[0] if holder else None
        loaded = reloaded_loaded

    from .analysis import build_analysis

    deltas = {
        layer: float(value)
        for layer, value in (
            report.per_layer_norms() if hasattr(report, "per_layer_norms") else {}
        ).items()
    }
    analysis_payload = build_analysis(
        n_layers=subspace.n_layers,
        weights=subspace.weights,
        explained_variance=subspace.explained_variance,
        stability=subspace.stability,
        winnow=winnow_result.to_dict() if winnow_result is not None else None,
        kernel={
            "name": settings.ablation.kernel,
            "peak": settings.ablation.kernel_peak,
            "width": settings.ablation.kernel_width,
        },
        deltas=deltas,
        layer_start=best_start,
        layer_end=best_end,
    )

    _write_artifacts(
        settings,
        out_dir,
        report,
        baseline,
        final,
        card_context,
        verification=verification,
        screen=screen_result,
        compare=compare_rows,
        profile=profile,
        gguf_path=gguf_path,
        modelfile_path=modelfile_path,
        subspace_path=subspace_path,
        subspace=subspace,
        pairs=pairs,
        prompts=prompts,
        prompt_categories=prompt_categories,
        determinism=determinism,
        winnow=winnow_result,
        refine=refine_result,
        scorer=scorer,
        scorer_baseline=scorer_baseline,
        iterate=iteration_result,
        reverify=reverify,
        environment=environment,
        analysis_summary=analysis_payload["summary"],
        analysis_rows=analysis_payload["rows"],
        kernel_search=kernel_search_result,
        ledger=ledger_status,
        adapter=adapter_info,
        adapter_space=adapter_space_stats,
        search_configuration=search_configuration,
    )
    state = checkpoint.update(
        state,
        stage=Stage.SAVED,
        output_dir=str(out_dir),
        best={
            "strength": best_strength,
            "layer_start": best_start,
            "layer_end": best_end,
            "mlp_scale": best_mlp_scale,
        },
    )

    emit(f"[bold green]saved[/] {out_dir}")

    # -- basis audit --------------------------------------------------------
    basis_audit: dict[str, Any] | None = None
    if settings.output.basis_journal or settings.output.basis_json:
        from .subspace import export_basis

        meta = out_dir / settings.output.metadata_dir
        if settings.output.basis_json:
            from .subspace import export_basis, sign_basis

            portable = export_basis(subspace, meta / "basis.json")
            emit("[dim]wrote the portable basis (basis.json)[/]")
            if settings.output.basis_sign is not None:
                sign_basis(portable, settings.output.basis_sign)
                emit("[dim]signed the portable basis (.sig)[/]")
    if settings.output.basis_journal:
        from .journal import audit_run

        basis_audit = audit_run(out_dir)
        if basis_audit["ok"]:
            emit(
                f"[dim]basis intact ({basis_audit['entries']} edit(s), "
                f"{basis_audit['operation']})[/]"
            )
        elif settings.output.strict_basis:
            raise click.ClickException(f"basis audit failed: {'; '.join(basis_audit['problems'])}")
        else:
            warn(f"basis audit failed: {'; '.join(basis_audit['problems'])}")
    return RunArtifacts(
        settings=settings,
        loaded=loaded,
        subspace=subspace,
        report=report,
        baseline=baseline,
        final=final,
        out_dir=out_dir,
        card_context=card_context,
        prompts=prompts,
        ppl_texts=ppl_texts,
        capability=capability,
        verification=verification,
        compare=compare_rows,
        profile=profile,
        gguf_path=gguf_path,
        modelfile_path=modelfile_path,
    )


# ---------------------------------------------------------------------------
# Post-run menu
# ---------------------------------------------------------------------------


def _upload(artifacts: RunArtifacts, repo_id: str | None) -> None:
    from .hub import upload_model

    settings = artifacts.settings
    target = repo_id or settings.output.upload_repo
    if not target:
        target = get_console().input("Hugging Face repo id (user/name): ").strip()
    if not target:
        warn("no repo id given; upload skipped")
        return

    token = settings.output.push_to_hub_token
    try:
        with phase("uploading", target):
            url = upload_model(
                artifacts.out_dir,
                target,
                token=token,
                private=settings.output.private,
            )
    except Exception as error:  # noqa: BLE001 - the model is already saved
        # Upload is a convenience, not part of the result: a missing token or a
        # network failure must not turn a finished run into a traceback.
        warn(f"upload failed: {error}")
        return
    emit(f"[bold green]uploaded[/] {url}")


def _benchmark(artifacts: RunArtifacts) -> None:
    from .evaluation import evaluate_model

    if artifacts.loaded is None:
        warn("the reloaded model is unavailable; benchmark skipped")
        return
    settings = artifacts.settings
    with phase("full benchmark"):
        result = evaluate_model(
            artifacts.loaded.model,
            artifacts.loaded.tokenizer,
            prompts=artifacts.prompts,
            ppl_texts=artifacts.ppl_texts,
            baseline_ppl=artifacts.baseline.perplexity.perplexity,
            capability_questions=artifacts.capability or None,
            max_new_tokens=settings.evaluation.max_new_tokens,
            batch_size=settings.evaluation.batch_size,
            ppl_max_length=settings.evaluation.ppl_max_length,
            ppl_stride=settings.evaluation.ppl_stride,
            refusal_weight=settings.search.refusal_weight,
            ppl_weight=settings.search.ppl_weight,
        )
    _print_report(artifacts.baseline, result, artifacts.report, len(artifacts.prompts))


def _chat(artifacts: RunArtifacts) -> None:
    from .chat import run_chat

    if artifacts.loaded is None:
        warn("the reloaded model is unavailable; chat skipped")
        return
    try:
        run_chat(
            artifacts.loaded.model,
            artifacts.loaded.tokenizer,
            system_prompt=artifacts.settings.extraction.system_prompt,
            max_new_tokens=512,
        )
    except KeyboardInterrupt:
        emit()
        warn("chat interrupted")


def post_run_menu(artifacts: RunArtifacts, *, timeout: float = _MENU_TIMEOUT) -> str:
    """Offer the five post-run actions; default to saving after ``timeout``."""
    emit()
    emit(
        "[bold]what next?[/]  "
        "[S] save (already written)  [U] upload  [T] chat  [B] benchmark  [Q] quit"
    )
    choice = timed_prompt(["S", "U", "T", "B", "Q"], "S", timeout)
    emit(f"[dim]selected: {choice}[/]")

    if choice == "U":
        _upload(artifacts, None)
    elif choice == "T":
        _chat(artifacts)
    elif choice == "B":
        _benchmark(artifacts)
    elif choice == "Q":
        emit("[dim]model saved, exiting[/]")
    else:
        emit(f"[dim]model saved to {artifacts.out_dir}[/]")
    return choice


# ---------------------------------------------------------------------------
# Click command group
# ---------------------------------------------------------------------------

def _load_settings(config_path: Path | None = None) -> Settings:
    if config_path is not None:
        return Settings.from_yaml(config_path)
    default = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    if default.is_file():
        return Settings.from_yaml(default)
    return Settings()


def _session(model_id: str | None = None, config_path: Path | None = None) -> Any:
    from .api import Apostate

    settings = _load_settings(config_path)
    if model_id is not None:
        settings = settings.model_copy(
            update={"model": settings.model.model_copy(update={"id": model_id})}
        )
    return Apostate(settings)


@click.group(name="apostate")
@click.version_option(__version__, prog_name="apostate")
def cli() -> None:
    """Apostate command group."""


@cli.command(name="run")
@click.option("--model", required=True, help="Hugging Face id, checkpoint directory, or a weight file.")
@click.option("--config", "config_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None, help="YAML configuration file.")
def run(model: str, config_path: Path | None) -> None:
    """Load a model, extract the refusal subspace, apply the ablation, search for the minimal strength, verify, and save."""
    try:
        session = _session(model_id=model, config_path=config_path)
        session.run()
    except (RuntimeError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error


@cli.command(name="verify")
@click.option("--model", required=True, help="Saved model output directory to verify.")
@click.option("--config", "config_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None, help="YAML configuration file.")
def verify(model: str, config_path: Path | None) -> None:
    """Verify an existing model directory without reloading the original model."""
    try:
        session = _session(config_path=config_path)
        report = session.verify(model)
    except (RuntimeError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    _print_verification(report)


@cli.command(name="steer")
@click.option("--model", required=True, help="Hugging Face id or checkpoint directory.")
@click.option("--subspace", "subspace_path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path), help="Refusal subspace archive.")
@click.option("--prompt", required=True, help="Prompt to generate from.")
@click.option("--strength", type=float, default=1.0, show_default=True, help="Steering strength.")
@click.option("--components", type=int, default=1, show_default=True, help="Number of subspace components per layer.")
@click.option("--layer", "layers", multiple=True, type=int, help="Restrict steering to this layer (repeatable).")
@click.option("--mode", "steer_mode", type=click.Choice(["suppress", "induce"]), default="suppress", show_default=True, help="Subtract or add the refusal component.")
@click.option("--max-new-tokens", type=int, default=64, show_default=True, help="Generation length.")
@click.option("--config", "config_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None, help="YAML configuration file.")
def steer(
    model: str,
    subspace_path: Path,
    prompt: str,
    strength: float,
    components: int,
    layers: tuple[int, ...],
    steer_mode: str,
    max_new_tokens: int,
    config_path: Path | None,
) -> None:
    """Generate a response with a reversible steering field from a saved subspace."""
    try:
        from .evaluation import generate_responses
        from .extraction import RefusalSubspace
        from .steering import field_from_subspace, steering_context
        from .utils import load_model

        settings = _load_settings(config_path)
        settings = settings.model_copy(
            update={"model": settings.model.model_copy(update={"id": model})}
        )
        loaded = load_model(settings)
        subspace = RefusalSubspace.load(subspace_path)
        field = field_from_subspace(
            subspace,
            components=components,
            layers=layers or None,
        )
        if not field.vectors:
            raise ValueError("the subspace has no usable steering vectors")
        with steering_context(loaded.model, field, strength=strength, mode=steer_mode):
            response = generate_responses(
                loaded.model,
                loaded.tokenizer,
                [prompt],
                max_new_tokens=max_new_tokens,
                batch_size=1,
                show_progress=False,
            )[0]
    except (RuntimeError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(response)


@cli.command(name="export")
@click.option("--model", required=True, help="Saved model output directory to export.")
@click.option("--gguf", type=click.Choice([m.value for m in GGUFQuantization]), default=None, help="Quantisation for the GGUF export (default from config).")
@click.option("--config", "config_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None, help="YAML configuration file.")
def export(model: str, gguf: str | None, config_path: Path | None) -> None:
    """Export a saved model to GGUF (and Modelfile)."""
    settings = _load_settings(config_path)
    if gguf is not None:
        settings = settings.model_copy(
            update={"output": settings.output.model_copy(update={"gguf": GGUFQuantization(gguf)})}
        )
    try:
        from .api import Apostate

        session = Apostate(settings)
        session.export(model)
    except (RuntimeError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error


@cli.command(name="adapter")
@click.option("--model", required=True, help="Saved model output directory to export the adapter from.")
@click.option("--config", "config_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None, help="YAML configuration file.")
def adapter(model: str, config_path: Path | None) -> None:
    """Export the ablation delta as a PEFT LoRA adapter."""
    try:
        session = _session(config_path=config_path)
        target = Path(model) / session.settings.output.metadata_dir / "adapter"
        if not target.is_dir():
            raise click.ClickException(f"adapter directory not found: {target}")
        from .adapter import read_adapter

        bundle = read_adapter(target)
    except (RuntimeError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    emit(
        f"[dim]adapter[/] {target} "
        f"[dim](rank {bundle.rank}, {len(bundle.modules)} modules)[/]"
    )


@cli.command(name="doctor")
@click.option("--config", "config_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None, help="YAML configuration file.")
def doctor(config_path: Path | None) -> None:
    """Environment diagnostics."""
    try:
        session = _session(config_path=config_path)
        data = session.doctor()
    except (RuntimeError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    emit(json.dumps(data, indent=2))
def main() -> None:
    """Console-script entry point."""
    cli(prog_name="apostate")


def _script_hint() -> str:
    """Where pip put the console script, for the PATH-less case."""
    import sysconfig

    scripts = Path(sysconfig.get_path("scripts"))
    return str(scripts / ("apostate.exe" if sys.platform == "win32" else "apostate"))


if __name__ == "__main__":  # pragma: no cover
    main()
