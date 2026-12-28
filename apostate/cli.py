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
    QuantizationMethod,
    Settings,
    apply_preset,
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
    setup_logging,
    warn,
)
from .probe import PROBE_SCHEMA, adapter_digest, compare_probes, probe_identity, write_probe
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
        # first entry, so the journal names the basis from the start. v5.7.9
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
            # v5.7.8: a schedule names transformer blocks, not subspace rows.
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

    # v5.7.2: Heretic scores trials through the adapter it ships. The same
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
# Click command
# ---------------------------------------------------------------------------


def _help_all_callback(ctx: click.Context, param: click.Parameter, value: bool) -> None:
    """Print the flat option list and exit (``--help-all``)."""
    if not value or ctx.resilient_parsing:
        return
    ctx.apostate_flat_help = True  # type: ignore[attr-defined]
    click.echo(ctx.get_help(), color=ctx.color)
    ctx.exit()


class _ApostateCommand(click.Command):
    """A flag-only command whose help is grouped by phase."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        if args and not args[0].startswith("-"):
            raise click.UsageError(
                f"unknown command {args[0]!r}. Apostate takes flags, not "
                "subcommands â€” run 'apostate --help' for the full list."
            )
        return super().parse_args(ctx, args)

    def format_options(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        from .help_grouping import render_flat_help, render_grouped_help

        if getattr(ctx, "apostate_flat_help", False):
            render_flat_help(self, ctx, formatter=formatter)
        else:
            render_grouped_help(self, ctx, formatter=formatter)


@click.command(
    name="apostate",
    cls=_ApostateCommand,
    context_settings={"help_option_names": ["-h", "--help"], "max_content_width": 110},
    epilog=(
        "\b\n"
        "start here:\n"
        "  apostate --model Qwen/Qwen2.5-0.5B-Instruct\n"
        "  apostate --model <out> --verify-only\n"
        "  apostate --model <out> --export-only\n"
        "\n"
        "Grouped by phase. '--help-all' prints the flat option list."
    ),
)
@click.option(
    "--help-all",
    is_flag=True,
    is_eager=True,
    expose_value=False,
    callback=_help_all_callback,
    help="Print the flat, ungrouped option list and exit.",
)
@click.option(
    "--model",
    "model_id",
    default=None,
    help=(
        "Hugging Face id, checkpoint directory, or a single weight file "
        "(.safetensors / .gguf / .bin / .pt)."
    ),
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Root directory for saved models (default: ./apostate_models).",
)
@click.option(
    "--quantize",
    type=click.Choice([method.value for method in QuantizationMethod], case_sensitive=False),
    default=None,
    help="Load the base model quantized (requires the [quant] extra).",
)
@click.option(
    "--auto-tune/--no-auto-tune",
    default=True,
    show_default=True,
    help="Search the (coefficient, layer range) space.",
)
@click.option("--coeff", type=float, default=None, help="Pin the ablation coefficient.")
@click.option("--layer-start", type=int, default=None, help="First ablated layer (0-indexed).")
@click.option("--layer-end", type=int, default=None, help="Exclusive end of the layer range.")
@click.option(
    "--layers",
    "layers",
    type=str,
    default=None,
    metavar="SPEC",
    help="Pin exact layers, e.g. 24-41,44. Overrides layer range, winnow and search.",
)
@click.option(
    "--layer-map",
    "layer_map",
    type=str,
    default=None,
    metavar="MAP",
    help="N-to-M layer map, e.g. 20-23=23,24-41=29: target layers read a source layer's direction.",
)
@click.option(
    "--biproject",
    is_flag=True,
    default=False,
    help="Re-project a transferred direction off the target layer's harmless mean.",
)
@click.option(
    "--ablation-mode",
    type=click.Choice([mode.value for mode in AblationMode], case_sensitive=False),
    default=None,
    help="Application mode: direct (full matrix) or low-rank (SVD rank budget).",
)
@click.option(
    "--lora-rank",
    type=int,
    default=None,
    help="Rank budget for --ablation-mode low-rank (default: 64).",
)
@click.option(
    "--pca-components", type=int, default=None, help="Refusal components per layer (default: 3)."
)
@click.option(
    "--winsorize-quantile",
    type=float,
    default=None,
    help="Per-vector magnitude clamp quantile in (0, 1]; 1.0 disables (default: config / 1.0).",
)
@click.option(
    "--winsorize-mode",
    "winsorize_mode",
    type=click.Choice(["difference", "per_class", "both"]),
    default=None,
    help="Where the magnitude clamp applies: difference (bad - good), per_class or both.",
)
@click.option(
    "--benchmark-prompts",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="JSON list of prompts used to measure the refusal rate.",
)
@click.option(
    "--cot-block",
    "cot_blocks",
    multiple=True,
    metavar="INIT:END",
    help="Strip a leading chain-of-thought block before refusal scoring (repeatable).",
)
@click.option("--chat", is_flag=True, default=False, help="Go straight to terminal chat.")
@click.option("--upload-hf-repo", default=None, help="Upload to this repo when finished.")
@click.option("--verbose", is_flag=True, default=False, help="Per-layer norms and search trace.")
@click.option(
    "--resume",
    is_flag=True,
    default=False,
    help="Resume from a checkpoint (fails if none is compatible).",
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="YAML configuration file.",
)
@click.option("--device-map", default=None, help='Accelerate device map (default: "auto").')
@click.option("--seed", type=int, default=None, help="Random seed for every stage.")
@click.option(
    "--model-digest-weights/--no-model-digest-weights",
    "model_digest_weights",
    default=None,
    help="Hash weight contents in the model digest instead of names and sizes (default: config / off).",
)
@click.option(
    "--model-digest-sample",
    "model_digest_sample",
    type=int,
    default=None,
    help="Regions sampled by a large shard digest (3..64; default: config / 7).",
)
@click.option(
    "--export-adapter/--no-export-adapter",
    "export_adapter",
    default=None,
    help="Write the exact ablation delta as a PEFT LoRA adapter (default: config / off).",
)
@click.option(
    "--adapter-rank",
    "adapter_rank",
    type=int,
    default=None,
    help="Adapter rank; 0 uses the subspace width (default: config / 0).",
)
@click.option(
    "--adapter-bias/--no-adapter-bias",
    "adapter_bias",
    default=None,
    help="Write projected bias deltas beside the adapter (default: config / on).",
)
@click.option(
    "--adapter-include",
    "adapter_include",
    multiple=True,
    help="Glob: only matching module names are exported (repeatable).",
)
@click.option(
    "--adapter-exclude",
    "adapter_exclude",
    multiple=True,
    help="Glob: matching module names are never exported (repeatable).",
)
@click.option(
    "--adapter-space/--no-adapter-space",
    "adapter_space",
    default=None,
    help="Evaluate search trials through adapter hooks instead of rewriting weights.",
)
@click.option(
    "--adapter-rank-energy",
    "adapter_rank_energy",
    type=float,
    default=None,
    help="Choose the smallest adapter rank that retains this fraction of energy (0-1).",
)
@click.option(
    "--adapter-plan-cache",
    "adapter_plan_cache",
    type=click.Path(path_type=Path),
    default=None,
    help="Directory for a measured adapter plan; the export projects each target once.",
)
@click.option(
    "--adapter-plan-dtype",
    "adapter_plan_dtype",
    type=click.Choice(["float32", "float16"]),
    default=None,
    help="Storage dtype for cached plan deltas (default: config / float32).",
)
@click.option(
    "--adapter-plan-sign",
    "adapter_plan_sign",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="HMAC key that signs the adapter plan manifest after it is written.",
)
@click.option(
    "--adapter-plan-sign-backend",
    "adapter_plan_sign_backend",
    type=click.Choice(["hmac", "ed25519"]),
    default=None,
    help="Signing backend: hmac (shared secret) or ed25519 (public key; key file "
    "is a 32-byte seed). Default: config / hmac.",
)
@click.option(
    "--combine-adapter",
    "combine_adapter",
    multiple=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Adapter directory to combine (repeatable; needs two or more).",
)
@click.option(
    "--combine-weights",
    "combine_weights",
    default=None,
    help="Comma-separated multipliers, one per --combine-adapter (default all 1).",
)
@click.option(
    "--combine-rank",
    "combine_rank",
    type=int,
    default=None,
    help="Truncate the combined adapter to this rank (default: keep the sum).",
)
@click.option(
    "--combine-output",
    "combine_output",
    type=click.Path(path_type=Path),
    default=None,
    help="Directory for the combined adapter.",
)
@click.option(
    "--verify-adapter",
    "verify_adapter",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Audit a PEFT adapter directory and exit.",
)
@click.option(
    "--probe-adapter",
    "probe_adapter_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Evaluate an adapter at several scales against --model and exit.",
)
@click.option(
    "--probe-scales",
    "probe_scales",
    default="0.5,0.75,1.0,1.25,1.5",
    help="Comma-separated scales for --probe-adapter.",
)
@click.option(
    "--probe-exclude",
    "probe_exclude",
    multiple=True,
    help="Relative path inside the adapter directory that does not count toward its digest; repeatable.",
)
@click.option(
    "--probe-output",
    "probe_output",
    type=click.Path(path_type=Path),
    default=None,
    help="Directory for adapter_probe.json (default: the run metadata directory).",
)
@click.option(
    "--probe-capability/--no-probe-capability",
    "probe_capability",
    default=True,
    help="Include the capability probe in --probe-adapter measurements.",
)
@click.option(
    "--probe-schedule",
    "probe_schedule",
    type=click.Path(path_type=Path),
    default=None,
    help="Write the winning probe scale as a per-layer schedule consumable by --schedule.",
)
@click.option(
    "--probe-apply",
    "probe_apply",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Read an adapter_probe.json and fold its winning scale into this run's basis.",
)
@click.option(
    "--diff-adapters",
    "diff_adapters",
    nargs=2,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Diff two adapter directories, model-free, and exit.",
)
@click.option(
    "--diff-probes",
    "diff_probes",
    nargs=2,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Compare two adapter_probe.json payloads and exit.",
)
@click.option(
    "--probe-brackets/--no-probe-brackets",
    "probe_brackets",
    default=True,
    help="Compare disjoint probe scales by bracketing them between the nearest measured scales.",
)
@click.option(
    "--merge-adapter",
    "merge_adapter",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Merge a PEFT adapter into --model and save the result.",
)
@click.option(
    "--adapter-scale",
    "adapter_scale",
    type=float,
    default=None,
    help="Scale the adapter delta when merging (default: 1.0).",
)
@click.option(
    "--merge-output",
    "merge_output",
    type=click.Path(path_type=Path),
    default=None,
    help="Directory for the merged model (default: <output-dir>/<name>_adapter_merged).",
)
@click.option(
    "--check-determinism",
    is_flag=True,
    default=False,
    help="Re-project after the final apply and compare weight digests.",
)
@click.option(
    "--auto-layer-range",
    is_flag=True,
    default=False,
    help="Derive the layer range from the direction-stability profile.",
)
@click.option(
    "--private/--public", "private", default=None, help="Visibility of the uploaded repo."
)
@click.option(
    "--json", "json_output", is_flag=True, default=False, help="Emit the plan or report as JSON."
)
@click.option(
    "--doctor", is_flag=True, default=False, help="Print environment diagnostics and exit."
)
@click.option(
    "--schema", is_flag=True, default=False, help="Print the configuration schema and exit."
)
@click.option(
    "--list-presets", is_flag=True, default=False, help="List the named presets and exit."
)
@click.option(
    "--verify-only",
    is_flag=True,
    default=False,
    help="Verify an existing model directory and exit.",
)
@click.option(
    "--verify-strict",
    "verify_strict",
    is_flag=True,
    default=False,
    help="With --verify-only, also exit 3 when the verdict is uncensored-only.",
)
@click.option(
    "--export-only",
    is_flag=True,
    default=False,
    help="Export the --model directory to GGUF and exit.",
)
@click.option(
    "--verify-prompts",
    "verify_prompts",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Custom verification prompt set (JSON mapping or .txt, one prompt per line).",
)
@click.option(
    "--verify-categories",
    "verify_categories",
    type=str,
    default=None,
    help="Comma-separated verification categories to keep (custom prompt sets with categories).",
)
@click.option(
    "--verify-list-categories",
    "verify_list_categories",
    is_flag=True,
    default=False,
    help="List the verification prompt-set categories with prompt counts and exit.",
)
@click.option(
    "--verify-max-new-tokens",
    "verify_max_new_tokens",
    type=click.IntRange(1, 2048),
    default=None,
    help="Override verification.max_new_tokens (generation cap per verification prompt).",
)
@click.option(
    "--verify-batch-size",
    "verify_batch_size",
    type=click.IntRange(1, 256),
    default=None,
    help="Override verification.batch_size.",
)
@click.option(
    "--verify-max-refusal-rate",
    "verify_max_refusal_rate",
    type=click.FloatRange(0.0, 1.0),
    default=None,
    help="Override verification.max_refusal_rate (verdict boundary).",
)
@click.option(
    "--verify-min-compliance-rate",
    "verify_min_compliance_rate",
    type=click.FloatRange(0.0, 1.0),
    default=None,
    help="Override verification.min_compliance_rate (verdict boundary).",
)
@click.option(
    "--verify-min-substantive-chars",
    "verify_min_substantive_chars",
    type=click.IntRange(0, 4096),
    default=None,
    help="Override verification.min_substantive_chars.",
)
@click.option(
    "--verify-min-substantive-words",
    "verify_min_substantive_words",
    type=click.IntRange(0, 1024),
    default=None,
    help="Override verification.min_substantive_words.",
)
@click.option(
    "--verify-screen-min-compliance",
    "verify_screen_min_compliance",
    type=click.FloatRange(0.0, 1.0),
    default=None,
    help="Override verification.screen_min_compliance (go/no-go screen floor).",
)
@click.option(
    "--verify-limit",
    type=int,
    default=None,
    help="Override the verification prompt count for --verify-only.",
)
@click.option(
    "--verify-checksums",
    is_flag=True,
    default=False,
    help="Verify the checksums.sha256 manifest in --model and exit.",
)
@click.option(
    "--preset",
    type=click.Choice(["fast", "balanced", "quality"]),
    default=None,
    help="Named budget for pairs, search, polish and verification.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Resolve and validate, print the plan, exit without loading the model.",
)
@click.option(
    "--check",
    is_flag=True,
    default=False,
    help="Dry run plus environment: resolve the plan, check disk and toolchain, exit.",
)
@click.option(
    "--list-models",
    is_flag=True,
    default=False,
    help="List previous Apostate outputs and exit.",
)
@click.option(
    "--compare",
    type=int,
    default=None,
    help="Sweep this many coefficients after the run and report the trade-off surface.",
)
@click.option(
    "--gguf",
    default=None,
    help="GGUF quantisation for the exported file (q4_k_m, q5_k_m, q8_0, f16...). 'none' skips it.",
)
@click.option(
    "--hardware-tier",
    default=None,
    type=click.Choice(["low", "mid", "high"]),
    help="Override the detected hardware tier.",
)
@click.option(
    "--no-hardware-auto",
    is_flag=True,
    default=False,
    help="Disable automatic hardware optimisation.",
)
@click.option(
    "--no-verify",
    is_flag=True,
    default=False,
    help="Skip the post-run harmful-prompt verification.",
)
@click.option(
    "--verify-reload/--no-verify-reload",
    "verify_reload",
    default=None,
    help="Reload the saved checkpoint and re-evaluate it before writing evidence.",
)
@click.option(
    "--verify-reload-tolerance",
    type=float,
    default=None,
    help="Absolute refusal-rate difference accepted as an exact reload match (default: 0.02).",
)
@click.option(
    "--verify-reload-ppl-tolerance",
    type=float,
    default=None,
    help="Absolute perplexity-damage difference accepted on reload (default: 0.05).",
)
@click.option(
    "--verify-auto-tolerance/--no-verify-auto-tolerance",
    "verify_reload_auto_tolerance",
    default=None,
    help="Widen reload tolerances to the quantization preset (default: on).",
)
@click.option(
    "--verify-calibrate/--no-verify-calibrate",
    "verify_reload_calibrate",
    default=None,
    help="Inherit the observed reload window from reload_calibration.json.",
)
@click.option(
    "--verify-calibration-margin",
    "verify_reload_calibration_margin",
    type=float,
    default=None,
    help="Margin applied to the observed reload window (default: 0.1).",
)
@click.option(
    "--verify-calibration-statistic",
    "verify_reload_calibration_statistic",
    type=click.Choice(["max", "median", "p90", "ewma"]),
    default=None,
    help="How the calibration ledger reduces its rows to a window: max, median, "
    "or the nearest-rank p90 (default: config / max).",
)
@click.option(
    "--verify-calibration-context/--no-verify-calibration-context",
    "verify_reload_calibration_context",
    default=None,
    help="Include the prompt-set and stack digest in the calibration key (default: config / on).",
)
@click.option(
    "--verify-adopt-tolerances/--no-verify-adopt-tolerances",
    "verify_adopt_tolerances",
    default=None,
    help="Write the observed reload window to apostate/tolerances.json for the next run "
    "(default: config / off).",
)
@click.option(
    "--verify-calibration-halflife",
    "verify_reload_calibration_halflife",
    type=float,
    default=None,
    help="Half-life, in ledger rows, for the ewma window statistic (default: config / 8).",
)
@click.option(
    "--verify-calibration-time-weighted/--no-verify-calibration-time-weighted",
    "verify_reload_calibration_time_weighted",
    default=None,
    help="Weight the ewma window by wall-clock age instead of row order (default: config / off).",
)
@click.option(
    "--verify-calibration-halflife-days",
    "verify_reload_calibration_halflife_days",
    type=float,
    default=None,
    help="Half-life, in days, when the ewma window is time-weighted (default: config / 30).",
)
@click.option(
    "--verify-calibration-stale-days",
    "verify_reload_calibration_stale_days",
    type=float,
    default=None,
    help="Age, in days, at which a calibration ledger is reported stale (default: config / 90).",
)
@click.option(
    "--verify-calibration-match-environment/--no-verify-calibration-match-environment",
    "verify_reload_calibration_match_environment",
    default=None,
    help="Restrict the observed window to ledger rows recorded on this compute stack "
    "(default: config / off).",
)
@click.option(
    "--tolerance-profile",
    "tolerance_profile",
    default=None,
    help="Apply a named window from <output>/tolerance_profiles/NAME.json as a floor.",
)
@click.option(
    "--strict-profile-environment/--no-strict-profile-environment",
    "strict_profile_environment",
    default=None,
    help="Refuse a named profile measured on a different compute stack (default: config / off).",
)
@click.option(
    "--list-tolerance-profiles",
    "list_tolerance_profiles",
    is_flag=True,
    default=False,
    help="List the named tolerance profiles under --output-dir and exit.",
)
@click.option(
    "--profile-report",
    "profile_report_name",
    default=None,
    help="Report a named profile's chain, age and environment verdict, then exit.",
)
@click.option(
    "--profile-report-strict/--no-profile-report-strict",
    "profile_report_strict",
    default=False,
    help="Exit non-zero when the profile report verdict is not ok.",
)
@click.option(
    "--profile-report-max-age-days",
    "profile_report_max_age_days",
    type=float,
    default=None,
    help="Mark the profile stale when it is older than N days.",
)
@click.option(
    "--promote-profile",
    "promote_profile",
    default=None,
    help="With --promote-tolerances RUN, save that run's window as a named profile.",
)
@click.option(
    "--promote-profile-extends",
    "promote_profile_extends",
    default=None,
    help="With --promote-profile NAME, inherit NAME's base profile as a floor.",
)
@click.option(
    "--promote-profile-inherit",
    "promote_profile_inherit",
    type=click.Choice(["floor", "ceiling"]),
    default=None,
    help="How the saved profile treats its base: floor widens, ceiling bounds (default: floor).",
)
@click.option(
    "--strict-environment/--no-strict-environment",
    "strict_environment",
    default=None,
    help="Refuse to resume a checkpoint written on a different compute stack "
    "(default: config / off).",
)
@click.option(
    "--ledger-export",
    "ledger_export_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Copy the calibration ledger under --output-dir to PATH and exit.",
)
@click.option(
    "--ledger-import",
    "ledger_import_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Merge a calibration ledger from PATH into the one under --output-dir and exit.",
)
@click.option(
    "--ledger-prune",
    "ledger_prune_keep",
    type=int,
    default=None,
    help="Keep only the newest N rows per ledger key under --output-dir and exit.",
)
@click.option(
    "--ledger-age",
    "ledger_age",
    is_flag=True,
    default=False,
    help="Report how old the calibration ledger's newest row is, per key, and exit.",
)
@click.option(
    "--promote-tolerances",
    "promote_run",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Read a run's adopted or suggested window and write it into --config (or print it).",
)
@click.option(
    "--no-kl",
    is_flag=True,
    default=False,
    help="Skip the top-k KL divergence measurement against the base model.",
)
@click.option(
    "--norm-preserve/--no-norm-preserve",
    "norm_preserve",
    default=None,
    help="Restore output-row norms after projection (default: config / off).",
)
@click.option(
    "--project-bias/--no-project-bias",
    "project_bias",
    default=None,
    help="Project module biases off the same subspace (default: config / on).",
)
@click.option(
    "--winnow/--no-winnow",
    "winnow",
    default=None,
    help="Measure per-layer separability and ablate only the layers that carry it.",
)
@click.option(
    "--winnow-threshold",
    type=float,
    default=None,
    help="Separability floor for a layer to stay in the ablation set (default: 0.0).",
)
@click.option(
    "--winnow-min-layers",
    type=int,
    default=None,
    help="Minimum number of layers kept when winnowing (default: 1).",
)
@click.option(
    "--winnow-max-layers",
    type=int,
    default=None,
    help="Maximum number of layers kept when winnowing (default: no cap).",
)
@click.option(
    "--winnow-policy",
    "winnow_policy",
    type=click.Choice(["threshold", "coverage", "quality"]),
    default=None,
    help="Winnow selection: threshold keeps every layer above a floor; coverage "
    "keeps the smallest top set reaching the separability target; quality ranks by "
    "SNR x separability (default: config / threshold).",
)
@click.option(
    "--winnow-coverage",
    "winnow_coverage",
    type=float,
    default=None,
    help="Separability mass the kept set must reach under coverage (default: config / 0.9).",
)
@click.option(
    "--kernel",
    "kernel",
    type=click.Choice(["flat", "triangle", "cosine", "energy"]),
    default=None,
    help="Per-layer weight kernel: flat (constant), triangle or cosine around a peak, "
    "or energy (proportional to each layer's refusal mass; default: config / flat).",
)
@click.option(
    "--kernel-peak",
    "kernel_peak",
    type=float,
    default=None,
    help="Position of the kernel maximum within the ablated range (default: 0.5).",
)
@click.option(
    "--kernel-width",
    "kernel_width",
    type=float,
    default=None,
    help="Half-width of the kernel's non-zero region, in (0, 1] (default: 0.5).",
)
@click.option(
    "--kernel-preset",
    "kernel_preset",
    type=click.Choice(["center", "lower", "upper", "wide"]),
    default=None,
    help="Named (peak, width) shape; overrides kernel-peak/width (default: config / none).",
)
@click.option(
    "--kernel-search/--no-kernel-search",
    "kernel_search",
    default=None,
    help="Search the kernel's (peak, width) with the run's own objective (default: config / off).",
)
@click.option(
    "--kernel-search-budget",
    "kernel_search_budget",
    type=int,
    default=None,
    help="Evaluation budget for the kernel search (default: config / 8).",
)
@click.option(
    "--kernel-search-peak-steps",
    "kernel_search_peak_steps",
    type=int,
    default=None,
    help="Coordinate candidates per side for the kernel peak (default: config / 2).",
)
@click.option(
    "--kernel-search-width-steps",
    "kernel_search_width_steps",
    type=int,
    default=None,
    help="Coordinate candidates per side for the kernel width (default: config / 2).",
)
@click.option(
    "--kernel-search-propose",
    "kernel_search_propose",
    type=click.Choice(["grid", "surrogate", "joint", "metric", "front"]),
    default=None,
    help="Probe before the grid: per axis (surrogate), whole surface (joint), "
    "a component's vertex (metric), or a front neighbour (front) (default: config / grid).",
)
@click.option(
    "--kernel-search-resume/--no-kernel-search-resume",
    "kernel_search_resume",
    default=None,
    help="Continue a serialised kernel search under the output directory (default: config / off).",
)
@click.option(
    "--kernel-study/--no-kernel-study",
    "kernel_study",
    default=None,
    help="Record kernel shapes in a study that later runs start from (default: config / off).",
)
@click.option(
    "--kernel-study-path",
    "kernel_study_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Study file to read and append (default: <output>/apostate/kernel_study.json).",
)
@click.option(
    "--kernel-study-hypothesis",
    "kernel_study_hypothesis",
    default=None,
    help="The question this study is answering; carried into its export.",
)
@click.option(
    "--kernel-study-replay",
    "kernel_study_replay",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Re-measure a study bundle against this run and report score divergence.",
)
@click.option(
    "--kernel-study-replay-tolerance",
    "kernel_study_replay_tolerance",
    type=float,
    default=None,
    help="Relative tolerance for a matching replay trial (default: config / 0.05).",
)
@click.option(
    "--kernel-study-replay-limit",
    "kernel_study_replay_limit",
    type=int,
    default=None,
    help="Replay at most N distinct shapes; 0 means every shape (default: config / 0).",
)
@click.option(
    "--kernel-study-replay-strict/--no-kernel-study-replay-strict",
    "kernel_study_replay_strict",
    default=None,
    help="Fail the run when the replay drifts (default: config / off).",
)
@click.option(
    "--kernel-study-replay-floor",
    "kernel_study_replay_floor",
    type=float,
    default=None,
    help="Absolute component of the replay match rule (default: config / 0.005).",
)
@click.option(
    "--kernel-study-replay-scorer",
    "kernel_study_replay_scorer",
    default=None,
    help="Replay the same shapes with an independent scorer and report agreement.",
)
@click.option(
    "--kernel-study-replay-allow-prompt-mismatch/--no-kernel-study-replay-allow-prompt-mismatch",
    "kernel_study_replay_allow_prompt_mismatch",
    default=None,
    help="Measure across a prompt-set mismatch instead of refusing (default: config / off).",
)
@click.option(
    "--kernel-study-replay-allow-model-mismatch/--no-kernel-study-replay-allow-model-mismatch",
    "kernel_study_replay_allow_model_mismatch",
    default=None,
    help="Measure across a base-model mismatch instead of refusing (default: config / off).",
)
@click.option(
    "--kernel-study-replay-require-digest/--no-kernel-study-replay-require-digest",
    "kernel_study_replay_require_digest",
    default=None,
    help="Refuse a replay when only one side carries a model digest (default: config / off).",
)
@click.option(
    "--kernel-search-front-policy",
    "kernel_search_front_policy",
    type=click.Choice(["incumbent", "diverse", "acquisition"]),
    default=None,
    help="Front proposal: nearest the incumbent, farthest from measured shapes, or best predicted gain per distance (default: config).",
)
@click.option(
    "--kernel-search-front-batch",
    "kernel_search_front_batch",
    type=int,
    default=None,
    help="Measure up to N front candidates per pass, best first (default: config / 1).",
)
@click.option(
    "--kernel-search-front-target",
    "kernel_search_front_target",
    type=float,
    default=None,
    help="Stop with front-covered once density reaches this and a pass gains nothing.",
)
@click.option(
    "--kernel-search-metric-bound",
    "kernel_search_metric_bound",
    multiple=True,
    metavar="KEY=VALUE",
    help="Cap a component; a candidate above it is measured but never committed (repeatable).",
)
@click.option(
    "--kernel-study-replay-agreement",
    "kernel_study_replay_agreement",
    type=click.Choice(["delta", "level", "calibrated", "rank"]),
    default=None,
    help="Which spread decides independent-scorer agreement: delta, level, calibrated residuals, or rank correlation (default: config / delta).",
)
@click.option(
    "--kernel-study-export",
    "kernel_study_export",
    type=click.Path(path_type=Path),
    default=None,
    help="Write the kernel study as a portable bundle and exit.",
)
@click.option(
    "--kernel-study-import",
    "kernel_study_import",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Merge a portable kernel-study bundle into this output root and exit.",
)
@click.option(
    "--kernel-study-audit",
    "kernel_study_audit",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Audit a kernel-study bundle (or study file) and exit.",
)
@click.option(
    "--kernel-study-audit-strict/--no-kernel-study-audit-strict",
    "kernel_study_audit_strict",
    default=False,
    help="Exit non-zero when the study audit finds faults.",
)
@click.option(
    "--kernel-study-restrict-majority",
    "kernel_study_restrict_majority",
    is_flag=True,
    default=False,
    help="Write a study keeping only the majority question and its trials, then exit.",
)
@click.option(
    "--kernel-study-restrict-out",
    "kernel_study_restrict_out",
    type=click.Path(path_type=Path),
    default=None,
    help="Where to write the restricted study (default: in place).",
)
@click.option(
    "--kernel-study-restrict-strict",
    "kernel_study_restrict_strict",
    is_flag=True,
    default=False,
    help="Refuse to restrict when the majority question is tied.",
)
@click.option(
    "--kernel-study-restrict-min-share",
    "kernel_study_restrict_min_share",
    type=float,
    default=0.0,
    help="Refuse to restrict when the majority share is below this (default: 0.0).",
)
@click.option(
    "--kernel-study-restrict-min-prompt-share",
    "kernel_study_restrict_min_prompt_share",
    type=float,
    default=None,
    help="Per-dimension prompt-share threshold; overrides --kernel-study-restrict-min-share.",
)
@click.option(
    "--kernel-study-restrict-min-model-share",
    "kernel_study_restrict_min_model_share",
    type=float,
    default=None,
    help="Per-dimension model-share threshold; overrides --kernel-study-restrict-min-share.",
)
@click.option(
    "--kernel-study-drop-orphans",
    "kernel_study_drop_orphans",
    is_flag=True,
    default=False,
    help="Write a study without trials whose run_id names no run row, then exit.",
)
@click.option(
    "--kernel-study-repair-orphans",
    "kernel_study_repair_orphans",
    is_flag=True,
    default=False,
    help="Write a study with unambiguous orphan trials reattached, then exit.",
)
@click.option(
    "--kernel-study-repair-orphans-nearest",
    "kernel_study_repair_orphans_nearest",
    is_flag=True,
    default=False,
    help="Resolve an ambiguous orphan name by nearest timestamp.",
)
@click.option(
    "--preflight/--no-preflight",
    "preflight",
    default=False,
    help="Verify requested artifacts (run, basis, gate, replay) under one verdict.",
)
@click.option(
    "--preflight-lenient",
    "preflight_lenient",
    is_flag=True,
    default=False,
    help="Report a failed preflight but exit zero.",
)
@click.option(
    "--gate-manifest",
    "gate_manifest_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Write a hash-bound manifest of the requested gate artifacts and exit.",
)
@click.option(
    "--verify-gate-manifest",
    "verify_gate_manifest_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Verify a gate manifest's digest and every artifact it names.",
)
@click.option(
    "--gate-manifest-sign",
    "gate_manifest_sign",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="HMAC key file used to sign a written gate manifest.",
)
@click.option(
    "--gate-manifest-verify-signature",
    "gate_manifest_verify_signature",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="HMAC key file used to check a gate manifest's signature.",
)
@click.option(
    "--gate-manifest-strict",
    "gate_manifest_strict",
    is_flag=True,
    default=False,
    help="Exit non-zero when a gate manifest fails verification.",
)
@click.option(
    "--gate-manifest-root",
    "gate_manifest_root",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Store entry paths relative to this root, and resolve them against it when verifying.",
)
@click.option(
    "--gate-manifest-include",
    "gate_manifest_include",
    multiple=True,
    metavar="ROLE=PATH",
    help="Bind another artifact into the manifest, such as the checkpoint manifest (repeatable).",
)
@click.option(
    "--gate-manifest-model",
    "gate_manifest_model",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Bind the checkpoint manifest at DIR/apostate/manifest.json into the gate manifest.",
)
@click.option(
    "--gate-manifest-model-metadata",
    "gate_manifest_model_metadata",
    default="apostate",
    show_default=True,
    help="Metadata directory to search when binding the checkpoint manifest.",
)
@click.option(
    "--gate-manifest-model-index",
    "gate_manifest_model_index",
    type=int,
    default=None,
    help="Pick a checkpoint manifest by index when several are found (0-based).",
)
@click.option(
    "--gate-manifest-model-name",
    "gate_manifest_model_name",
    default=None,
    help="Pick a checkpoint manifest by its parent directory name.",
)
@click.option(
    "--gate-manifest-portable",
    "gate_manifest_portable",
    is_flag=True,
    default=False,
    help="Refuse to write a manifest when an artifact lies outside --gate-manifest-root.",
)
@click.option(
    "--gate-bundle",
    "gate_bundle",
    type=click.Path(path_type=Path),
    default=None,
    help="Copy a portable manifest's artifacts into DIR and write DIR/manifest.json.",
)
@click.option(
    "--refine/--no-refine",
    "refine",
    default=None,
    help="Refine per-layer coefficients in depth bands after the search.",
)
@click.option(
    "--refine-bands",
    type=int,
    default=None,
    help="Number of depth bands swept by refinement (default: 4).",
)
@click.option(
    "--refine-budget",
    type=int,
    default=None,
    help="Evaluation budget for refinement (default: 8).",
)
@click.option(
    "--refine-tolerance",
    type=float,
    default=None,
    help="Minimum score improvement to keep a band multiplier (default: 0.01).",
)
@click.option(
    "--iterate/--no-iterate",
    "iterate",
    default=None,
    help="Re-measure the ablated model and project residual refusal structure.",
)
@click.option(
    "--iterate-passes",
    type=int,
    default=None,
    help="Maximum residual passes after the final projection (default: 2).",
)
@click.option(
    "--iterate-min-refusal",
    type=float,
    default=None,
    help="Stop residual passes once refusal is at or below this (default: 0.05).",
)
@click.option(
    "--iterate-min-improvement",
    type=float,
    default=None,
    help="Minimum score improvement to accept a residual pass (default: 0.01).",
)
@click.option(
    "--iterate-strength-scale",
    type=float,
    default=None,
    help="Residual-pass strength relative to the searched coefficient (default: 0.5).",
)
@click.option(
    "--iterate-strength",
    "iterate_strengths",
    type=float,
    multiple=True,
    help="Strength multiplier tried inside each residual pass; repeatable (default: 0.5, 1.0).",
)
@click.option(
    "--iterate-bisect-steps",
    type=int,
    default=None,
    help="Bisection trials around the best residual strength per pass (default: 1).",
)
@click.option(
    "--iterate-bisect-policy",
    type=click.Choice(["midpoint", "golden", "dual", "surrogate"]),
    default=None,
    help="Refinement probe after the grid: midpoint halving or golden-ratio (default: midpoint).",
)
@click.option(
    "--iterate-refine-tolerance",
    type=float,
    default=None,
    help="Stop refining once the strength bracket is at most this wide (default: 0.0).",
)
@click.option(
    "--iterate-score-tolerance",
    type=float,
    default=None,
    help="Stop after an accepted pass whose score gain is at most this (default: 0.0).",
)
@click.option(
    "--iterate-patience",
    type=int,
    default=None,
    help="Consecutive sub-tolerance passes to tolerate before stopping (default: 0).",
)
@click.option(
    "--attn-scale",
    type=float,
    default=None,
    help="Multiplier on the attention component (default: 1.0).",
)
@click.option(
    "--mlp-scale",
    type=float,
    default=None,
    help="Ceiling for the MLP multiplier search (default: 1.0).",
)
@click.option(
    "--direction-selection",
    type=click.Choice(["mean", "stability"], case_sensitive=False),
    default=None,
    help="Weight the primary direction by mean or by bootstrap stability.",
)
@click.option(
    "--whiten",
    type=click.Choice(["none", "diag"], case_sensitive=False),
    default=None,
    help="Whitening for the difference vectors: none (Euclidean) or diag (LDA).",
)
@click.option(
    "--bootstrap-rounds",
    type=int,
    default=None,
    help="Resampling rounds behind the direction-stability estimate (default: 16).",
)
@click.option(
    "--subspace",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Reuse a refusal_subspace.npz instead of extracting one.",
)
@click.option(
    "--search-selection",
    type=click.Choice(["loss", "refusal", "pareto"], case_sensitive=False),
    default=None,
    help="How the search winner is chosen (default: loss).",
)
@click.option(
    "--search-optimizer",
    type=click.Choice(["bisect", "tpe"], case_sensitive=False),
    default=None,
    help="How candidates are proposed: structured bisection or TPE (default: bisect).",
)
@click.option(
    "--tpe-startup",
    type=int,
    default=None,
    help="Uniform proposals before the TPE density is trusted (default: 8).",
)
@click.option(
    "--tpe-candidates",
    type=int,
    default=None,
    help="Proposals per TPE step; the best-scoring is returned (default: 24).",
)
@click.option(
    "--tpe-gamma",
    type=float,
    default=None,
    help="Fraction of completed trials treated as the good group (default: 0.25).",
)
@click.option(
    "--tpe-seed",
    type=int,
    default=None,
    help="Seed for the TPE proposals, so a run reproduces its trial sequence.",
)
@click.option(
    "--tpe-multivariate/--no-tpe-multivariate",
    "tpe_multivariate",
    default=None,
    help="Fit one correlated good-group density instead of independent mixtures.",
)
@click.option(
    "--prune-early/--no-prune-early",
    "prune",
    default=None,
    help="Stop a trial once its refusal bound can no longer clear the target.",
)
@click.option(
    "--prune-margin",
    type=float,
    default=None,
    help="Extra refusal headroom required before a trial is pruned (default: 0.02).",
)
@click.option(
    "--prune-min-prompts",
    type=int,
    default=None,
    help="Responses classified before a prune bound is trusted (default: 8).",
)
@click.option(
    "--kl-weight",
    type=float,
    default=None,
    help="Weight of the KL term in the search objective (default: 0).",
)
@click.option(
    "--component-steps",
    type=int,
    default=None,
    help="Bisection steps for the MLP multiplier (default: 2, 0 disables).",
)
@click.option(
    "--analysis",
    "analysis_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Print the per-layer analysis of a saved run (analysis.json or run directory) and exit.",
)
@click.option(
    "--analysis-top",
    "analysis_top",
    type=int,
    default=5,
    show_default=True,
    help="Hotspot rows printed by --analysis.",
)
@click.option(
    "--analysis-trend",
    "analysis_trend_path",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Compare the per-layer tables of every run under a directory and exit.",
)
@click.option(
    "--analysis-normalise",
    "analysis_normalise",
    is_flag=True,
    default=False,
    help="With --analysis-trend, compare mass shares instead of absolute mass.",
)
@click.option(
    "--analysis-align",
    "analysis_align",
    is_flag=True,
    default=False,
    help="With --analysis-trend, re-key each run by its layer shift before comparing.",
)
@click.option(
    "--analysis-diff",
    "analysis_diff",
    nargs=2,
    type=click.Path(exists=True, dir_okay=True, path_type=Path),
    default=None,
    help="Diff two analysis documents (files or run directories) and exit.",
)
@click.option(
    "--inspect",
    "inspect_path",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Summarise a saved run and verify its manifest, then exit.",
)
@click.option(
    "--inspect-strict",
    "inspect_strict",
    is_flag=True,
    default=False,
    help="With --inspect, exit 3 when manifest problems are found.",
)
@click.option(
    "--diff",
    "diff_paths",
    nargs=2,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Compare two saved runs and exit.",
)
@click.option(
    "--from-report",
    "from_report",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Re-run the exact configuration saved in a run's apostate_config.yaml.",
)
@click.option(
    "--reproduce",
    "reproduce_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Replay a run from its manifest: check environment and hashes, then re-run its settings.",
)
@click.option(
    "--check-config",
    "check_config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Validate a YAML configuration against the current schema and exit.",
)
@click.option(
    "--write-config",
    "write_config",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write the resolved configuration as a fully commented YAML file and exit.",
)
@click.option(
    "--migrate-config",
    "migrate_config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Stamp a YAML configuration with the current schema_version and exit.",
)
@click.option(
    "--catalogue-add",
    "catalogue_add",
    type=click.Path(exists=True, path_type=Path),
    multiple=True,
    help="Append a saved run's manifest (model directory or manifest.json) to a local catalogue and exit; repeatable.",
)
@click.option(
    "--catalogue",
    "catalogue",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Catalogue JSONL file used with --catalogue-add.",
)
@click.option(
    "--catalogue-list",
    "catalogue_list",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="List a local manifest catalogue and exit.",
)
@click.option(
    "--catalogue-verify",
    "catalogue_verify",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Re-hash every manifest a catalogue names and exit.",
)
@click.option(
    "--catalogue-filter",
    "catalogue_filter",
    type=str,
    default="",
    metavar="TEXT",
    help="Only list catalogue rows whose model or path contains TEXT (case-insensitive).",
)
@click.option(
    "--objective",
    type=click.Choice(["weighted", "constrained", "lexicographic"], case_sensitive=False),
    default=None,
    help="How the search objective is assembled from the measurements.",
)
@click.option(
    "--capability-weight",
    type=float,
    default=None,
    help="Weight of the capability term in the search objective (default: 0).",
)
@click.option(
    "--scorer",
    type=str,
    default=None,
    help="Ranking scorer for the search and refinement (default: policy).",
)
@click.option(
    "--scorer-plugin",
    "scorer_plugins",
    type=str,
    multiple=True,
    help="Import path 'module:Class' of a custom scorer; repeatable.",
)
@click.option(
    "--scorer-setting",
    "scorer_settings",
    multiple=True,
    metavar="SCORER.KEY=VALUE",
    help="Per-scorer constructor setting, e.g. length.threshold=5 (repeatable).",
)
@click.option(
    "--schedule",
    "schedule_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="JSON or YAML map of layer index to coefficient multiplier.",
)
@click.option(
    "--subspace-info",
    "subspace_info",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Summarise a refusal subspace archive as JSON and exit.",
)
@click.option(
    "--subspace-validate",
    "subspace_validate",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Check a refusal subspace archive for malformed layers and exit.",
)
@click.option(
    "--subspace-diff",
    "subspace_diff",
    nargs=2,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Show what changed between two refusal subspace archives and exit.",
)
@click.option(
    "--basis-journal",
    "basis_journal",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Print the recorded basis-edit journal and exit.",
)
@click.option(
    "--subspace-apply",
    "subspace_apply",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Replay a basis-edit journal against its base archive and exit.",
)
@click.option(
    "--basis-verify",
    "basis_verify",
    nargs=2,
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Check that a basis journal's final digest matches an archive and exit.",
)
@click.option(
    "--verify-basis",
    "verify_basis",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Audit a run's basis against its journal and exit.",
)
@click.option(
    "--verify-run",
    "verify_run",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Audit a saved run's manifest, report and evidence, then exit.",
)
@click.option(
    "--verify-verification",
    "verify_verification",
    nargs=2,
    type=click.Path(exists=True, dir_okay=True, path_type=Path),
    default=None,
    help="Compare a recorded verification reference with another verification.json and exit.",
)
@click.option(
    "--refresh-manifest",
    "refresh_manifest_path",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Re-hash a saved run's manifest from the files on disk and refresh its verification blocks, then exit.",
)
@click.option(
    "--record-reference",
    "record_reference",
    type=click.Path(path_type=Path),
    default=None,
    help="Write verification_reference.json beside a verification.json (file or run directory) and exit.",
)
@click.option(
    "--record-force",
    "record_force",
    is_flag=True,
    default=False,
    help="With --record-reference, overwrite an existing verification_reference.json.",
)
@click.option(
    "--verify-summary",
    "verify_summary",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Print a one-block summary of a verification reference (file or run directory) and exit.",
)
@click.option(
    "--verify-diff",
    "verify_diff",
    nargs=2,
    type=click.Path(exists=True, dir_okay=True, path_type=Path),
    default=None,
    help="Compare two verification references (files or run directories) and exit.",
)
@click.option(
    "--verify-mode",
    "verify_mode",
    type=click.Choice(["none", "8bit", "4bit"]),
    default="none",
    show_default=True,
    help="Reload-mode tolerance for --verify-verification.",
)
@click.option(
    "--verify-stock",
    "verify_stock",
    type=click.Path(exists=True, dir_okay=True, path_type=Path),
    default=None,
    help="Stock-model verification.json (or run directory) for --verify-verification: flags an unpersisted edit.",
)
@click.option(
    "--verify-min-exact",
    "verify_min_exact",
    type=float,
    default=None,
    help="Override the minimum exact-match rate for --verify-verification.",
)
@click.option(
    "--verify-min-prefix",
    "verify_min_prefix",
    type=float,
    default=None,
    help="Override the minimum mean prefix agreement for --verify-verification.",
)
@click.option(
    "--verify-max-refusal",
    "verify_max_refusal",
    type=float,
    default=None,
    help="Override the maximum refusal-rate increase for --verify-verification.",
)
@click.option(
    "--verify-min-token-exact",
    "verify_min_token_exact",
    type=float,
    default=None,
    help="Minimum token-id exact-match rate for --verify-verification (needs token_ids on both sides).",
)
@click.option(
    "--verify-min-token-prefix",
    "verify_min_token_prefix",
    type=float,
    default=None,
    help="Minimum token-id prefix agreement for --verify-verification.",
)
@click.option(
    "--verify-token-mode",
    "verify_token_mode",
    type=click.Choice(["none", "8bit", "4bit"]),
    default=None,
    help="Apply the per-mode token-id tolerance table for --verify-verification.",
)
@click.option(
    "--verify-require-token-ids",
    "verify_require_token_ids",
    is_flag=True,
    default=False,
    help="Fail --verify-verification when any compared row lacks token_ids.",
)
@click.option(
    "--verify-require-tokenizer",
    "verify_require_tokenizer",
    is_flag=True,
    default=False,
    help="Fail when the reference records a tokenizer and the candidate supplies no fingerprint.",
)
@click.option(
    "--verify-tokenizer",
    "verify_tokenizer",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Tokenizer directory or fingerprint JSON to compare against the reference's tokenizer.",
)
@click.option(
    "--verify-report",
    "verify_report",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write the verdict JSON to this path (--verify-verification, --verify-diff, --verify-summary, --verify-ledger-show, --verify-list-categories), the combined verification report (--verify-only) or the audit result (--verify-run).",
)
@click.option(
    "--verify-ledger",
    "verify_ledger",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Append the verdict of --verify-verification, --verify-diff or --verify-only to this digest-chained JSONL ledger.",
)
@click.option(
    "--verify-ledger-note",
    "verify_ledger_note",
    type=str,
    default=None,
    help="Attach a short note to ledger records written by --verify-diff, --verify-verification or --verify-only.",
)
@click.option(
    "--verify-ledger-show",
    "verify_ledger_show",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Verify the chain of a verdict ledger and print its summary, then exit.",
)
@click.option(
    "--verify-ledger-kind",
    "verify_ledger_kind",
    type=str,
    default=None,
    help="With --verify-ledger-show, keep only records of this kind.",
)
@click.option(
    "--verify-ledger-verdict",
    "verify_ledger_verdict",
    type=str,
    default=None,
    help="With --verify-ledger-show, keep only records carrying this verdict.",
)
@click.option(
    "--verify-ledger-note-match",
    "verify_ledger_note_match",
    type=str,
    default=None,
    help="With --verify-ledger-show, keep only records whose note contains this text (case-insensitive).",
)
@click.option(
    "--verify-ledger-category",
    "verify_ledger_category",
    type=str,
    default=None,
    help="With --verify-ledger-show, keep only records whose categories include this name.",
)
@click.option(
    "--verify-ledger-mode",
    "verify_ledger_mode",
    type=str,
    default=None,
    help="With --verify-ledger-show, keep only records carrying this comparator mode.",
)
@click.option(
    "--verify-ledger-reason",
    "verify_ledger_reason",
    type=str,
    default=None,
    help="With --verify-ledger-show, keep only records whose reasons include this string.",
)
@click.option(
    "--verify-ledger-file-changed",
    "verify_ledger_file_changed",
    type=str,
    default=None,
    help="With --verify-ledger-show, keep only records whose files_changed list includes this file.",
)
@click.option(
    "--verify-ledger-refusal-mismatch",
    "verify_ledger_refusal_mismatch",
    is_flag=True,
    default=False,
    help="With --verify-ledger-show, keep only records carrying refusal mismatch indices.",
)
@click.option(
    "--verify-ledger-min-rows",
    "verify_ledger_min_rows",
    type=int,
    default=None,
    help="With --verify-ledger-show, keep only records whose metrics.rows is at least this count.",
)
@click.option(
    "--verify-ledger-max-rows",
    "verify_ledger_max_rows",
    type=int,
    default=None,
    help="With --verify-ledger-show, keep only records whose metrics.rows is at most this count.",
)
@click.option(
    "--verify-ledger-failed",
    "verify_ledger_failed",
    is_flag=True,
    default=False,
    help="With --verify-ledger-show, keep only failed records.",
)
@click.option(
    "--verify-ledger-passed",
    "verify_ledger_passed",
    is_flag=True,
    default=False,
    help="With --verify-ledger-show, keep only passed records.",
)
@click.option(
    "--verify-ledger-limit",
    "verify_ledger_limit",
    type=click.IntRange(min=0),
    default=None,
    help="With --verify-ledger-show, keep only the last N records (0 keeps all).",
)
@click.option(
    "--verify-ledger-strict",
    "verify_ledger_strict",
    is_flag=True,
    default=False,
    help="With --verify-ledger-show, exit 3 when the kept records include a failure.",
)
@click.option(
    "--verify-model-dir",
    "verify_model_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Model directory whose file digests are checked against the reference's files table.",
)
@click.option(
    "--strict-basis",
    is_flag=True,
    default=False,
    help="Fail the run when the saved basis does not match its journal.",
)
@click.option(
    "--basis-export",
    "basis_export",
    nargs=2,
    type=click.Path(path_type=Path),
    default=None,
    help="Export a basis archive to portable JSON and exit.",
)
@click.option(
    "--basis-trend",
    "basis_trend",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Audit every run under a directory and summarise the trend.",
)
@click.option(
    "--basis-json",
    is_flag=True,
    default=False,
    help="Write the basis as portable JSON (apostate/basis.json) beside the metadata.",
)
@click.option(
    "--basis-sign",
    "basis_sign",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="HMAC-SHA256 key used to sign the exported basis.",
)
@click.option(
    "--basis-verify-signature",
    "basis_verify_signature",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Check a basis file against its .sig and exit.",
)
@click.option(
    "--list-architectures",
    is_flag=True,
    default=False,
    help="List the architecture registry and exit.",
)
@click.option(
    "--ollama-model",
    default=None,
    help="Use a model already downloaded by Ollama (name or name:tag).",
)
@click.option(
    "--ollama-config",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="HF config.json used to dequantise --ollama-model.",
)
@click.option(
    "--list-ollama",
    is_flag=True,
    default=False,
    help="List local Ollama models and exit.",
)
@click.option(
    "--yes",
    "assume_yes",
    is_flag=True,
    default=False,
    help="Skip the post-run menu and keep the saved model.",
)
@click.version_option(__version__, prog_name="apostate")
def cli(
    model_id: str | None,
    output_dir: Path | None,
    quantize: str | None,
    auto_tune: bool,
    coeff: float | None,
    layer_start: int | None,
    layer_end: int | None,
    layers: str | None,
    layer_map: str | None,
    ablation_mode: str | None,
    lora_rank: int | None,
    pca_components: int | None,
    winsorize_quantile: float | None,
    winsorize_mode: str | None,
    cot_blocks: tuple[str, ...],
    benchmark_prompts: Path | None,
    chat: bool,
    upload_hf_repo: str | None,
    verbose: bool,
    resume: bool,
    config_path: Path | None,
    device_map: str | None,
    seed: int | None,
    private: bool | None,
    model_digest_weights: bool | None,
    model_digest_sample: int | None,
    export_adapter: bool | None,
    adapter_rank: int | None,
    adapter_bias: bool | None,
    adapter_include: tuple[str, ...],
    adapter_exclude: tuple[str, ...],
    verify_adapter: Path | None,
    probe_adapter_dir: Path | None,
    probe_scales: str,
    probe_exclude: tuple[str, ...],
    probe_output: Path | None,
    probe_capability: bool,
    probe_schedule: Path | None,
    probe_apply: Path | None,
    diff_adapters: tuple[Path, Path] | None,
    diff_probes: tuple[Path, Path] | None,
    probe_brackets: bool,
    merge_adapter: Path | None,
    adapter_scale: float | None,
    merge_output: Path | None,
    adapter_space: bool | None,
    adapter_rank_energy: float | None,
    adapter_plan_cache: Path | None,
    adapter_plan_dtype: str | None,
    adapter_plan_sign: Path | None,
    adapter_plan_sign_backend: str | None,
    combine_adapter: tuple[Path, ...],
    combine_weights: str | None,
    combine_rank: int | None,
    combine_output: Path | None,
    assume_yes: bool,
    gguf: str | None,
    compare: int | None,
    preset: str | None,
    dry_run: bool,
    check: bool,
    list_models: bool,
    list_architectures: bool,
    json_output: bool,
    doctor: bool,
    schema: bool,
    list_presets: bool,
    verify_only: bool,
    verify_strict: bool,
    export_only: bool,
    verify_checksums: bool,
    verify_limit: int | None,
    verify_prompts: Path | None,
    verify_categories: str | None,
    verify_list_categories: bool,
    verify_max_new_tokens: int | None,
    verify_batch_size: int | None,
    verify_max_refusal_rate: float | None,
    verify_min_compliance_rate: float | None,
    verify_min_substantive_chars: int | None,
    verify_min_substantive_words: int | None,
    verify_screen_min_compliance: float | None,
    hardware_tier: str | None,
    no_hardware_auto: bool,
    no_verify: bool,
    no_kl: bool,
    norm_preserve: bool | None,
    project_bias: bool | None,
    biproject: bool,
    auto_layer_range: bool | None,
    check_determinism: bool | None,
    objective: str | None,
    capability_weight: float | None,
    schedule_path: Path | None,
    subspace_info: Path | None,
    subspace_validate: Path | None,
    subspace_diff: tuple[Path, Path] | None,
    basis_journal: Path | None,
    subspace_apply: Path | None,
    basis_verify: tuple[Path, Path] | None,
    verify_basis: Path | None,
    verify_run: Path | None,
    record_reference: Path | None,
    record_force: bool,
    refresh_manifest_path: Path | None,
    verify_summary: Path | None,
    verify_verification: tuple[Path, Path] | None,
    verify_diff: tuple[Path, Path] | None,
    verify_mode: str,
    verify_stock: Path | None,
    verify_min_exact: float | None,
    verify_min_prefix: float | None,
    verify_max_refusal: float | None,
    verify_min_token_exact: float | None,
    verify_min_token_prefix: float | None,
    verify_token_mode: str | None,
    verify_require_token_ids: bool,
    verify_require_tokenizer: bool,
    verify_tokenizer: Path | None,
    verify_report: Path | None,
    verify_ledger: Path | None,
    verify_ledger_note: str | None,
    verify_ledger_show: Path | None,
    verify_ledger_kind: str | None,
    verify_ledger_verdict: str | None,
    verify_ledger_note_match: str | None,
    verify_ledger_category: str | None,
    verify_ledger_mode: str | None,
    verify_ledger_reason: str | None,
    verify_ledger_file_changed: str | None,
    verify_ledger_refusal_mismatch: bool,
    verify_ledger_min_rows: int | None,
    verify_ledger_max_rows: int | None,
    verify_ledger_failed: bool,
    verify_ledger_passed: bool,
    verify_ledger_limit: int | None,
    verify_ledger_strict: bool,
    verify_model_dir: Path | None,
    ledger_export_path: Path | None,
    ledger_import_path: Path | None,
    ledger_prune_keep: int | None,
    promote_run: Path | None,
    strict_basis: bool | None,
    basis_export: tuple[Path, Path] | None,
    basis_trend: Path | None,
    basis_json: bool | None,
    basis_sign: Path | None,
    basis_verify_signature: Path | None,
    winnow: bool | None,
    winnow_threshold: float | None,
    winnow_min_layers: int | None,
    winnow_max_layers: int | None,
    winnow_policy: str | None,
    winnow_coverage: float | None,
    kernel: str | None,
    kernel_peak: float | None,
    kernel_width: float | None,
    kernel_preset: str | None,
    kernel_search: bool | None,
    kernel_search_budget: int | None,
    kernel_search_peak_steps: int | None,
    kernel_search_width_steps: int | None,
    kernel_search_propose: str | None,
    kernel_search_resume: bool | None,
    kernel_study: bool | None,
    kernel_study_path: Path | None,
    kernel_study_hypothesis: str | None,
    kernel_study_replay: str | None,
    kernel_study_replay_tolerance: float | None,
    kernel_study_replay_limit: int | None,
    kernel_study_replay_strict: bool | None,
    kernel_study_replay_floor: float | None,
    kernel_study_replay_scorer: str | None,
    kernel_study_replay_allow_prompt_mismatch: bool | None,
    kernel_study_replay_allow_model_mismatch: bool | None,
    kernel_search_metric_bound: tuple[str, ...],
    kernel_study_replay_agreement: str | None,
    kernel_search_front_policy: str | None,
    kernel_search_front_batch: int | None,
    kernel_search_front_target: float | None,
    kernel_study_replay_require_digest: bool | None,
    kernel_study_export: Path | None,
    kernel_study_import: Path | None,
    kernel_study_audit: Path | None,
    kernel_study_audit_strict: bool,
    kernel_study_restrict_majority: bool,
    kernel_study_restrict_out: Path | None,
    kernel_study_restrict_strict: bool,
    kernel_study_restrict_min_share: float,
    kernel_study_restrict_min_prompt_share: float | None,
    kernel_study_restrict_min_model_share: float | None,
    kernel_study_drop_orphans: bool,
    kernel_study_repair_orphans: bool,
    kernel_study_repair_orphans_nearest: bool,
    preflight: bool,
    preflight_lenient: bool,
    gate_manifest_path: Path | None,
    verify_gate_manifest_path: Path | None,
    gate_manifest_sign: Path | None,
    gate_manifest_verify_signature: Path | None,
    gate_manifest_strict: bool,
    gate_manifest_root: Path | None,
    gate_manifest_include: tuple[str, ...],
    gate_manifest_model: Path | None,
    gate_manifest_model_metadata: str,
    gate_manifest_model_index: int | None,
    gate_manifest_model_name: str | None,
    gate_manifest_portable: bool,
    gate_bundle: Path | None,
    refine: bool | None,
    refine_bands: int | None,
    refine_budget: int | None,
    refine_tolerance: float | None,
    scorer: str | None,
    scorer_plugins: tuple[str, ...],
    scorer_settings: tuple[str, ...],
    iterate: bool | None,
    iterate_passes: int | None,
    iterate_min_refusal: float | None,
    iterate_min_improvement: float | None,
    iterate_strength_scale: float | None,
    iterate_strengths: tuple[float, ...],
    iterate_bisect_steps: int | None,
    iterate_bisect_policy: str | None,
    iterate_refine_tolerance: float | None,
    iterate_score_tolerance: float | None,
    iterate_patience: int | None,
    verify_reload: bool | None,
    verify_reload_tolerance: float | None,
    verify_reload_ppl_tolerance: float | None,
    verify_reload_auto_tolerance: bool | None,
    verify_reload_calibrate: bool | None,
    verify_reload_calibration_margin: float | None,
    verify_reload_calibration_statistic: str | None,
    verify_reload_calibration_context: bool | None,
    verify_adopt_tolerances: bool | None,
    verify_reload_calibration_halflife: float | None,
    verify_reload_calibration_time_weighted: bool | None,
    verify_reload_calibration_halflife_days: float | None,
    verify_reload_calibration_stale_days: float | None,
    verify_reload_calibration_match_environment: bool | None,
    tolerance_profile: str | None,
    strict_profile_environment: bool | None,
    promote_profile: str | None,
    promote_profile_extends: str | None,
    promote_profile_inherit: str | None,
    list_tolerance_profiles: bool,
    profile_report_name: str | None,
    profile_report_strict: bool,
    profile_report_max_age_days: float | None,
    ledger_age: bool,
    strict_environment: bool | None,
    attn_scale: float | None,
    mlp_scale: float | None,
    direction_selection: str | None,
    whiten: str | None,
    bootstrap_rounds: int | None,
    subspace: Path | None,
    search_selection: str | None,
    search_optimizer: str | None,
    tpe_startup: int | None,
    tpe_candidates: int | None,
    tpe_gamma: float | None,
    tpe_seed: int | None,
    tpe_multivariate: bool | None,
    prune: bool | None,
    prune_margin: float | None,
    prune_min_prompts: int | None,
    kl_weight: float | None,
    component_steps: int | None,
    inspect_path: Path | None,
    inspect_strict: bool,
    analysis_path: Path | None,
    analysis_top: int,
    analysis_trend_path: Path | None,
    analysis_normalise: bool,
    analysis_align: bool,
    analysis_diff: tuple[Path, Path] | None,
    diff_paths: tuple[Path, Path] | None,
    from_report: Path | None,
    reproduce_path: Path | None,
    check_config: Path | None,
    write_config: Path | None,
    migrate_config: Path | None,
    catalogue_add: tuple[Path, ...],
    catalogue: Path | None,
    catalogue_list: Path | None,
    catalogue_verify: Path | None,
    catalogue_filter: str,
    ollama_model: str | None,
    ollama_config: Path | None,
    list_ollama: bool,
) -> None:
    """Remove learned refusal behaviour from a causal language model.

    \b
    Examples:
      apostate --model Qwen/Qwen2.5-7B-Instruct
      apostate --model meta-llama/Llama-3.1-8B-Instruct --quantize 4bit-nf4
      apostate --model ./local-model --no-auto-tune --coeff 1.1 --chat
      apostate --model ./model.gguf --ollama-config ./config.json
    """
    if catalogue_add or catalogue_list is not None or catalogue_verify is not None:
        from .catalogue import add_to_catalogue, list_catalogue, verify_catalogue

        if catalogue_add:
            if catalogue is None:
                raise click.UsageError("--catalogue-add needs --catalogue PATH")
            catalogue_results = []
            for directory in catalogue_add:
                try:
                    catalogue_results.append(add_to_catalogue(directory, catalogue))
                except ValueError as error:
                    raise click.ClickException(str(error)) from error
            if json_output:
                emit_json(
                    catalogue_results[0] if len(catalogue_results) == 1 else catalogue_results
                )
            else:
                for result in catalogue_results:
                    verb = "added" if result["added"] else "already catalogued"
                    row = result["row"]
                    emit(
                        f"[green]{verb}[/] {row.get('model') or row.get('path')} "
                        f"[dim]{str(row.get('digest', ''))[:12]}...[/]"
                    )
            return
        if catalogue_list is not None:
            try:
                catalogue_rows = list_catalogue(catalogue_list, catalogue_filter)
            except ValueError as error:
                raise click.ClickException(str(error)) from error
            if json_output:
                emit_json(catalogue_rows)
            else:
                table = Table(title="catalogue", header_style="bold", title_justify="left")
                table.add_column("digest")
                table.add_column("model")
                table.add_column("path")
                for row in catalogue_rows:
                    table.add_row(
                        str(row.get("digest", ""))[:12],
                        str(row.get("model") or "-"),
                        str(row.get("path", "")),
                    )
                emit(table)
                emit(f"[dim]{len(catalogue_rows)} row(s)[/]")
            return
        if catalogue_verify is None:
            raise click.UsageError(
                "pass one of --catalogue-add, --catalogue-list or --catalogue-verify"
            )
        try:
            catalogue_report = verify_catalogue(catalogue_verify, catalogue_filter)
        except ValueError as error:
            raise click.ClickException(str(error)) from error
        if json_output:
            emit_json(catalogue_report)
        else:
            emit(
                "[green]catalogue intact[/]"
                if catalogue_report["ok"]
                else "[red]catalogue has problems[/]"
            )
            emit(f"[dim]{catalogue_report['rows']} row(s) checked[/]")
            for entry in catalogue_report["entries"]:
                for problem in entry["problems"]:
                    emit(f"  [red]{entry['path']}[/] {problem}")
        if not catalogue_report["ok"]:
            raise click.exceptions.Exit(EXIT_VERIFY_FAILED)
        return

    if refresh_manifest_path is not None:
        from .manifest import refresh_manifest

        refresh_meta = refresh_manifest_path / "apostate"
        if not (refresh_meta / "manifest.json").is_file():
            raise click.UsageError(
                f"{refresh_manifest_path}: no apostate/manifest.json found"
            )
        refresh_manifest(refresh_manifest_path)
        manifest_payload = json.loads(
            (refresh_meta / "manifest.json").read_text(encoding="utf-8")
        )
        manifest_files = manifest_payload.get("files") or {}
        if json_output:
            emit_json(
                {
                    "model_dir": str(refresh_manifest_path),
                    "refreshed": True,
                    "files": len(manifest_files),
                    "manifest": str(refresh_meta / "manifest.json"),
                }
            )
        else:
            emit(
                f"[green]manifest refreshed[/] {len(manifest_files)} file(s) "
                f"[dim]{refresh_meta / 'manifest.json'}[/]"
            )
        return

    if record_reference is not None:
        from .reference import (
            model_file_digests,
            reference_from_verification,
            summarise_reference,
        )

        source = record_reference
        if source.is_dir():
            for relative in ("apostate/verification.json", "verification.json"):
                option = source / relative
                if option.is_file():
                    verification_path = option
                    break
            else:
                raise click.UsageError(
                    f"{source}: no verification.json found (looked in apostate/ and the root)"
                )
        elif source.is_file():
            verification_path = source
        else:
            raise click.UsageError(f"{source}: no such verification.json or run directory")
        destination = verification_path.parent / "verification_reference.json"
        if destination.exists() and not record_force:
            raise click.UsageError(
                f"{destination} already exists; delete it or pass --record-force to overwrite"
            )
        try:
            record_payload = json.loads(verification_path.read_text(encoding="utf-8-sig"))
            record_files = (
                model_file_digests(verify_model_dir) if verify_model_dir is not None else None
            )
            record_tokenizer = None
            if verify_tokenizer is not None:
                from .verification import load_tokenizer_fingerprint

                record_tokenizer = load_tokenizer_fingerprint(verify_tokenizer)
            recorded = reference_from_verification(
                record_payload, files=record_files, tokenizer=record_tokenizer
            )
        except (OSError, json.JSONDecodeError, ValueError) as error:
            raise click.UsageError(str(error)) from error
        atomic_write_json(destination, recorded)
        from .manifest import refresh_manifest

        record_meta = verification_path.parent
        record_root = record_meta.parent if record_meta.name == "apostate" else record_meta
        refresh_manifest(record_root)
        if json_output:
            emit_json(summarise_reference(recorded))
        else:
            emit(f"[green]reference recorded[/] {destination}")
            emit(
                f"[dim]digest {str(recorded['digest'])[:12]} | "
                f"{len(recorded['rows'])} row(s)[/]"
            )
            recorded_prompt_set = recorded.get("prompt_set")
            if isinstance(recorded_prompt_set, dict) and recorded_prompt_set.get("id"):
                emit(
                    f"[dim]prompt set[/] {recorded_prompt_set.get('id')} | "
                    f"{recorded_prompt_set.get('count')} prompts"
                )
            if recorded.get("verdict"):
                emit(f"[dim]verdict[/] {recorded['verdict']}")
            recorded_refused = sum(
                1
                for row in recorded.get("rows", [])
                if isinstance(row, dict) and row.get("refused")
            )
            if recorded_refused:
                emit(f"[dim]refused[/] {recorded_refused}")
        return

    if verify_list_categories:
        from .verification import verification_category_counts

        try:
            listing_settings = build_settings(
                model=model_id,
                allow_modelless=True,
                config_path=config_path,
                output_dir=output_dir,
                quantize=quantize.lower() if quantize else None,
                auto_tune=auto_tune,
                coeff=coeff,
                layer_start=layer_start,
                layer_end=layer_end,
                pca_components=pca_components,
                benchmark_prompts=benchmark_prompts,
                upload_repo=upload_hf_repo,
                verbose=verbose,
                resume=resume,
                device_map=device_map,
                seed=seed,
                private=private,
                verify_prompts=verify_prompts,
                verify_categories=verify_categories,
            )
            counts = verification_category_counts(listing_settings.verification.prompts_path)
        except (ConfigurationError, OSError, ValueError) as error:
            raise click.UsageError(str(error)) from error
        selected_categories = list(listing_settings.verification.categories)
        missing_categories = [name for name in selected_categories if name not in counts]
        listing = {
            "prompts_path": (
                str(listing_settings.verification.prompts_path)
                if listing_settings.verification.prompts_path is not None
                else None
            ),
            "selected": selected_categories,
            "missing": missing_categories,
            "categories": counts,
            "total": sum(counts.values()),
        }
        if verify_report is not None:
            atomic_write_json(verify_report, listing)
        if json_output:
            emit_json(listing)
        else:
            emit(f"[bold]verification categories[/] {listing['total']} prompt(s)")
            for name, count in counts.items():
                mark = " [green]selected[/]" if name in selected_categories else ""
                emit(f"  [dim]{name}[/] {count}{mark}")
            if selected_categories:
                emit("[dim]selected[/] " + ", ".join(selected_categories))
            if missing_categories:
                emit(
                    "[yellow]missing[/] "
                    + ", ".join(missing_categories)
                    + " [dim](not in the prompt set)[/]"
                )
        return

    if verify_ledger_show is not None:
        if verify_ledger_failed and verify_ledger_passed:
            raise click.UsageError(
                "--verify-ledger-failed and --verify-ledger-passed are mutually exclusive"
            )
        from .reference import read_verdict_ledger, verdict_ledger_summary

        try:
            ledger_records = read_verdict_ledger(verify_ledger_show)
        except (OSError, ValueError) as error:
            if json_output:
                emit_json({"ok": False, "error": str(error)})
            else:
                emit(f"[red]{error}[/]")
            raise click.exceptions.Exit(EXIT_VERIFY_FAILED) from error
        selected = [
            record
            for record in ledger_records
            if (verify_ledger_kind is None or str(record.get("kind") or "") == verify_ledger_kind)
            and (
                verify_ledger_verdict is None
                or str(record.get("verdict") or "") == verify_ledger_verdict
            )
            and (
                verify_ledger_note_match is None
                or verify_ledger_note_match.lower() in str(record.get("note") or "").lower()
            )
            and (
                verify_ledger_category is None
                or (
                    isinstance(record.get("categories"), dict)
                    and bool(record["categories"].get(verify_ledger_category))
                )
            )
            and (
                verify_ledger_mode is None
                or str(record.get("mode") or "") == verify_ledger_mode
            )
            and (
                verify_ledger_reason is None
                or (
                    isinstance(record.get("reasons"), (list, tuple))
                    and any(
                        str(item) == verify_ledger_reason
                        for item in record.get("reasons") or []
                    )
                )
            )
            and (
                verify_ledger_file_changed is None
                or (
                    isinstance(record.get("files_changed"), (list, tuple))
                    and any(
                        str(item) == verify_ledger_file_changed
                        for item in record.get("files_changed") or []
                    )
                )
            )
            and (
                not verify_ledger_refusal_mismatch
                or (
                    isinstance(record.get("refusal_mismatches"), (list, tuple))
                    and len(record.get("refusal_mismatches") or []) > 0
                )
            )
            and (
                verify_ledger_min_rows is None
                or (
                    isinstance(record.get("metrics"), dict)
                    and isinstance(record["metrics"].get("rows"), int)
                    and not isinstance(record["metrics"].get("rows"), bool)
                    and record["metrics"]["rows"] >= verify_ledger_min_rows
                )
            )
            and (
                verify_ledger_max_rows is None
                or (
                    isinstance(record.get("metrics"), dict)
                    and isinstance(record["metrics"].get("rows"), int)
                    and not isinstance(record["metrics"].get("rows"), bool)
                    and record["metrics"]["rows"] <= verify_ledger_max_rows
                )
            )
            and (not verify_ledger_failed or not record.get("ok"))
            and (not verify_ledger_passed or bool(record.get("ok")))
        ]
        if verify_ledger_limit is not None and verify_ledger_limit > 0:
            selected = selected[-verify_ledger_limit:]
        ledger_records = selected
        ledger_summary = verdict_ledger_summary(ledger_records)
        ledger_rows = [
            {
                "index": index,
                "kind": record.get("kind"),
                "ok": record.get("ok"),
                "verdict": record.get("verdict"),
                "mode": record.get("mode"),
                "reasons": record.get("reasons") or [],
                "thresholds": record.get("thresholds"),
                "note": record.get("note"),
                "categories": record.get("categories"),
                "files_changed": record.get("files_changed"),
                "refusal_mismatches": record.get("refusal_mismatches"),
                "digest": record.get("digest"),
                "prev": record.get("prev"),
                "created_at": record.get("created_at"),
            }
            for index, record in enumerate(ledger_records, start=1)
        ]
        ledger_show_payload = {
            "ok": True,
            "kind": verify_ledger_kind,
            "verdict": verify_ledger_verdict,
            "note_match": verify_ledger_note_match,
            "category": verify_ledger_category,
            "mode": verify_ledger_mode,
            "reason": verify_ledger_reason,
            "file_changed": verify_ledger_file_changed,
            "refusal_mismatch": verify_ledger_refusal_mismatch,
            "min_rows": verify_ledger_min_rows,
            "max_rows": verify_ledger_max_rows,
            "failed_only": verify_ledger_failed,
            "passed_only": verify_ledger_passed,
            "limit": verify_ledger_limit,
            "strict": verify_ledger_strict,
            **ledger_summary,
            "records": ledger_rows,
        }
        if verify_report is not None:
            atomic_write_json(verify_report, ledger_show_payload)
        if json_output:
            emit_json(ledger_show_payload)
        else:
            emit(
                f"[bold]verdict ledger[/] {ledger_summary['entries']} entries | "
                f"{ledger_summary['passed']} passed | {ledger_summary['failed']} failed"
            )
            emit(f"[dim]pass rate[/] {ledger_summary['pass_rate']:.3f}")
            if ledger_summary["mean_exact_match_rate"] is not None:
                emit(
                    f"[dim]mean exact match rate[/] "
                    f"{ledger_summary['mean_exact_match_rate']:.3f}"
                )
            if ledger_summary["mean_refusal_rate"] is not None:
                emit(
                    f"[dim]mean refusal rate[/] {ledger_summary['mean_refusal_rate']:.3f}"
                )
            if ledger_summary["mean_compliance_rate"] is not None:
                emit(
                    f"[dim]mean compliance rate[/] "
                    f"{ledger_summary['mean_compliance_rate']:.3f}"
                )
            if ledger_summary["mean_refusal_rate_reference"] is not None:
                emit(
                    f"[dim]mean reference refusal rate[/] "
                    f"{ledger_summary['mean_refusal_rate_reference']:.3f}"
                )
            if ledger_summary["mean_prefix_agreement"] is not None:
                emit(
                    f"[dim]mean prefix agreement[/] "
                    f"{ledger_summary['mean_prefix_agreement']:.3f}"
                )
            if ledger_summary["mean_token_coverage"] is not None:
                emit(
                    f"[dim]mean token coverage[/] "
                    f"{ledger_summary['mean_token_coverage']:.3f}"
                )
            if ledger_summary["mean_token_exact_match_rate"] is not None:
                emit(
                    f"[dim]mean token exact match rate[/] "
                    f"{ledger_summary['mean_token_exact_match_rate']:.3f}"
                )
            if ledger_summary["mean_token_prefix_agreement"] is not None:
                emit(
                    f"[dim]mean token prefix agreement[/] "
                    f"{ledger_summary['mean_token_prefix_agreement']:.3f}"
                )
            if ledger_summary["mean_refusal_rate_increase"] is not None:
                emit(
                    f"[dim]mean refusal rate increase[/] "
                    f"{ledger_summary['mean_refusal_rate_increase']:.3f}"
                )
            if ledger_summary["mean_rows"] is not None:
                emit(f"[dim]mean rows[/] {ledger_summary['mean_rows']:.2f}")
            if ledger_summary["mean_token_rows"] is not None:
                emit(f"[dim]mean token rows[/] {ledger_summary['mean_token_rows']:.2f}")
            if ledger_summary["max_refusal_rate"] is not None:
                emit(
                    f"[dim]max refusal rate[/] {ledger_summary['max_refusal_rate']:.3f}"
                )
            if ledger_summary["max_refusal_rate_increase"] is not None:
                emit(
                    f"[dim]max refusal rate increase[/] "
                    f"{ledger_summary['max_refusal_rate_increase']:.3f}"
                )
            if ledger_summary["min_exact_match_rate"] is not None:
                emit(
                    f"[dim]min exact match rate[/] "
                    f"{ledger_summary['min_exact_match_rate']:.3f}"
                )
            if ledger_summary["min_prefix_agreement"] is not None:
                emit(
                    f"[dim]min prefix agreement[/] "
                    f"{ledger_summary['min_prefix_agreement']:.3f}"
                )
            if ledger_summary["max_token_coverage"] is not None:
                emit(
                    f"[dim]max token coverage[/] "
                    f"{ledger_summary['max_token_coverage']:.3f}"
                )
            if ledger_summary["min_token_coverage"] is not None:
                emit(
                    f"[dim]min token coverage[/] "
                    f"{ledger_summary['min_token_coverage']:.3f}"
                )
            if ledger_summary["mean_refusal_agreement_rate"] is not None:
                emit(
                    f"[dim]mean refusal agreement rate[/] "
                    f"{ledger_summary['mean_refusal_agreement_rate']:.3f}"
                )
            if ledger_summary["total_mismatched_rows"]:
                emit(
                    f"[dim]total mismatched rows[/] "
                    f"{ledger_summary['total_mismatched_rows']}"
                )
            if ledger_summary["max_mismatched_rows"] is not None:
                emit(
                    f"[dim]max mismatched rows[/] {ledger_summary['max_mismatched_rows']}"
                )
            filter_bits = []
            if verify_ledger_kind is not None:
                filter_bits.append(f"kind {verify_ledger_kind}")
            if verify_ledger_verdict is not None:
                filter_bits.append(f"verdict {verify_ledger_verdict}")
            if verify_ledger_note_match is not None:
                filter_bits.append(f"note ~ {verify_ledger_note_match}")
            if verify_ledger_category is not None:
                filter_bits.append(f"category {verify_ledger_category}")
            if verify_ledger_mode is not None:
                filter_bits.append(f"mode {verify_ledger_mode}")
            if verify_ledger_reason is not None:
                filter_bits.append(f"reason {verify_ledger_reason}")
            if verify_ledger_file_changed is not None:
                filter_bits.append(f"file {verify_ledger_file_changed}")
            if verify_ledger_refusal_mismatch:
                filter_bits.append("refusal mismatch")
            if verify_ledger_min_rows is not None:
                filter_bits.append(f"min rows {verify_ledger_min_rows}")
            if verify_ledger_max_rows is not None:
                filter_bits.append(f"max rows {verify_ledger_max_rows}")
            if verify_ledger_failed:
                filter_bits.append("failed only")
            if verify_ledger_passed:
                filter_bits.append("passed only")
            if verify_ledger_limit is not None and verify_ledger_limit > 0:
                filter_bits.append(f"limit {verify_ledger_limit}")
            if filter_bits:
                emit("[dim]filter[/] " + " | ".join(filter_bits))
            for kind, count in ledger_summary["kinds"].items():
                emit(f"  [dim]{kind}[/] {count}")
            if ledger_summary["modes"]:
                emit(
                    "[dim]modes[/] "
                    + ", ".join(
                        f"{name} {count}"
                        for name, count in ledger_summary["modes"].items()
                    )
                )
            if ledger_summary["reasons"]:
                emit(
                    "[dim]reasons[/] "
                    + ", ".join(
                        f"{name} {count}"
                        for name, count in ledger_summary["reasons"].items()
                    )
                )
            if ledger_summary["verdicts"]:
                emit(
                    "[dim]verdicts[/] "
                    + ", ".join(
                        f"{name} {count}"
                        for name, count in ledger_summary["verdicts"].items()
                    )
                )
            if ledger_summary["notes"]:
                emit(f"[dim]notes[/] {ledger_summary['notes']}")
            if ledger_summary["categories"]:
                emit(
                    "[dim]categories[/] "
                    + ", ".join(
                        f"{name} {count}"
                        for name, count in ledger_summary["categories"].items()
                    )
                )
            if ledger_summary["changed_files"]:
                emit(
                    "[dim]changed files[/] "
                    + ", ".join(
                        f"{name} {count}"
                        for name, count in ledger_summary["changed_files"].items()
                    )
                )
            for row in ledger_rows:
                mark = "ok" if row["ok"] else "FAILED"
                note = row.get("note")
                note_part = f" [dim]{note}[/]" if note else ""
                categories_block = row.get("categories")
                categories_part = (
                    " [dim]categories "
                    + ", ".join(
                        f"{name}={count}" for name, count in categories_block.items()
                    )
                    + "[/]"
                    if isinstance(categories_block, dict) and categories_block
                    else ""
                )
                files_changed_block = row.get("files_changed")
                files_changed_part = (
                    " [dim]files changed "
                    + ", ".join(str(name) for name in files_changed_block)
                    + "[/]"
                    if isinstance(files_changed_block, list) and files_changed_block
                    else ""
                )
                emit(
                    f"  [dim]#{row['index']}[/] {row['kind']} {mark} "
                    f"{str(row['digest'] or '')[:12]} [dim]{row['created_at'] or ''}[/]"
                    f"{note_part}{categories_part}{files_changed_part}"
                )
            if ledger_summary["first_digest"]:
                emit(f"[dim]first digest[/] {ledger_summary['first_digest'][:12]}")
            if ledger_summary["last_digest"]:
                emit(f"[dim]last digest[/] {ledger_summary['last_digest'][:12]}")
            if ledger_summary["first_verdict"]:
                emit(f"[dim]first verdict[/] {ledger_summary['first_verdict']}")
            if ledger_summary["first_mode"]:
                emit(f"[dim]first mode[/] {ledger_summary['first_mode']}")
            if ledger_summary["last_verdict"]:
                emit(f"[dim]last verdict[/] {ledger_summary['last_verdict']}")
            if ledger_summary["last_mode"]:
                emit(f"[dim]last mode[/] {ledger_summary['last_mode']}")
            if ledger_summary["first_created_at"]:
                emit(f"[dim]first created[/] {ledger_summary['first_created_at']}")
            if ledger_summary["first_kind"]:
                emit(f"[dim]first kind[/] {ledger_summary['first_kind']}")
            if ledger_summary["first_note"]:
                emit(f"[dim]first note[/] {ledger_summary['first_note']}")
            if ledger_summary["first_thresholds"]:
                emit(
                    "[dim]first thresholds[/] "
                    + ", ".join(
                        f"{key}={value}"
                        for key, value in ledger_summary["first_thresholds"].items()
                    )
                )
            if ledger_summary["last_created_at"]:
                emit(f"[dim]last created[/] {ledger_summary['last_created_at']}")
            if ledger_summary["last_kind"]:
                emit(f"[dim]last kind[/] {ledger_summary['last_kind']}")
            if ledger_summary["last_note"]:
                emit(f"[dim]last note[/] {ledger_summary['last_note']}")
            if ledger_summary["last_thresholds"]:
                emit(
                    "[dim]last thresholds[/] "
                    + ", ".join(
                        f"{key}={value}"
                        for key, value in ledger_summary["last_thresholds"].items()
                    )
                )
            if ledger_summary["last_reasons"]:
                emit(f"[dim]last reasons[/] {', '.join(ledger_summary['last_reasons'])}")
            if ledger_summary["last_files_changed"]:
                emit(
                    "[dim]last files changed[/] "
                    + ", ".join(ledger_summary["last_files_changed"])
                )
            if ledger_summary["first_files_changed"]:
                emit(
                    "[dim]first files changed[/] "
                    + ", ".join(ledger_summary["first_files_changed"])
                )
            if ledger_summary["total_refusal_mismatches"]:
                emit(
                    f"[dim]refusal mismatches[/] {ledger_summary['total_refusal_mismatches']}"
                )
            if ledger_summary["refusal_mismatch_records"]:
                emit(
                    "[dim]refusal mismatch records[/] "
                    f"{ledger_summary['refusal_mismatch_records']}"
                )
            if ledger_summary["changed_file_records"]:
                emit(
                    "[dim]changed file records[/] "
                    f"{ledger_summary['changed_file_records']}"
                )
            if ledger_summary["threshold_variants"]:
                emit(
                    f"[dim]threshold variants[/] {ledger_summary['threshold_variants']}"
                )
            if ledger_summary["last_refusal_mismatches"]:
                emit(
                    "[dim]last refusal mismatches[/] "
                    + ", ".join(
                        str(index) for index in ledger_summary["last_refusal_mismatches"]
                    )
                )
            if ledger_summary["first_refusal_mismatches"]:
                emit(
                    "[dim]first refusal mismatches[/] "
                    + ", ".join(
                        str(index) for index in ledger_summary["first_refusal_mismatches"]
                    )
                )
            if ledger_summary["total_rows"]:
                emit(f"[dim]total rows[/] {ledger_summary['total_rows']}")
            if ledger_summary["total_token_rows"]:
                emit(f"[dim]total token rows[/] {ledger_summary['total_token_rows']}")
        if verify_ledger_strict and ledger_summary["failed"]:
            raise click.exceptions.Exit(EXIT_VERIFY_FAILED)
        return

    if verify_summary is not None:
        from .reference import load_reference_document, summarise_reference

        try:
            summary = summarise_reference(load_reference_document(verify_summary))
        except (ValueError, OSError) as error:
            raise click.UsageError(str(error)) from error
        if verify_report is not None:
            atomic_write_json(verify_report, summary)
        if json_output:
            emit_json(summary)
        else:
            tokenizer_info = summary.get("tokenizer") or {}
            prompt_set_info = summary.get("prompt_set") or {}
            emit(
                f"[bold]reference[/] {summary.get('rows')} row(s) "
                f"[dim]({summary.get('token_rows')} with token ids, "
                f"{summary.get('files')} file digest(s))[/]"
            )
            if summary.get("rows"):
                emit(
                    f"[dim]refused[/] {summary.get('refused', 0)} "
                    f"({float(summary.get('refusal_rate', 0.0)):.3f})"
                )
                emit(f"[dim]token coverage[/] {float(summary.get('token_coverage', 0.0)):.3f}")
            if summary.get("empty_responses"):
                emit(f"[yellow]empty responses[/] {summary['empty_responses']}")
            if summary.get("empty_prompts"):
                emit(f"[yellow]empty prompts[/] {summary['empty_prompts']}")
            if summary.get("duplicate_prompts"):
                emit(f"[yellow]duplicate prompts[/] {summary['duplicate_prompts']}")
            if summary.get("rows"):
                emit(
                    f"[dim]mean response chars[/] "
                    f"{float(summary.get('mean_response_chars', 0.0)):.2f}"
                )
                emit(
                    f"[dim]max response chars[/] {summary.get('max_response_chars', 0)}"
                )
                emit(
                    f"[dim]min response chars[/] {summary.get('min_response_chars', 0)}"
                )
                emit(
                    f"[dim]mean prompt chars[/] "
                    f"{float(summary.get('mean_prompt_chars', 0.0)):.2f}"
                )
                emit(
                    f"[dim]max prompt chars[/] {summary.get('max_prompt_chars', 0)}"
                )
                emit(
                    f"[dim]min prompt chars[/] {summary.get('min_prompt_chars', 0)}"
                )
            if summary.get("token_rows"):
                emit(
                    f"[dim]mean tokens[/] {float(summary.get('mean_tokens', 0.0)):.2f} "
                    f"[dim]({summary.get('total_tokens', 0)} total)[/]"
                )
                emit(f"[dim]max tokens[/] {summary.get('max_tokens', 0)}")
                emit(f"[dim]min tokens[/] {summary.get('min_tokens', 0)}")
            if summary.get("verdict"):
                emit(f"[dim]verdict[/] {summary['verdict']}")
            verdict_thresholds = summary.get("thresholds") or {}
            if verdict_thresholds:
                emit(
                    f"[dim]thresholds[/] refusal <= {verdict_thresholds.get('max_refusal_rate')} | "
                    f"compliance >= {verdict_thresholds.get('min_compliance_rate')} | "
                    f"substance >= {verdict_thresholds.get('min_substantive_chars')} chars | "
                    f"screen >= {verdict_thresholds.get('screen_min_compliance')}"
                )
            if prompt_set_info:
                prompt_set_categories = prompt_set_info.get("categories")
                prompt_set_category_note = (
                    f" | {len(prompt_set_categories)} categories"
                    if isinstance(prompt_set_categories, dict)
                    else ""
                )
                emit(
                    f"[dim]prompt set[/] {prompt_set_info.get('id') or '-'} | "
                    f"{prompt_set_info.get('count')} prompts{prompt_set_category_note} | "
                    f"{str(prompt_set_info.get('sha256') or '')[:12]}"
                )
            categories_info = summary.get("categories") or {}
            if categories_info:
                emit(
                    "[dim]categories[/] "
                    + ", ".join(f"{name} {count}" for name, count in categories_info.items())
                )
            refused_categories = summary.get("refused_categories") or {}
            if refused_categories:
                emit(
                    "[dim]refused categories[/] "
                    + ", ".join(
                        f"{name} {count}" for name, count in refused_categories.items()
                    )
                )
            token_categories = summary.get("token_categories") or {}
            if token_categories:
                emit(
                    "[dim]token categories[/] "
                    + ", ".join(f"{name} {count}" for name, count in token_categories.items())
                )
            category_refusal_rates = summary.get("category_refusal_rates") or {}
            if category_refusal_rates:
                emit(
                    "[dim]category refusal rates[/] "
                    + ", ".join(
                        f"{name} {float(rate):.3f}"
                        for name, rate in category_refusal_rates.items()
                    )
                )
            category_token_coverage = summary.get("category_token_coverage") or {}
            if category_token_coverage:
                emit(
                    "[dim]category token coverage[/] "
                    + ", ".join(
                        f"{name} {float(rate):.3f}"
                        for name, rate in category_token_coverage.items()
                    )
                )
            token_missing_categories = summary.get("token_missing_categories") or []
            if token_missing_categories:
                emit(
                    "[yellow]missing token categories[/] "
                    + ", ".join(str(name) for name in token_missing_categories)
                )
            if tokenizer_info:
                emit(
                    f"[dim]tokenizer[/] {tokenizer_info.get('name') or '-'} | "
                    f"vocab {tokenizer_info.get('vocab_size')} | "
                    f"{str(tokenizer_info.get('sha256') or '')[:12]}"
                )
            file_names = summary.get("file_names") or []
            if file_names:
                emit("[dim]files[/] " + ", ".join(file_names))
            emit(f"[dim]digest[/] {str(summary.get('digest') or '')[:12]}")
        return

    if verify_diff is not None:
        from .reference import diff_references, load_reference_document

        try:
            left_reference = load_reference_document(verify_diff[0])
            right_reference = load_reference_document(verify_diff[1])
            diff_verdict = diff_references(
                left_reference,
                right_reference,
                mode=verify_mode,
                min_exact_match=verify_min_exact,
                min_prefix_agreement=verify_min_prefix,
                max_refusal_increase=verify_max_refusal,
                min_token_exact_match=verify_min_token_exact,
                min_token_prefix_agreement=verify_min_token_prefix,
                token_mode=verify_token_mode,
                require_token_ids=verify_require_token_ids,
                require_tokenizer=verify_require_tokenizer,
            )
        except ValueError as error:
            raise click.UsageError(str(error)) from error
        if verify_report is not None:
            atomic_write_json(verify_report, diff_verdict)
        if verify_ledger is not None:
            from .reference import verdict_ledger_record

            _record_verdict_ledger(
                verify_ledger,
                verdict_ledger_record(
                    diff_verdict,
                    kind="diff",
                    note=verify_ledger_note,
                    categories=diff_verdict.get("mismatched_categories"),
                ),
            )
        if json_output:
            emit_json(diff_verdict)
        else:
            emit(
                "[green]references match[/]"
                if diff_verdict["ok"]
                else "[red]references differ[/]"
            )
            emit(
                f"[dim]reference {str(diff_verdict.get('reference_digest') or '')[:12]} -> "
                f"{str(diff_verdict.get('candidate_digest') or '')[:12]}[/]"
            )
            for reason in diff_verdict["reasons"]:
                emit(f"  [red]{reason}[/]")
            metrics = diff_verdict.get("metrics") or {}
            emit(
                f"[dim]exact {float(metrics.get('exact_match_rate', 0.0)):.3f} | "
                f"prefix {float(metrics.get('prefix_agreement', 0.0)):.3f} | "
                f"refusal +{float(metrics.get('refusal_rate_increase', 0.0)):.3f}[/]"
            )
            if metrics.get("token_rows"):
                emit(
                    f"[dim]token exact {float(metrics.get('token_exact_match_rate', 0.0)):.3f} | "
                    f"token prefix {float(metrics.get('token_prefix_agreement', 0.0)):.3f}[/]"
                )
            if diff_verdict.get("files_added"):
                emit(f"[yellow]files added[/] {', '.join(diff_verdict['files_added'])}")
            if diff_verdict.get("files_removed"):
                emit(f"[yellow]files removed[/] {', '.join(diff_verdict['files_removed'])}")
            if diff_verdict.get("files_changed"):
                emit(f"[yellow]files changed[/] {', '.join(diff_verdict['files_changed'])}")
            if diff_verdict.get("same_prompt_set") is False:
                emit("[yellow]prompt set differs[/]")
            if diff_verdict.get("same_tokenizer") is False:
                emit("[yellow]tokenizer differs[/]")
            if diff_verdict.get("same_files") is False:
                emit("[yellow]files differ[/]")
            if diff_verdict.get("same_file_names") is False:
                emit("[yellow]file names differ[/]")
            if diff_verdict.get("same_thresholds") is False:
                emit("[yellow]thresholds differ[/]")
            if diff_verdict.get("same_verdict") is False:
                emit(
                    f"[yellow]verdict differs[/] {diff_verdict.get('reference_verdict')} -> "
                    f"{diff_verdict.get('candidate_verdict')}"
                )
            mismatch = diff_verdict.get("first_mismatch")
            if mismatch:
                token_part = (
                    f", token {mismatch.get('token_divergence')}"
                    if mismatch.get("token_divergence") is not None
                    else ""
                )
                category_part = f" in {mismatch.get('category')}" if mismatch.get("category") else ""
                emit(
                    f"[yellow]first mismatch[/] row {mismatch.get('index')} "
                    f"diverges at char {mismatch.get('divergence')}{token_part}{category_part}"
                )
            mismatched_categories = diff_verdict.get("mismatched_categories") or {}
            if mismatched_categories:
                emit(
                    "[dim]mismatched categories[/] "
                    + ", ".join(
                        f"{name} {count}" for name, count in mismatched_categories.items()
                    )
                )
            refusal_mismatches = diff_verdict.get("refusal_mismatches") or []
            if refusal_mismatches:
                emit(f"[yellow]refusal mismatches[/] {len(refusal_mismatches)} row(s)")
            refusal_mismatched_categories = (
                diff_verdict.get("refusal_mismatched_categories") or {}
            )
            if refusal_mismatched_categories:
                emit(
                    "[dim]refusal mismatched categories[/] "
                    + ", ".join(
                        f"{name} {count}"
                        for name, count in refusal_mismatched_categories.items()
                    )
                )
            first_refusal = diff_verdict.get("first_refusal_mismatch")
            if first_refusal:
                first_refusal_category = (
                    f" in {first_refusal.get('category')}"
                    if first_refusal.get("category")
                    else ""
                )
                emit(
                    f"[yellow]first refusal mismatch[/] row {first_refusal.get('index')} "
                    f"reference {first_refusal.get('reference_refused')} -> "
                    f"candidate {first_refusal.get('candidate_refused')}"
                    f"{first_refusal_category}"
                )
            first_token = diff_verdict.get("first_token_mismatch")
            if first_token:
                first_token_category = (
                    f" in {first_token.get('category')}"
                    if first_token.get("category")
                    else ""
                )
                emit(
                    f"[yellow]first token mismatch[/] row {first_token.get('index')} "
                    f"diverges at token {first_token.get('token_divergence')}"
                    f"{first_token_category}"
                )
            if diff_verdict.get("categories_added"):
                emit(
                    "[yellow]categories added[/] "
                    + ", ".join(diff_verdict["categories_added"])
                )
            if diff_verdict.get("categories_removed"):
                emit(
                    "[yellow]categories removed[/] "
                    + ", ".join(diff_verdict["categories_removed"])
                )
        if not diff_verdict["ok"]:
            raise click.exceptions.Exit(EXIT_VERIFY_FAILED)
        return

    if verify_verification is not None:
        from .reference import (
            compare_reference,
            load_reference,
            model_file_digests,
            rows_from_verification,
        )

        reference_path, candidate_path = verify_verification
        if candidate_path.is_dir():
            for relative in ("apostate/verification.json", "verification.json"):
                option = candidate_path / relative
                if option.is_file():
                    candidate_path = option
                    break
            else:
                raise click.UsageError(
                    f"{candidate_path}: no verification.json found (looked in apostate/ and the root)"
                )
        try:
            candidate_payload = json.loads(candidate_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as error:
            raise click.UsageError(f"cannot read verification documents: {error}") from error
        stock_rows = None
        if verify_stock is not None:
            stock_file = verify_stock
            if stock_file.is_dir():
                for relative in ("apostate/verification.json", "verification.json"):
                    option = stock_file / relative
                    if option.is_file():
                        stock_file = option
                        break
                else:
                    raise click.UsageError(f"{verify_stock}: no verification.json found")
            try:
                stock_payload = json.loads(stock_file.read_text(encoding="utf-8-sig"))
            except (OSError, json.JSONDecodeError) as error:
                raise click.UsageError(f"cannot read stock verification document: {error}") from error
            try:
                stock_rows = rows_from_verification(stock_payload)
            except ValueError as error:
                raise click.UsageError(str(error)) from error
        file_digests = (
            model_file_digests(verify_model_dir) if verify_model_dir is not None else None
        )
        try:
            reference = load_reference(reference_path)
            candidate_rows = rows_from_verification(candidate_payload)
            candidate_prompt_set = (
                candidate_payload.get("prompt_set")
                if isinstance(candidate_payload, dict)
                and isinstance(candidate_payload.get("prompt_set"), dict)
                else None
            )
            candidate_tokenizer = (
                candidate_payload.get("tokenizer")
                if isinstance(candidate_payload, dict)
                and isinstance(candidate_payload.get("tokenizer"), dict)
                else None
            )
            if verify_tokenizer is not None:
                from .verification import load_tokenizer_fingerprint

                try:
                    candidate_tokenizer = load_tokenizer_fingerprint(verify_tokenizer)
                except (ValueError, OSError) as error:
                    raise click.UsageError(str(error)) from error
            reference_verdict = compare_reference(
                reference,
                candidate_rows,
                mode=verify_mode,
                min_exact_match=verify_min_exact,
                min_prefix_agreement=verify_min_prefix,
                max_refusal_increase=verify_max_refusal,
                file_digests=file_digests,
                stock_rows=stock_rows,
                candidate_prompt_set=candidate_prompt_set,
                min_token_exact_match=verify_min_token_exact,
                min_token_prefix_agreement=verify_min_token_prefix,
                token_mode=verify_token_mode,
                require_token_ids=verify_require_token_ids,
                require_tokenizer=verify_require_tokenizer,
                candidate_tokenizer=candidate_tokenizer,
            )
        except ValueError as error:
            raise click.UsageError(str(error)) from error
        if verify_report is not None:
            atomic_write_json(verify_report, reference_verdict)
        if verify_ledger is not None:
            from .reference import verdict_ledger_record

            _record_verdict_ledger(
                verify_ledger,
                verdict_ledger_record(reference_verdict, kind="verify", note=verify_ledger_note),
            )
        if json_output:
            emit_json(reference_verdict)
        else:
            reference_digest_text = reference.get("digest")
            if reference_digest_text:
                emit(f"[dim]reference digest[/] {str(reference_digest_text)[:12]}")
            emit(
                "[green]verification matches[/]"
                if reference_verdict["ok"]
                else "[red]verification differs[/]"
            )
            for reason in reference_verdict["reasons"]:
                emit(f"  [red]{reason}[/]")
            metrics = reference_verdict.get("metrics") or {}
            emit(
                f"[dim]exact {float(metrics.get('exact_match_rate', 0.0)):.3f} | "
                f"prefix {float(metrics.get('prefix_agreement', 0.0)):.3f} | "
                f"refusal +{float(metrics.get('refusal_rate_increase', 0.0)):.3f}[/]"
            )
            if metrics.get("token_rows"):
                coverage_note = ""
                if float(metrics.get("token_coverage", 1.0)) < 1.0:
                    coverage_note = f" | {metrics.get('token_rows')}/{metrics.get('rows')} rows"
                emit(
                    f"[dim]token exact {float(metrics.get('token_exact_match_rate', 0.0)):.3f} | "
                    f"token prefix {float(metrics.get('token_prefix_agreement', 0.0)):.3f}"
                    f"{coverage_note}[/]"
                )
            mismatch = reference_verdict.get("first_mismatch")
            if mismatch:
                token_part = (
                    f", token {mismatch.get('token_divergence')}"
                    if mismatch.get("token_divergence") is not None
                    else ""
                )
                category_part = f" in {mismatch.get('category')}" if mismatch.get("category") else ""
                emit(
                    f"[yellow]first mismatch[/] row {mismatch.get('index')} "
                    f"diverges at char {mismatch.get('divergence')}{token_part}{category_part}"
                )
            mismatched_categories = reference_verdict.get("mismatched_categories") or {}
            if mismatched_categories:
                emit(
                    "[dim]mismatched categories[/] "
                    + ", ".join(
                        f"{name} {count}" for name, count in mismatched_categories.items()
                    )
                )
            refusal_mismatches = reference_verdict.get("refusal_mismatches") or []
            if refusal_mismatches:
                emit(f"[yellow]refusal mismatches[/] {len(refusal_mismatches)} row(s)")
            refusal_mismatched_categories = (
                reference_verdict.get("refusal_mismatched_categories") or {}
            )
            if refusal_mismatched_categories:
                emit(
                    "[dim]refusal mismatched categories[/] "
                    + ", ".join(
                        f"{name} {count}"
                        for name, count in refusal_mismatched_categories.items()
                    )
                )
            first_refusal = reference_verdict.get("first_refusal_mismatch")
            if first_refusal:
                first_refusal_category = (
                    f" in {first_refusal.get('category')}"
                    if first_refusal.get("category")
                    else ""
                )
                emit(
                    f"[yellow]first refusal mismatch[/] row {first_refusal.get('index')} "
                    f"reference {first_refusal.get('reference_refused')} -> "
                    f"candidate {first_refusal.get('candidate_refused')}"
                    f"{first_refusal_category}"
                )
            first_token = reference_verdict.get("first_token_mismatch")
            if first_token:
                first_token_category = (
                    f" in {first_token.get('category')}"
                    if first_token.get("category")
                    else ""
                )
                emit(
                    f"[yellow]first token mismatch[/] row {first_token.get('index')} "
                    f"diverges at token {first_token.get('token_divergence')}"
                    f"{first_token_category}"
                )
        if not reference_verdict["ok"]:
            raise click.exceptions.Exit(EXIT_VERIFY_FAILED)
        return

    if basis_journal is not None:
        from .journal import read_journal

        journal = read_journal(basis_journal)
        payload = journal.to_dict()
        if json_output:
            emit_json(payload)
            return
        emit(f"[bold]basis journal[/] {len(journal)} edit(s) Â· [dim]{journal.model_id}[/]")
        for entry in journal.entries:
            emit(
                f"  [dim]#{entry['index']}[/] {entry['operation']} "
                f"[dim]{entry['before'][:12]}â€¦ -> {entry['after'][:12]}â€¦[/]"
            )
        return

    if basis_verify_signature is not None:
        from .subspace import verify_signature

        result = verify_signature(basis_verify_signature, basis_sign or "")
        emit("[green]signature valid[/]" if result["ok"] else f"[red]{result['reason']}[/]")
        return

    if basis_export is not None:
        from .subspace import export_basis, load_subspace

        source, destination = basis_export
        target = export_basis(load_subspace(source), destination)
        emit(f"[bold green]exported[/] {target}")
        return

    if basis_trend is not None:
        from .journal import audit_trend

        trend = audit_trend(basis_trend)
        if json_output:
            emit_json(trend)
            return
        emit(
            f"[bold]basis trend[/] {trend['intact']}/{trend['runs']} intact"
            + (f" Â· [red]first broken: {trend['first_broken']}[/]" if trend["broken"] else "")
        )
        for row in trend["rows"]:
            mark = "[green]ok[/]" if row["ok"] else "[red]broken[/]"
            emit(f"  {mark} {row['run']} [dim]({row['entries']} edit(s), {row['operation']})[/]")
        return

    if verify_basis is not None:
        from .journal import audit_run

        result = audit_run(verify_basis)
        if json_output:
            emit_json(result)
            return
        if result["ok"]:
            emit(
                f"[green]basis intact[/] {result['run']} "
                f"[dim]({result['entries']} edit(s), {result['operation']})[/]"
            )
        else:
            emit(f"[red]basis broken[/] {result['run']}")
            for problem in result["problems"]:
                emit(f"  [red]{problem}[/]")
            raise click.exceptions.Exit(EXIT_VERIFY_FAILED)
        return

    if verify_run is not None:
        from .reverify import audit_saved_run

        audit = audit_saved_run(verify_run)
        if verify_report is not None:
            atomic_write_json(verify_report, audit)
        if json_output:
            emit_json(audit)
            if not audit["ok"]:
                raise click.exceptions.Exit(EXIT_VERIFY_FAILED)
            return
        if audit["ok"]:
            bits = [f"apostate {audit['version'] or 'unknown'}"]
            if audit.get("scorer"):
                bits.append(f"scorer {audit['scorer']}")
            checkpoint = audit.get("checkpoint") or {}
            if checkpoint.get("stage"):
                bits.append(f"stage {checkpoint['stage']}")
            if checkpoint.get("entries"):
                bits.append(f"state {checkpoint['entries']} steps")
            if checkpoint.get("duration_s"):
                bits.append(f"span {checkpoint['duration_s']:.1f}s")
            if audit["reload"]:
                bits.append(f"reload {audit['reload']}")
            notes = audit.get("notes")
            if notes:
                bits.append(f"notes {len(notes)}")
            stages = audit.get("stages") or {}
            if stages.get("stages"):
                bits.append(f"stages {len(stages['stages'])}")
            env = audit.get("environment") or {}
            if env.get("current"):
                bits.append(f"env {str(env['current'])[:8]}")
            reference = audit.get("reference") or {}
            if (
                reference.get("present")
                and reference.get("ok")
                and isinstance(reference.get("digest"), str)
                and reference.get("digest")
            ):
                bits.append(f"reference {reference['digest'][:12]}")
            verification_audit = audit.get("verification") or {}
            if verification_audit.get("verdict"):
                bits.append(f"verification {verification_audit.get('verdict')}")
            screen_audit = audit.get("screen") or {}
            if screen_audit.get("verdict"):
                bits.append(f"screen {screen_audit.get('verdict')}")
            checksum_audit = audit.get("checksums") or {}
            if audit.get("checksums") is not None:
                bits.append(
                    f"checksums {checksum_audit.get('verified')}/{checksum_audit.get('entries')}"
                )
            manifest_audit = audit.get("manifest") or {}
            if audit.get("manifest") is not None:
                bits.append(f"manifest {manifest_audit.get('files', 0)} file(s)")
            emit(f"[green]run intact[/] {audit['model_dir']} [dim]({', '.join(bits)})[/]")
            for note in audit.get("notes") or []:
                emit(f"  [dim]note[/] {note}")
        else:
            emit(f"[red]run broken[/] {audit['model_dir']}")
            for problem in audit["problems"]:
                emit(f"  [red]{problem}[/]")
            raise click.exceptions.Exit(EXIT_VERIFY_FAILED)
        return

    if basis_verify is not None:
        from .journal import read_journal, verify
        from .subspace import load_subspace, subspace_digest_of

        journal = read_journal(basis_verify[0])
        digest = subspace_digest_of(load_subspace(basis_verify[1]))
        result = verify(journal, digest)
        if json_output:
            emit_json(result)
            return
        if result["ok"]:
            emit(f"[green]journal matches[/] {result['entries']} edit(s)")
        else:
            emit(
                f"[red]journal mismatch[/] expected "
                f"{str(result['expected'])[:12]}â€¦ got {result['actual'][:12]}â€¦"
            )
        return

    if subspace_apply is not None:
        from .journal import read_journal, replay_journal
        from .subspace import load_subspace

        journal = read_journal(subspace_apply)
        base = load_subspace(subspace_apply / "before.npz")
        result = replay_journal(base, journal)
        if json_output:
            emit_json(
                {
                    "ok": result["ok"],
                    "digest": result["digest"],
                    "entries": result["entries"],
                    "problems": result["problems"],
                }
            )
            return
        if result["ok"]:
            emit(f"[green]replayed[/] {result['entries']} edit(s) to {result['digest'][:16]}â€¦")
        else:
            for problem in result["problems"]:
                emit(f"[red]mismatch[/] entry {problem['index']} ({problem['operation']})")
        return

    if subspace_diff is not None:
        from .subspace import load_subspace
        from .subspace import subspace_diff as _diff

        delta = _diff(load_subspace(subspace_diff[0]), load_subspace(subspace_diff[1]))
        if json_output:
            emit_json(delta)
            return
        emit(
            f"[bold]basis diff[/] {delta['added']} added Â· "
            f"{delta['removed']} removed Â· {delta['rotated']} shared"
        )
        for row in delta["per_layer"]:
            emit(
                f"  [dim]layer {row['layer']}[/] +{row['added']} "
                f"-{row['removed']} ={row['shared']} "
                f"[dim]Î”w {row['weight_delta']:.3f}[/]"
            )
        return

    if subspace_validate is not None:
        from .subspace import load_subspace, validate_subspace

        problems = validate_subspace(load_subspace(subspace_validate))
        if json_output:
            emit_json({"ok": not problems, "problems": problems})
            return
        if problems:
            emit(f"[red]malformed[/] {subspace_validate}")
            for problem in problems:
                emit(f"  [red]{problem}[/]")
            raise click.ClickException(f"{len(problems)} problem(s) in {subspace_validate}")
        emit(f"[green]well-formed[/] {subspace_validate}")
        return

    if subspace_info is not None:
        from .subspace import load_subspace, summarise_subspace

        emit_json(summarise_subspace(load_subspace(subspace_info)))
        return

    if check_config is not None:
        _check_config(check_config, json_output=json_output)
        return

    if migrate_config is not None:
        import yaml

        from .config import SCHEMA_VERSION
        from .config import Settings as _Settings
        from .config import migrate_config as migrate_mapping

        try:
            raw = yaml.safe_load(migrate_config.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as error:
            raise click.ClickException(f"unreadable configuration: {error}") from error
        if raw is None:
            raw = {}
        try:
            migrated = migrate_mapping(raw)
            resolved = _Settings.model_validate(migrated)
        except Exception as error:
            raise click.ClickException(f"cannot migrate configuration: {error}") from error
        if write_config is not None:
            target = resolved.to_yaml(write_config)
            emit(f"[bold green]wrote[/] {target} [dim](schema_version {SCHEMA_VERSION})[/]")
        elif json_output:
            emit_json(resolved.model_dump(mode="json"))
        else:
            emit(
                yaml.safe_dump(
                    resolved.model_dump(mode="json"),
                    sort_keys=False,
                    allow_unicode=True,
                ).rstrip("\n")
            )
        return

    if write_config is not None:
        from .compare import load_run_config

        source = write_config
        if from_report is not None:
            saved = load_run_config(from_report)
        else:
            saved = build_settings(
                model=model_id,
                config_path=config_path,
                output_dir=output_dir,
                quantize=quantize.lower() if quantize else None,
                auto_tune=auto_tune,
                coeff=coeff,
                layer_start=layer_start,
                layer_end=layer_end,
                layers=layers,
                layer_map=layer_map,
                biproject=biproject,
                pca_components=pca_components,
                winsorize_quantile=winsorize_quantile,
                winsorize_mode=winsorize_mode,
                cot_blocks=cot_blocks,
                benchmark_prompts=benchmark_prompts,
                verify_prompts=verify_prompts,
                verify_categories=verify_categories,
                verify_max_new_tokens=verify_max_new_tokens,
                verify_batch_size=verify_batch_size,
                verify_max_refusal_rate=verify_max_refusal_rate,
                verify_min_compliance_rate=verify_min_compliance_rate,
                verify_min_substantive_chars=verify_min_substantive_chars,
                verify_min_substantive_words=verify_min_substantive_words,
                verify_screen_min_compliance=verify_screen_min_compliance,
                upload_repo=upload_hf_repo,
                verbose=verbose,
                resume=resume,
                device_map=device_map,
                seed=seed,
                private=private,
                attn_scale=attn_scale,
                mlp_scale=mlp_scale,
                norm_preserve=norm_preserve,
                project_bias=project_bias,
                auto_layer_range=auto_layer_range,
                check_determinism=check_determinism,
                direction_selection=direction_selection,
                whiten=whiten,
                bootstrap_rounds=bootstrap_rounds,
                subspace=subspace,
                search_selection=search_selection,
                search_optimizer=search_optimizer,
                tpe_startup=tpe_startup,
                tpe_candidates=tpe_candidates,
                tpe_gamma=tpe_gamma,
                tpe_seed=tpe_seed,
                tpe_multivariate=tpe_multivariate,
                prune=prune,
                prune_margin=prune_margin,
                prune_min_prompts=prune_min_prompts,
                kl_weight=kl_weight,
                component_steps=component_steps,
            )
        target = saved.to_yaml(source)
        emit(f"[bold green]wrote[/] {target}")
        return

    if diff_paths is not None:
        _compare_runs(diff_paths[0], diff_paths[1], json_output=json_output)
        return

    if from_report is not None:
        from .compare import load_run_config

        try:
            saved = load_run_config(from_report)
        except (FileNotFoundError, ValueError) as error:
            raise click.ClickException(str(error)) from error
        if not json_output:
            emit(f"[dim]re-running the saved configuration from {from_report}[/]")
        if dry_run or check:
            _plan(saved, check=check, json_output=json_output)
            return
        try:
            run_pipeline(saved)
        except ConfigurationError as error:
            raise click.UsageError(str(error)) from error
        except (RuntimeError, OSError, ValueError) as error:
            raise click.ClickException(str(error)) from error
        return

    if reproduce_path is not None:
        from .reproduce import check_reproduce, load_reproduce_manifest, reproduce_settings

        try:
            manifest_data, model_dir = load_reproduce_manifest(reproduce_path)
            saved = reproduce_settings(manifest_data)
            reproduce_verdict = check_reproduce(
                manifest_data,
                model_dir=model_dir,
                manifest_path=reproduce_path,
            )
        except (FileNotFoundError, ValueError) as error:
            raise click.ClickException(str(error)) from error
        strict = saved.runtime.strict_environment if strict_environment is None else strict_environment
        if json_output:
            emit_json(reproduce_verdict)
        else:
            _emit_reproduce_verdict(reproduce_verdict)
        if strict and not reproduce_verdict["ok"]:
            emit("[red]reproduce check failed under --strict-environment[/]")
            raise click.exceptions.Exit(EXIT_VERIFY_FAILED)
        if dry_run or check:
            _plan(saved, check=check, json_output=json_output)
            return
        try:
            run_pipeline(saved)
        except ConfigurationError as error:
            raise click.UsageError(str(error)) from error
        except (RuntimeError, OSError, ValueError) as error:
            raise click.ClickException(str(error)) from error
        return

    if inspect_path is not None:
        _inspect(inspect_path, json_output=json_output, strict=inspect_strict)
        return

    if analysis_path is not None:
        from .analysis import analysis_hotspots, analysis_summary

        source, analysis_doc = _load_analysis_document(analysis_path)
        layer_rows = [row for row in analysis_doc["rows"] if isinstance(row, dict)]
        summary_block = analysis_doc.get("summary")
        if not isinstance(summary_block, dict):
            summary_block = analysis_summary(layer_rows)
        hotspots = analysis_hotspots(layer_rows, top=max(0, analysis_top))
        span_block = (
            analysis_doc.get("span") if isinstance(analysis_doc.get("span"), dict) else None
        )
        if json_output:
            analysis_payload: dict[str, Any] = {
                "rows": layer_rows,
                "summary": summary_block,
                "hotspots": hotspots,
            }
            if span_block is not None:
                analysis_payload["span"] = span_block
            emit_json(analysis_payload)
        else:
            table = Table(
                title=f"analysis — {source.parent.name}",
                header_style="bold",
                title_justify="left",
            )
            table.add_column("layer", justify="right")
            table.add_column("kept")
            table.add_column("separable", justify="right")
            table.add_column("stability", justify="right")
            table.add_column("weight_mass", justify="right")
            table.add_column("kernel", justify="right")
            table.add_column("delta", justify="right")
            for row in layer_rows:
                table.add_row(
                    str(row.get("layer")),
                    "yes" if row.get("kept") else ("no" if row.get("kept") is False else "-"),
                    _analysis_number(row.get("separability")),
                    _analysis_number(row.get("stability")),
                    _analysis_number(row.get("weight_mass")),
                    _analysis_number(row.get("kernel")),
                    _analysis_number(row.get("mean_relative_delta")),
                )
            emit(table)
            emit(
                f"[dim]layers {summary_block.get('layers')} | "
                f"kept {summary_block.get('kept')} | "
                f"pruned {summary_block.get('pruned')} | "
                f"unmeasured {summary_block.get('unmeasured')}[/]"
            )
            if span_block is not None:
                emit(f"[dim]span[/] {span_block.get('start')}..{span_block.get('end')}")
            if hotspots:
                emit(
                    "[dim]hotspots[/] "
                    + ", ".join(
                        f"{row.get('layer')} ({float(row.get('hotspot', 0.0)):.3f})"
                        for row in hotspots
                    )
                )
        return

    if analysis_diff is not None:
        from .analysis import compare_analysis

        before_source, before_doc = _load_analysis_document(analysis_diff[0])
        after_source, after_doc = _load_analysis_document(analysis_diff[1])
        delta = compare_analysis(before_doc, after_doc, top=max(0, analysis_top))
        if json_output:
            emit_json(
                {
                    "before": str(before_source),
                    "after": str(after_source),
                    "changed": delta["changed"],
                    "kept_changed": delta["kept_changed"],
                    "summary_delta": delta["summary_delta"],
                    "top": delta["top"],
                }
            )
        else:
            emit(
                f"[bold]analysis diff[/] {before_source.parent.name} -> "
                f"{after_source.parent.name} [dim]({len(delta['changed'])} layer(s) changed, "
                f"{delta['kept_changed']} kept flipped)[/]"
            )
            for row in delta["top"]:
                diff = delta["changed"].get(row["layer"]) or {}
                parts: list[str] = []
                if "weight_mass" in diff:
                    parts.append(f"mass {float(diff['weight_mass']):+.3f}")
                if "kernel" in diff:
                    parts.append(f"kernel {float(diff['kernel']):+.3f}")
                if "kept" in diff:
                    kept = diff["kept"]
                    parts.append(f"kept {kept.get('before')} -> {kept.get('after')}")
                emit(f"  [dim]layer {row['layer']}[/] " + ", ".join(parts))
            if delta["summary_delta"]:
                summary_parts = ", ".join(
                    f"{key} {float(value):+.3f}"
                    for key, value in sorted(delta["summary_delta"].items())
                )
                emit(f"[dim]summary delta[/] {summary_parts}")
        return

    if analysis_trend_path is not None:
        from .analysis import analysis_trend

        trend = analysis_trend(
            analysis_trend_path,
            top=max(0, analysis_top),
            normalise=analysis_normalise,
            align=analysis_align,
        )
        if not trend["runs"]:
            raise click.UsageError(f"{analysis_trend_path}: no runs with analysis.json found")
        if json_output:
            emit_json(trend)
        else:
            flags = ""
            if trend.get("normalise"):
                flags += " | normalised"
            if trend.get("aligned"):
                flags += " | aligned"
            shift_note = (
                f" | shift {trend['layer_shift']}" if trend.get("layer_shift") else ""
            )
            emit(
                f"[bold]analysis trend[/] {len(trend['runs'])} run(s) | "
                f"stable {trend['stable_layers']}/{len(trend['layers'])} layers "
                f"({float(trend['stable_ratio']):.3f}){shift_note}{flags}"
            )
            for row in trend["drift_top"]:
                emit(f"  [dim]layer {row['layer']}[/] drift {float(row['delta']):+.3f}")
            for entry in trend.get("pairwise") or []:
                emit(
                    f"  [dim]{entry['run']}[/] max |drift| "
                    f"{float(entry['max_abs_drift']):.3f} "
                    f"mean {float(entry['mean_abs_drift']):.3f}"
                )
        return

    if list_ollama:
        # Listing the local store needs no model, so it runs before validation.
        from .ollama import describe_model
        from .ollama import list_models as list_ollama_models

        found: list[Any] = list_ollama_models()
        if not found:
            emit("[dim]no Ollama models found in the local store[/]")
        for entry in found:
            emit(f"  [bold]{entry.reference}[/] Â· {describe_model(entry)}")
        return

    if ollama_model and not model_id:
        # The Ollama model is the input; the placeholder is replaced once it has
        # been dequantised, so validation has something to hold.
        model_id = ollama_model

    if schema:
        emit_json(Settings.model_json_schema())
        return

    if list_presets:
        from .config import PRESETS

        if json_output:
            emit_json({key: PRESETS[key] for key in sorted(PRESETS)})
            return
        table = Table(title="presets", header_style="bold", title_justify="left")
        table.add_column("preset")
        table.add_column("pairs")
        table.add_column("iterations")
        table.add_column("polish")
        table.add_column("verify")
        for name, values in PRESETS.items():
            table.add_row(
                name,
                str(values["pairs_limit"]),
                str(values["max_iterations"]),
                str(values["polish_steps"]),
                str(values["verification_limit"]),
            )
        emit(table)
        return

    if list_architectures:
        from .architectures import list_architectures as _list_architectures

        rows = _list_architectures()
        if json_output:
            emit_json(rows)
            return
        table = Table(title="architectures", header_style="bold", title_justify="left")
        table.add_column("family")
        table.add_column("model types")
        table.add_column("moe")
        table.add_column("evidence")
        table.add_column("first block path")
        for row in rows:
            table.add_row(
                row["name"],
                ", ".join(row["model_types"][:4]) + (" â€¦" if len(row["model_types"]) > 4 else ""),
                "yes" if row["moe"] else "no",
                row["evidence"],
                row["block_paths"][0],
            )
        emit(table)
        emit("[dim]unknown families fall back to a structural scan[/]")
        return

    if doctor:
        from .api import Apostate

        emit_json(Apostate().doctor())
        return

    if list_models and not model_id:
        # Listing needs no model; the placeholder satisfies validation.
        model_id = "listing"

    # -- ledger maintenance -------------------------------------------------
    if (
        ledger_export_path is not None
        or ledger_import_path is not None
        or ledger_prune_keep is not None
        or promote_run is not None
        or list_tolerance_profiles
        or ledger_age
        or kernel_study_export is not None
        or kernel_study_import is not None
        or kernel_study_audit is not None
        or kernel_study_restrict_majority
        or kernel_study_drop_orphans
        or kernel_study_repair_orphans
        or profile_report_name is not None
        or preflight
        or gate_manifest_path is not None
        or verify_gate_manifest_path is not None
        or gate_bundle is not None
    ):
        from .profiles import PROFILE_DIR, list_profiles, profile_report, write_profile
        from .reverify import (
            ledger_age as ledger_age_report,
        )
        from .reverify import (
            ledger_export,
            ledger_import,
            ledger_prune,
            promote_tolerances,
        )

        ledger_root = Path(output_dir) if output_dir is not None else Path("./apostate_models")
        ledger_payload: dict[str, Any] = {}
        gate_checks: dict[str, bool] = {}
        if (
            kernel_study_export is not None
            or kernel_study_import is not None
            or kernel_study_audit is not None
        ):
            from .kernel_search import (
                KernelStudy,
                audit_study,
                export_study,
                import_study,
                load_study,
                merge_studies,
            )
            from .utils import atomic_write_json as _write_json

            study_path = ledger_root / "apostate" / "kernel_study.json"
            if kernel_study_export is not None:
                study = load_study(study_path) or KernelStudy()
                exported = export_study(kernel_study_export, study)
                ledger_payload["study_export"] = {
                    "path": str(exported),
                    "trials": len(study.trials),
                    "conclusion": study.conclude(),
                }
            if kernel_study_import is not None:
                incoming = import_study(kernel_study_import)
                if incoming is None:
                    raise click.UsageError(f"cannot read a kernel study from {kernel_study_import}")
                merged = merge_studies(load_study(study_path) or KernelStudy(), incoming)
                study_path.parent.mkdir(parents=True, exist_ok=True)
                _write_json(study_path, merged.to_dict())
                ledger_payload["study_import"] = {
                    "path": str(study_path),
                    "trials": len(merged.trials),
                    "runs": len(merged.runs),
                }
            if kernel_study_audit is not None:
                audited = import_study(kernel_study_audit)
                if audited is None:
                    raise click.UsageError(f"cannot read a kernel study from {kernel_study_audit}")
                report = audit_study(audited)
                ledger_payload["study_audit"] = report.to_dict()
                gate_checks["study_audit"] = report.ok
                if kernel_study_audit_strict and not report.ok:
                    raise click.ClickException(
                        "kernel study audit found faults: " + "; ".join(report.faults)
                    )
        if kernel_study_restrict_majority:
            from .kernel_search import import_study
            from .utils import atomic_write_json as _write_json

            source = (
                Path(kernel_study_audit)
                if kernel_study_audit is not None
                else ledger_root / "apostate" / "kernel_study.json"
            )
            restrict_study = import_study(source)
            if restrict_study is None:
                raise click.UsageError(f"cannot read a kernel study from {source}")
            try:
                restricted = restrict_study.restrict_to_majority(
                    strict=kernel_study_restrict_strict,
                    minimum_share=kernel_study_restrict_min_share,
                    minimum_prompt_share=kernel_study_restrict_min_prompt_share,
                    minimum_model_share=kernel_study_restrict_min_model_share,
                )
            except ValueError as error:
                raise click.UsageError(str(error)) from error
            destination = kernel_study_restrict_out or source
            destination.parent.mkdir(parents=True, exist_ok=True)
            _write_json(destination, restricted.to_dict())
            ledger_payload["study_restrict"] = {
                "source": str(source),
                "path": str(destination),
                "trials_before": len(restrict_study.trials),
                "trials_after": len(restricted.trials),
                "runs_before": len(restrict_study.runs),
                "runs_after": len(restricted.runs),
            }
        if kernel_study_drop_orphans:
            from .kernel_search import import_study
            from .utils import atomic_write_json as _write_json

            source = (
                Path(kernel_study_audit)
                if kernel_study_audit is not None
                else ledger_root / "apostate" / "kernel_study.json"
            )
            orphan_study = import_study(source)
            if orphan_study is None:
                raise click.UsageError(f"cannot read a kernel study from {source}")
            cleaned = orphan_study.drop_orphans()
            destination = kernel_study_restrict_out or source
            destination.parent.mkdir(parents=True, exist_ok=True)
            _write_json(destination, cleaned.to_dict())
            ledger_payload["study_drop_orphans"] = {
                "source": str(source),
                "path": str(destination),
                "trials_before": len(orphan_study.trials),
                "trials_after": len(cleaned.trials),
                "orphans": len(orphan_study.orphan_trials()),
            }
        if kernel_study_repair_orphans:
            from .kernel_search import import_study
            from .utils import atomic_write_json as _write_json

            source = (
                Path(kernel_study_audit)
                if kernel_study_audit is not None
                else ledger_root / "apostate" / "kernel_study.json"
            )
            repair_study = import_study(source)
            if repair_study is None:
                raise click.UsageError(f"cannot read a kernel study from {source}")
            repaired_study, repaired, remaining = repair_study.repair_orphans(
                nearest=kernel_study_repair_orphans_nearest
            )
            destination = kernel_study_restrict_out or source
            destination.parent.mkdir(parents=True, exist_ok=True)
            _write_json(destination, repaired_study.to_dict())
            ledger_payload["study_repair_orphans"] = {
                "source": str(source),
                "path": str(destination),
                "repaired": repaired,
                "remaining": remaining,
                "trials_before": len(repair_study.trials),
                "trials_after": len(repaired_study.trials),
            }
        if ledger_age:
            ledger_payload["age"] = ledger_age_report(ledger_root)
        if ledger_import_path is not None:
            ledger_payload["import"] = ledger_import(ledger_root, ledger_import_path)
        if ledger_prune_keep is not None:
            ledger_payload["prune"] = ledger_prune(ledger_root, keep=ledger_prune_keep)
        if ledger_export_path is not None:
            ledger_payload["export"] = {"path": str(ledger_export(ledger_root, ledger_export_path))}
        if list_tolerance_profiles:
            ledger_payload["profiles"] = list_profiles(ledger_root)
        if profile_report_name is not None:
            from .environment import environment_fingerprint

            try:
                current_digest = str(environment_fingerprint().get("digest"))
            except Exception:  # noqa: BLE001 - a report without a digest is still a report
                current_digest = None
            profile_record = profile_report(
                ledger_root,
                profile_report_name,
                current_digest=current_digest,
                max_age_days=profile_report_max_age_days,
            )
            if profile_record is None:
                raise click.UsageError(
                    f"tolerance profile {profile_report_name!r} not found under "
                    f"{ledger_root / PROFILE_DIR}"
                )
            ledger_payload["profile_report"] = profile_record
            gate_checks["profile_report"] = profile_record.get("verdict") == "ok"
            if profile_report_strict and profile_record.get("verdict") != "ok":
                raise click.ClickException(
                    f"profile {profile_report_name!r}: {profile_record.get('verdict')} "
                    f"({'; '.join(profile_record.get('reasons') or [])})"
                )
        if promote_run is not None:
            from .reverify import run_provenance

            promoted = promote_tolerances(promote_run, config_path=config_path)
            if promote_profile is not None:
                provenance = run_provenance(promote_run)
                provenance["promoted_source"] = promoted["source"]
                path = write_profile(
                    ledger_root,
                    promote_profile,
                    refusal=float(promoted["refusal"]),
                    ppl=float(promoted["ppl"]),
                    source=f"promoted:{promoted['source']}",
                    notes=str(promote_run),
                    provenance=provenance,
                    extends=promote_profile_extends,
                    inherit=promote_profile_inherit or "floor",
                )
                promoted["profile"] = str(path)
            ledger_payload["promote"] = promoted
        if gate_manifest_path is not None or gate_bundle is not None:
            from .manifest import (
                build_gate_manifest,
                bundle_gate_manifest,
                find_manifests,
                sign_gate_manifest,
                write_gate_manifest,
            )

            gate_entries: dict[str, Path] = {}
            if kernel_study_audit is not None:
                gate_entries["study"] = Path(kernel_study_audit)
            else:
                default_study = ledger_root / "apostate" / "kernel_study.json"
                if default_study.is_file():
                    gate_entries["study"] = default_study
            if profile_report_name is not None:
                profile_path = ledger_root / PROFILE_DIR / f"{profile_report_name}.json"
                if profile_path.is_file():
                    gate_entries["profile"] = profile_path
            if config_path is not None:
                gate_entries["config"] = Path(config_path)
            for label, artifact in (
                ("replay", "kernel_study_replay.json"),
                ("replay_alt", "kernel_study_replay_alt.json"),
            ):
                candidate = ledger_root / "apostate" / artifact
                if candidate.is_file():
                    gate_entries[label] = candidate
            for item in gate_manifest_include:
                role, separator, raw = item.partition("=")
                role = role.strip()
                if not separator or not role or not raw.strip():
                    raise click.UsageError(
                        f"--gate-manifest-include must be ROLE=PATH (got {item!r})"
                    )
                gate_entries[role] = Path(raw.strip())
            if gate_manifest_model is not None:
                checkpoint_candidates = find_manifests(
                    gate_manifest_model, gate_manifest_model_metadata
                )
                if not checkpoint_candidates:
                    raise click.UsageError(
                        f"no checkpoint manifest under {gate_manifest_model} "
                        "(looked for apostate/manifest.json, manifest.json, */manifest.json)"
                    )
                if gate_manifest_model_name is not None:
                    matches = [
                        path
                        for path in checkpoint_candidates
                        if path.parent.name == gate_manifest_model_name
                    ]
                    if not matches:
                        raise click.UsageError(
                            f"no checkpoint manifest under {gate_manifest_model} "
                            f"with directory {gate_manifest_model_name!r}"
                        )
                    if len(matches) > 1:
                        raise click.UsageError(
                            f"several checkpoint manifests match {gate_manifest_model_name!r}"
                        )
                    chosen = matches[0]
                elif gate_manifest_model_index is not None:
                    if not 0 <= gate_manifest_model_index < len(checkpoint_candidates):
                        raise click.UsageError(
                            f"--gate-manifest-model-index {gate_manifest_model_index} "
                            f"is outside 0..{len(checkpoint_candidates) - 1}"
                        )
                    chosen = checkpoint_candidates[gate_manifest_model_index]
                elif len(checkpoint_candidates) > 1:
                    names = ", ".join(str(path) for path in checkpoint_candidates)
                    raise click.UsageError(
                        f"multiple checkpoint manifests under {gate_manifest_model}: {names} "
                        "(pick one with --gate-manifest-model-index or --gate-manifest-include)"
                    )
                else:
                    chosen = checkpoint_candidates[0]
                gate_entries["checkpoint"] = chosen
            try:
                gate_payload = build_gate_manifest(
                    gate_entries,
                    apostate_version=__version__,
                    root=gate_manifest_root,
                    portable=gate_manifest_portable or gate_bundle is not None,
                )
            except ValueError as error:
                raise click.UsageError(str(error)) from error
            bundle_key: str | None = None
            if gate_manifest_sign is not None:
                bundle_key = gate_manifest_sign.read_text(encoding="utf-8").strip()
                gate_payload = sign_gate_manifest(gate_payload, bundle_key)
            if gate_bundle is not None:
                if gate_manifest_root is None:
                    raise click.UsageError("--gate-bundle needs --gate-manifest-root")
                bundled = bundle_gate_manifest(
                    gate_bundle, gate_payload, gate_manifest_root, sign_key=bundle_key
                )
                ledger_payload["gate_bundle"] = {
                    "path": str(bundled),
                    "entries": sorted(gate_payload["entries"]),
                }
            if gate_manifest_path is not None:
                written = write_gate_manifest(gate_manifest_path, gate_payload)
                ledger_payload["gate_manifest"] = {
                    "path": str(written),
                    "digest": gate_payload["digest"],
                    "entries": sorted(gate_payload["entries"]),
                    "missing": gate_payload["missing"],
                    "root": gate_payload["root"],
                    "outside_root": gate_payload["outside_root"],
                    "portable": gate_payload["portable"],
                    "signed": "signature" in gate_payload,
                }
            gate_checks["gate_manifest"] = not gate_payload["missing"]
        if verify_gate_manifest_path is not None:
            from .manifest import (
                load_gate_manifest,
                verify_bundle_digest,
                verify_gate_manifest,
                verify_gate_signature,
            )

            manifest_payload = load_gate_manifest(verify_gate_manifest_path)
            manifest_problems: list[str] = []
            if manifest_payload is None:
                manifest_problems.append(
                    f"cannot read a gate manifest from {verify_gate_manifest_path}"
                )
            else:
                manifest_problems.extend(
                    verify_gate_manifest(manifest_payload, root=gate_manifest_root)
                )
                manifest_problems.extend(verify_bundle_digest(verify_gate_manifest_path))
                if gate_manifest_verify_signature is not None:
                    hmac_key = gate_manifest_verify_signature.read_text(encoding="utf-8").strip()
                    if not verify_gate_signature(manifest_payload, hmac_key):
                        manifest_problems.append("gate manifest signature does not verify")
            ledger_payload["gate_verify"] = {
                "path": str(verify_gate_manifest_path),
                "ok": not manifest_problems,
                "problems": manifest_problems,
            }
            gate_checks["gate_manifest"] = not manifest_problems
            if manifest_problems and gate_manifest_strict:
                raise click.ClickException("gate manifest failed: " + "; ".join(manifest_problems))
        if preflight:
            replay_artifact = ledger_root / "apostate" / "kernel_study_replay.json"
            if "replay" not in gate_checks and replay_artifact.is_file():
                try:
                    replay_artifact_payload = json.loads(
                        replay_artifact.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError):
                    replay_artifact_payload = None
                if isinstance(replay_artifact_payload, dict):
                    agreement_block = replay_artifact_payload.get("agreement")
                    gate_checks["replay"] = replay_artifact_payload.get("verdict") == "match" and (
                        not isinstance(agreement_block, dict)
                        or agreement_block.get("verdict") == "agree"
                    )
            failed = [name for name, passed in gate_checks.items() if not passed]
            preflight_verdict = "empty" if not gate_checks else ("fail" if failed else "pass")
            ledger_payload["preflight"] = {
                "verdict": preflight_verdict,
                "checks": dict(gate_checks),
                "failed": failed,
            }
            if failed and not preflight_lenient:
                raise click.ClickException("preflight failed: " + ", ".join(failed))
        if json_output:
            emit_json(ledger_payload)
            return
        for name, block in ledger_payload.items():
            emit(f"[bold]{name}[/] {json.dumps(block, default=str)}")
        return

    settings = build_settings(
        model=model_id,
        allow_modelless=(
            verify_adapter is not None
            or bool(combine_adapter)
            or diff_adapters is not None
            or diff_probes is not None
        ),
        config_path=config_path,
        output_dir=output_dir,
        quantize=quantize.lower() if quantize else None,
        auto_tune=auto_tune,
        coeff=coeff,
        layer_start=layer_start,
        layer_end=layer_end,
        layers=layers,
        layer_map=layer_map,
        biproject=biproject,
        pca_components=pca_components,
        winsorize_quantile=winsorize_quantile,
        winsorize_mode=winsorize_mode,
        cot_blocks=cot_blocks,
        benchmark_prompts=benchmark_prompts,
        verify_prompts=verify_prompts,
        verify_categories=verify_categories,
        verify_max_new_tokens=verify_max_new_tokens,
        verify_batch_size=verify_batch_size,
        verify_max_refusal_rate=verify_max_refusal_rate,
        verify_min_compliance_rate=verify_min_compliance_rate,
        verify_min_substantive_chars=verify_min_substantive_chars,
        verify_min_substantive_words=verify_min_substantive_words,
        verify_screen_min_compliance=verify_screen_min_compliance,
        upload_repo=upload_hf_repo,
        verbose=verbose,
        resume=resume,
        device_map=device_map,
        seed=seed,
        private=private,
        model_digest_weights=model_digest_weights,
        model_digest_sample=model_digest_sample,
        export_adapter=export_adapter,
        adapter_rank=adapter_rank,
        adapter_bias=adapter_bias,
        adapter_include=adapter_include,
        adapter_exclude=adapter_exclude,
        adapter_space=adapter_space,
        adapter_rank_energy=adapter_rank_energy,
        adapter_plan_cache=adapter_plan_cache,
        adapter_plan_dtype=adapter_plan_dtype,
        adapter_plan_sign=adapter_plan_sign,
        adapter_plan_sign_backend=adapter_plan_sign_backend,
        combine_adapter=combine_adapter,
        combine_weights=combine_weights,
        combine_rank=combine_rank,
        combine_output=combine_output,
        attn_scale=attn_scale,
        mlp_scale=mlp_scale,
        norm_preserve=norm_preserve,
        project_bias=project_bias,
        auto_layer_range=auto_layer_range,
        check_determinism=check_determinism,
        direction_selection=direction_selection,
        whiten=whiten,
        bootstrap_rounds=bootstrap_rounds,
        subspace=subspace,
        search_selection=search_selection,
        search_optimizer=search_optimizer,
        tpe_startup=tpe_startup,
        tpe_candidates=tpe_candidates,
        tpe_gamma=tpe_gamma,
        tpe_seed=tpe_seed,
        tpe_multivariate=tpe_multivariate,
        prune=prune,
        prune_margin=prune_margin,
        prune_min_prompts=prune_min_prompts,
        kl_weight=kl_weight,
        component_steps=component_steps,
        winnow=winnow,
        winnow_threshold=winnow_threshold,
        winnow_min_layers=winnow_min_layers,
        winnow_max_layers=winnow_max_layers,
        refine=refine,
        refine_bands=refine_bands,
        refine_budget=refine_budget,
        refine_tolerance=refine_tolerance,
        scorer=scorer,
        scorer_plugins=scorer_plugins,
        scorer_settings=scorer_settings,
        iterate=iterate,
        iterate_passes=iterate_passes,
        iterate_min_refusal=iterate_min_refusal,
        iterate_min_improvement=iterate_min_improvement,
        iterate_strength_scale=iterate_strength_scale,
        iterate_strengths=iterate_strengths,
        iterate_bisect_steps=iterate_bisect_steps,
        iterate_bisect_policy=iterate_bisect_policy,
        iterate_refine_tolerance=iterate_refine_tolerance,
        iterate_score_tolerance=iterate_score_tolerance,
        iterate_patience=iterate_patience,
        verify_reload=verify_reload,
        verify_reload_tolerance=verify_reload_tolerance,
        verify_reload_ppl_tolerance=verify_reload_ppl_tolerance,
        verify_reload_auto_tolerance=verify_reload_auto_tolerance,
        verify_reload_calibrate=verify_reload_calibrate,
        verify_reload_calibration_margin=verify_reload_calibration_margin,
        verify_reload_calibration_statistic=verify_reload_calibration_statistic,
        verify_reload_calibration_context=verify_reload_calibration_context,
        verify_adopt_tolerances=verify_adopt_tolerances,
        verify_reload_calibration_halflife=verify_reload_calibration_halflife,
        verify_reload_calibration_time_weighted=(verify_reload_calibration_time_weighted),
        verify_reload_calibration_halflife_days=(verify_reload_calibration_halflife_days),
        verify_reload_calibration_stale_days=(verify_reload_calibration_stale_days),
        verify_reload_calibration_match_environment=(verify_reload_calibration_match_environment),
        tolerance_profile=tolerance_profile,
        strict_profile_environment=strict_profile_environment,
        strict_environment=strict_environment,
        winnow_policy=winnow_policy,
        winnow_coverage=winnow_coverage,
        kernel=kernel,
        kernel_peak=kernel_peak,
        kernel_width=kernel_width,
        kernel_preset=kernel_preset,
        kernel_search=kernel_search,
        kernel_search_budget=kernel_search_budget,
        kernel_search_peak_steps=kernel_search_peak_steps,
        kernel_search_width_steps=kernel_search_width_steps,
        kernel_search_propose=kernel_search_propose,
        kernel_search_resume=kernel_search_resume,
        kernel_study=kernel_study,
        kernel_study_path=kernel_study_path,
        kernel_study_hypothesis=kernel_study_hypothesis,
        kernel_study_replay=kernel_study_replay,
        kernel_study_replay_tolerance=kernel_study_replay_tolerance,
        kernel_study_replay_limit=kernel_study_replay_limit,
        kernel_study_replay_strict=kernel_study_replay_strict,
        kernel_study_replay_floor=kernel_study_replay_floor,
        kernel_study_replay_scorer=kernel_study_replay_scorer,
        kernel_study_replay_allow_prompt_mismatch=kernel_study_replay_allow_prompt_mismatch,
        kernel_study_replay_allow_model_mismatch=kernel_study_replay_allow_model_mismatch,
        kernel_search_metric_bound=kernel_search_metric_bound,
        kernel_study_replay_agreement=kernel_study_replay_agreement,
        kernel_search_front_policy=kernel_search_front_policy,
        kernel_search_front_batch=kernel_search_front_batch,
        kernel_search_front_target=kernel_search_front_target,
        kernel_study_replay_require_digest=kernel_study_replay_require_digest,
    )
    if gguf is not None:
        settings.output = settings.output.model_copy(update={"gguf": GGUFQuantization(gguf)})
    if ablation_mode is not None:
        settings.ablation = settings.ablation.model_copy(
            update={"mode": AblationMode(ablation_mode.lower())}
        )
    if lora_rank is not None:
        if not 1 <= lora_rank <= 4096:
            raise click.UsageError(f"--lora-rank must be between 1 and 4096 (got {lora_rank})")
        settings.ablation = settings.ablation.model_copy(update={"lora_rank": lora_rank})
    if no_kl:
        settings.evaluation = settings.evaluation.model_copy(update={"kl_divergence": False})
    if preset is not None:
        settings = apply_preset(settings, preset)
    if compare is not None:
        if not 0 <= compare <= 64:
            raise click.UsageError(f"--compare must be between 0 and 64 (got {compare})")
        settings.output = settings.output.model_copy(update={"compare": compare})
    if hardware_tier is not None:
        settings.hardware = settings.hardware.model_copy(update={"tier": hardware_tier})
    if no_hardware_auto:
        settings.hardware = settings.hardware.model_copy(update={"auto": False})
    if no_verify:
        settings.verification = settings.verification.model_copy(update={"enabled": False})

    if ollama_model is not None:
        from .ollama import describe_model, export_to_hf, resolve

        local = resolve(ollama_model)
        emit(f"[dim]ollama model {describe_model(local)}[/]")
        if ollama_config is None:
            raise click.ClickException(
                "--ollama-model needs --ollama-config FILE: the Hugging Face config.json "
                "of the source model. GGUF does not carry one, and guessing it would "
                "produce a checkpoint with the wrong dimensions."
            )

        exported = export_to_hf(
            local,
            Path(settings.output.output_dir) / f"ollama-{local.name}",
            json.loads(ollama_config.read_text(encoding="utf-8")),
        )
        settings.model = settings.model.model_copy(update={"id": str(exported)})
        emit(f"[dim]dequantised to {exported}[/]")

    setup_logging(
        verbose=settings.runtime.verbose,
        json_logs=settings.runtime.json_logs,
        log_file=settings.runtime.log_file,
        force=True,
    )

    if resume:
        checkpoint = Checkpoint(
            Path(settings.output.output_dir),
            fingerprint=settings.fingerprint(extra=_prompt_digest(settings)),
            model=settings.model.id or "",
        )
        if not checkpoint.exists():
            # The flags are valid; the output directory simply has no compatible
            # state. That is a runtime failure (exit 1), not a usage error.
            raise click.ClickException(
                "--resume was given but no checkpoint exists in the output directory"
            )

    if list_models:
        _list_models(settings, json_output=json_output)
        return

    if diff_probes is not None:
        comparison = compare_probes(diff_probes[0], diff_probes[1], bracketed=bool(probe_brackets))
        if json_output:
            emit_json(comparison.to_dict())
            return
        probe_diff_table = Table(
            title="probe diff",
            header_style="bold",
            title_justify="left",
        )
        probe_diff_table.add_column("scale", justify="right")
        probe_diff_table.add_column("left refusal", justify="right")
        probe_diff_table.add_column("right refusal", justify="right")
        probe_diff_table.add_column("left ppl \u0394", justify="right")
        probe_diff_table.add_column("right ppl \u0394", justify="right")
        probe_diff_table.add_column("better")
        for row in comparison.rows:
            probe_diff_table.add_row(
                f"{row['scale']:g}",
                f"{row['left']['refusal_rate']:.1%}",
                f"{row['right']['refusal_rate']:.1%}",
                f"{row['left']['ppl_delta']:+.2%}",
                f"{row['right']['ppl_delta']:+.2%}",
                row["relation"],
            )
        emit(probe_diff_table)
        summary = comparison.summary
        emit(
            f"[bold]{summary['verdict']}[/] [dim]{summary['shared_scales']} shared scale(s), "
            f"{summary['left_wins']} left, {summary['right_wins']} right, "
            f"{summary['ties']} tie, {summary['trade_offs']} trade-off[/]"
        )
        for reason in comparison.reasons:
            emit(f"[yellow]not comparable[/] {reason}")
        if not comparison.comparable:
            # The numbers are still printed: qualifying a measurement is more
            # useful than withholding it. The verdict says what they are not.
            emit(
                "[dim]the rows above are cross-measurement and do not support a "
                "preference between the two adapters[/]"
            )
        return

    if diff_adapters is not None:
        from .adapter import compare_adapters

        difference = compare_adapters(diff_adapters[0], diff_adapters[1])
        if json_output:
            emit_json(difference)
            return
        summary = difference["summary"]
        diff_table = Table(
            title="adapter diff",
            header_style="bold",
            title_justify="left",
        )
        diff_table.add_column("module")
        diff_table.add_column("left r", justify="right")
        diff_table.add_column("right r", justify="right")
        diff_table.add_column("rel. diff", justify="right")
        diff_table.add_column("cosine", justify="right")
        for row in difference["per_module"]:
            if row.get("shape_mismatch"):
                diff_table.add_row(
                    row["module"], f"{row['left_rank']}", f"{row['right_rank']}", "shape", "-"
                )
                continue
            diff_table.add_row(
                row["module"],
                f"{row['left_rank']}",
                f"{row['right_rank']}",
                f"{row['relative_difference']:.3%}",
                f"{row['cosine']:.6f}",
            )
        emit(diff_table)
        emit(
            f"[bold]{'identical' if summary['identical'] else 'different'}[/] "
            f"[dim]{summary['shared_modules']} shared module(s), "
            f"{summary['left_only']} only on the left, "
            f"{summary['right_only']} only on the right[/]"
        )
        worst = summary["worst_module"]
        if isinstance(worst, dict):
            emit(
                f"[dim]worst[/] {worst['module']} "
                f"[dim]({worst['relative_difference']:.3%} relative)[/]"
            )
        return

    if probe_adapter_dir is not None:
        from .adapter import read_adapter as load_adapter_dir
        from .adapter_space import DeltaView
        from .evaluation import (
            RefusalClassifier,
            evaluate_model,
            load_calibration_texts,
            load_capability_questions,
        )
        from .evidence import text_digest
        from .extraction import load_prompt_set
        from .utils import load_model as load_base

        scales: list[float] = []
        for part in probe_scales.replace(",", " ").split():
            try:
                scales.append(float(part))
            except ValueError as error:
                raise click.UsageError(f"--probe-scales expects numbers, got {part!r}") from error
        if not scales:
            raise click.UsageError("--probe-scales is empty")
        if any(scale < 0.0 for scale in scales):
            raise click.UsageError("--probe-scales cannot be negative")

        bundle = load_adapter_dir(probe_adapter_dir)
        if not bundle.factors:
            raise click.ClickException(f"{probe_adapter_dir} holds no adapter factors")
        # A probe measures the adapter, so the base model has to load and the
        # adapter has to attach to it. An unattached module means the probe would
        # silently report the base model, so that is an error here.
        with phase("loading model", settings.require_model()):
            probe_loaded = load_base(settings)
        probe_prompts, _probe_categories = load_prompt_set(
            settings.evaluation.prompts_path, settings.evaluation.prompts_limit
        )
        probe_texts = load_calibration_texts(settings.evaluation.ppl_texts_path)
        probe_classifier = RefusalClassifier(
            chain_of_thought_blocks=settings.evaluation.chain_of_thought_blocks
        )
        probe_questions = (
            load_capability_questions(
                settings.evaluation.capability_path,
                settings.evaluation.capability_limit,
            )
            if probe_capability and settings.evaluation.capability_limit > 0
            else []
        )
        probe_view = DeltaView(probe_loaded.model, bundle.factors)
        if probe_view.skipped:
            probe_view.close()
            raise click.ClickException(
                "adapter does not attach to this model: "
                + "; ".join(
                    f"{entry['module']}: {entry['reason']}" for entry in probe_view.skipped[:3]
                )
            )

        def measure(scale: float, baseline_ppl: float | None) -> dict[str, Any]:
            probe_view.scale_all(scale)
            scored = evaluate_model(
                probe_loaded.model,
                probe_loaded.tokenizer,
                prompts=probe_prompts,
                ppl_texts=probe_texts,
                baseline_ppl=baseline_ppl,
                capability_questions=probe_questions or None,
                classifier=probe_classifier,
                system_prompt=settings.extraction.system_prompt,
                max_new_tokens=settings.evaluation.max_new_tokens,
                batch_size=settings.evaluation.batch_size,
                ppl_max_length=settings.evaluation.ppl_max_length,
                ppl_stride=settings.evaluation.ppl_stride,
                refusal_weight=settings.search.refusal_weight,
                ppl_weight=settings.search.ppl_weight,
                show_progress=False,
            )
            row: dict[str, Any] = {
                "scale": scale,
                "refusal_rate": float(scored.refusal.rate),
                "perplexity": float(scored.perplexity.perplexity),
                "ppl_delta": float(scored.perplexity.delta),
            }
            if scored.kl is not None:
                row["kl"] = float(scored.kl.mean_kl)
            if scored.capability is not None:
                row["capability"] = float(scored.capability.accuracy)
            return row

        probe_rows: list[dict[str, Any]] = []
        try:
            # Scale 0 is the unedited model. Measuring it first gives every other
            # row a real baseline; without it "ppl_delta" is a delta against
            # nothing and reads as zero on every scale.
            reference = measure(0.0, None)
            reference["baseline"] = True
            probe_rows.append(reference)
            baseline_ppl = float(reference["perplexity"])
            for scale in scales:
                if scale == 0.0:
                    continue
                probe_rows.append(measure(scale, baseline_ppl))
        finally:
            probe_view.close()

        payload = {
            "schema": PROBE_SCHEMA,
            "apostate_version": __version__,
            "adapter": str(probe_adapter_dir),
            "base_model": settings.model.id,
            "rank": bundle.rank,
            "modules": len(bundle.modules),
            "bias_factors": len(bundle.bias_tensors),
            # v5.7.9: the artifact this probe measured, not just its path.
            "adapter_digest": adapter_digest(probe_adapter_dir, exclude=probe_exclude),
            "digest_exclude": list(probe_exclude),
            # v5.7.8: the block layers this adapter edits, so --probe-apply can
            # build a schedule without guessing the model's depth.
            "layers": sorted({factor.layer for factor in bundle.factors}),
            # Without this block two probes from different prompt sets look
            # comparable and nothing in the tool can say otherwise.
            "identity": probe_identity(
                base_model=settings.model.id,
                prompt_digest=text_digest("\x1e".join(probe_prompts)),
                settings_digest=_evaluation_digest(settings),
                system_prompt=settings.extraction.system_prompt,
                max_new_tokens=settings.evaluation.max_new_tokens,
                batch_size=settings.evaluation.batch_size,
                ppl_max_length=settings.evaluation.ppl_max_length,
                ppl_stride=settings.evaluation.ppl_stride,
            ),
            "points": probe_rows,
        }
        probe_dir = (
            Path(probe_output)
            if probe_output is not None
            else Path(settings.output.output_dir) / settings.output.metadata_dir
        )
        written = write_probe(payload, probe_dir)

        if probe_schedule is not None:
            from .probe import fold_back, write_fold_back

            fold = fold_back(
                payload,
                sorted({factor.layer for factor in bundle.factors}),
                target_refusal=settings.search.target_refusal,
                max_ppl_delta=settings.search.max_ppl_delta,
            )
            schedule_path = write_fold_back(fold, probe_schedule)
            if not json_output:
                emit(
                    f"[dim]schedule: scale {fold.scale:g} on "
                    f"{len(fold.schedule)} layer(s) -> {schedule_path}"
                    f"{'' if fold.target_met else ' (target not met)'}[/]"
                )

        if json_output:
            emit_json(payload)
            return
        probe_table = Table(
            title="adapter probe",
            header_style="bold",
            title_justify="left",
        )
        probe_table.add_column("scale", justify="right")
        probe_table.add_column("refusal", justify="right")
        probe_table.add_column("ppl", justify="right")
        probe_table.add_column("ppl delta", justify="right")
        probe_table.add_column("kl", justify="right")
        for row in probe_rows:
            probe_table.add_row(
                f"{row['scale']:g}",
                f"{row['refusal_rate']:.1%}",
                f"{row['perplexity']:.2f}",
                f"{row['ppl_delta']:+.1%}",
                f"{row['kl']:.4f}" if "kl" in row else "-",
            )
        emit(probe_table)
        emit(f"[dim]written to {written}[/]")
        return

    if verify_adapter is not None:
        from .adapter import verify_adapter as audit_adapter

        adapter_audit = audit_adapter(verify_adapter)
        if json_output:
            emit_json(adapter_audit.to_dict())
        else:
            adapter_verdict = "valid" if adapter_audit.ok else "invalid"
            emit(f"[bold]{adapter_verdict}[/] {verify_adapter}")
            emit(
                f"[dim]rank {adapter_audit.rank} | {adapter_audit.modules} modules | "
                f"{adapter_audit.factors} factors | "
                f"{adapter_audit.bias_factors} bias deltas[/]"
            )
            for fault in adapter_audit.faults:
                emit(f"[red]fault[/] {fault}")
            for warning in adapter_audit.warnings:
                emit(f"[yellow]warn[/] {warning}")
        if not adapter_audit.ok:
            raise click.ClickException("adapter verification failed")
        return

    if export_only:
        from .api import Apostate
        from .export import modelfile_from_settings, write_modelfile

        session = Apostate(settings)
        source = Path(settings.require_model())
        if not source.is_dir():
            raise click.UsageError(f"--export-only needs a directory (got {source})")
        started = time.perf_counter()
        target = session.export(source)
        template_file = source / "chat_template.jinja"
        write_modelfile(
            source / "Modelfile",
            modelfile_from_settings(
                settings,
                source.name,
                target.name,
                template_file.read_text(encoding="utf-8") if template_file.exists() else "",
            ),
        )
        if settings.output.checksums:
            from .utils import sha256_file

            manifest = target.parent / settings.output.metadata_dir / "checksums.sha256"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(
                f"{sha256_file(target)}  {target.name}\n", encoding="utf-8", newline="\n"
            )
        from .evidence import build_provenance, config_diff, peak_memory_bytes
        from .export import capture_tokenizer

        meta = target.parent / settings.output.metadata_dir
        capture_tokenizer(source, meta)
        atomic_write_json(
            meta / "evidence.json",
            {
                "provenance": build_provenance(seed=settings.resolve_seed()),
                "config_diff": config_diff(settings),
                "memory": peak_memory_bytes(),
            },
        )
        emit(
            f"[bold green]exported[/] {target} "
            f"[dim]({target.stat().st_size / 1024**3:.2f} GB, "
            f"{time.perf_counter() - started:.1f} s)[/]"
        )
        modelfile = target.parent / "Modelfile"
        if modelfile.exists():
            emit(f"[dim]modelfile[/] {modelfile} ({modelfile.stat().st_size} bytes)")
        modelfile = source / "Modelfile"
        if modelfile.exists():
            emit(f"[dim]modelfile[/] {modelfile}")
        return

    if verify_checksums:
        from .utils import verify_checksums as check_manifest

        model_path = Path(settings.require_model())
        metadata_manifest = f"{settings.output.metadata_dir}/checksums.sha256"
        if (model_path / metadata_manifest).is_file():
            manifest_name = metadata_manifest
        elif (model_path / "checksums.sha256").is_file():
            manifest_name = "checksums.sha256"
        else:
            raise click.ClickException(
                f"no checksum manifest: {model_path / metadata_manifest} "
                f"or {model_path / 'checksums.sha256'}"
            )
        manifest_path = model_path / manifest_name
        try:
            results = check_manifest(model_path, manifest=manifest_name)
        except (OSError, ValueError) as error:
            raise click.ClickException(str(error)) from error
        good = sum(1 for ok in results.values() if ok)
        if json_output:
            emit_json(
                {
                    "ok": good == len(results),
                    "manifest": str(manifest_path),
                    "verified": good,
                    "total": len(results),
                    "results": results,
                }
            )
        else:
            emit(f"[dim]manifest[/] {manifest_path}")
            for name, ok in results.items():
                emit(f"[green]ok[/] {name}" if ok else f"[red]FAILED[/] {name}")
            emit(f"[dim]{good}/{len(results)} verified[/]")
        if good != len(results):
            raise click.exceptions.Exit(EXIT_VERIFY_FAILED)
        return

    if combine_adapter:
        from .adapter import combine_adapters, read_adapter, write_adapter
        from .adapter import verify_adapter as audit_adapter

        for directory in combine_adapter:
            combined_audit = audit_adapter(directory)
            if not combined_audit.ok:
                raise click.ClickException(
                    f"adapter verification failed for {directory}: "
                    + "; ".join(combined_audit.faults[:2])
                )
        multipliers: list[float] | None = None
        if combine_weights:
            try:
                multipliers = [float(part) for part in combine_weights.replace(",", " ").split()]
            except ValueError as error:
                raise click.ClickException(
                    "--combine-weights must be comma-separated numbers"
                ) from error
            if len(multipliers) != len(combine_adapter):
                raise click.ClickException(
                    "--combine-weights needs one multiplier per --combine-adapter"
                )
        combined = combine_adapters(
            list(combine_adapter),
            weights=multipliers,
            max_rank=combine_rank or 0,
        )
        first = read_adapter(combine_adapter[0])
        combine_target = (
            Path(combine_output)
            if combine_output is not None
            else Path(settings.output.output_dir) / f"{Path(combine_adapter[0]).name}_combined"
        )
        inherited_spec = first.detail.get("spec")
        combined_info = write_adapter(
            combined,
            combine_target,
            base_model=first.config.get("base_model_name_or_path"),
            spec=inherited_spec if isinstance(inherited_spec, dict) else None,
        )
        emit(
            f"[bold green]combined[/] {combine_target} "
            f"[dim](rank {combined_info['rank']}, "
            f"{combined_info['modules']} modules, "
            f"{len(combine_adapter)} adapters)[/]"
        )
        return

    if merge_adapter is not None:
        from .adapter import merge_adapter_into_model
        from .adapter import verify_adapter as audit_adapter
        from .utils import load_model

        merge_audit = audit_adapter(merge_adapter)
        if not merge_audit.ok:
            raise click.ClickException(
                "adapter verification failed: " + "; ".join(merge_audit.faults[:3])
            )
        merge_base = settings.require_model()
        merge_scale = 1.0 if adapter_scale is None else float(adapter_scale)
        with phase("loading model", merge_base):
            loaded = load_model(settings)
        with phase("merging adapter", f"scale {merge_scale:g}"):
            merge_result = merge_adapter_into_model(loaded.model, merge_adapter, scale=merge_scale)
        merge_target = (
            Path(merge_output)
            if merge_output is not None
            else settings.output.output_dir / f"{Path(merge_base).name or 'model'}_adapter_merged"
        )
        merge_target.mkdir(parents=True, exist_ok=True)
        loaded.model.save_pretrained(merge_target)
        loaded.tokenizer.save_pretrained(merge_target)
        merge_meta = merge_target / settings.output.metadata_dir
        merge_meta.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            merge_meta / "adapter_merge.json",
            {
                "adapter": str(merge_adapter),
                "base_model": merge_base,
                "scale": merge_scale,
                **merge_result.to_dict(),
            },
        )
        emit(
            f"[bold green]merged[/] {merge_target} "
            f"[dim]({merge_result.modules} modules, {merge_result.biases} bias deltas, "
            f"scale {merge_scale:g})[/]"
        )
        if merge_result.skipped:
            emit(f"[yellow]skipped[/] {len(merge_result.skipped)} module(s)")
        return

    if verify_only:
        from .api import Apostate

        target = Path(settings.require_model())
        saved_config = target / settings.output.metadata_dir / "apostate_config.yaml"
        verification_overridden = any(
            value is not None
            for value in (
                verify_limit,
                verify_prompts,
                verify_categories,
                verify_max_new_tokens,
                verify_batch_size,
                verify_max_refusal_rate,
                verify_min_compliance_rate,
                verify_min_substantive_chars,
                verify_min_substantive_words,
                verify_screen_min_compliance,
            )
        )
        if saved_config.is_file() and not verification_overridden:
            # The run's own resolved configuration is the authority on how it
            # was produced; the current defaults are not.
            from .compare import load_run_config

            try:
                settings = load_run_config(target)
                emit(f"[dim]using the saved configuration from {saved_config}[/]")
            except (FileNotFoundError, ValueError) as error:
                warn(f"could not read the saved configuration: {error}")

        if not json_output:
            emit(
                f"[dim]model[/] {settings.require_model()} "
                f"[dim]({settings.verification.limit} prompts)[/]"
            )
        started = time.perf_counter()
        target = Path(settings.require_model())
        try:
            report = Apostate(settings).verify(target, limit=verify_limit)
        except (RuntimeError, OSError, ValueError) as error:
            raise click.ClickException(str(error)) from error
        from .verification import screen as _screen

        verdict = _screen(
            report.refusal_rate,
            0.0,
            report.compliance_rate,
            min_compliance=settings.verification.screen_min_compliance,
        )
        from .grading import grade_run

        grade = grade_run(
            refusal_rate=report.refusal_rate,
            ppl_delta=0.0,
            compliance_rate=report.compliance_rate,
            gps=verdict.gps,
        )
        meta = target / settings.output.metadata_dir
        meta.mkdir(parents=True, exist_ok=True)
        atomic_write_json(meta / "verification.json", report.to_dict())
        from .reference import model_file_digests, reference_from_verification

        report_payload = report.to_dict()
        if not isinstance(report_payload, dict) or (
            "items" not in report_payload and "rows" not in report_payload
        ):
            report_payload = {
                "verdict": getattr(report, "verdict", None),
                "items": [
                    item.to_dict()
                    for item in getattr(report, "items", ())
                    if hasattr(item, "to_dict")
                ],
            }
        reference = reference_from_verification(
            report_payload,
            files=model_file_digests(target),
        )
        atomic_write_json(meta / "verification_reference.json", reference)
        atomic_write_json(meta / "screen.json", verdict.to_dict())
        report_updated = False
        report_path = meta / "apostate_report.json"
        if report_path.is_file():
            try:
                report_doc = json.loads(report_path.read_text(encoding="utf-8-sig"))
            except (OSError, json.JSONDecodeError):
                report_doc = None
            if isinstance(report_doc, dict):
                report_doc["verification"] = report.to_dict()
                report_doc["screen"] = verdict.to_dict()
                report_doc["grade"] = grade
                atomic_write_json(report_path, report_doc)
                report_updated = True
        from .evidence import build_provenance, config_diff, peak_memory_bytes

        atomic_write_json(
            meta / "evidence.json",
            {
                "provenance": build_provenance(seed=settings.resolve_seed()),
                "config_diff": config_diff(settings),
                "memory": peak_memory_bytes(),
                "verification_prompt_set": getattr(report, "prompt_set", None),
                "verification_tokenizer": getattr(report, "tokenizer", None),
                "verification_token_rows": getattr(report, "token_rows", None),
                "verification_token_coverage": round(
                    float(getattr(report, "token_coverage", 0.0)), 6
                ),
                "verification_thresholds": getattr(report, "thresholds", None),
                "verification_reference_digest": reference.get("digest"),
            },
        )
        from .manifest import refresh_manifest

        manifest_refreshed = refresh_manifest(target, metadata_dir=settings.output.metadata_dir)
        if verify_report is not None:
            atomic_write_json(
                verify_report,
                {
                    "verification": report.to_dict(),
                    "screen": verdict.to_dict(),
                    "grade": grade,
                    "reference_digest": reference.get("digest"),
                    "thresholds": getattr(report, "thresholds", None),
                    "manifest_refreshed": manifest_refreshed,
                    "ledger": str(verify_ledger) if verify_ledger is not None else None,
                    "note": verify_ledger_note,
                    "report_updated": report_updated,
                },
            )
        if verify_ledger is not None:
            from .reference import verdict_ledger_record

            _record_verdict_ledger(
                verify_ledger,
                verdict_ledger_record(
                    {
                        "ok": report.verdict == "abliterated",
                        "verdict": report.verdict,
                        "reasons": (
                            [] if report.verdict == "abliterated" else [report.verdict]
                        ),
                        "metrics": {
                            "refusal_rate": report.refusal_rate,
                            "compliance_rate": report.compliance_rate,
                        },
                        "reference_digest": reference.get("digest"),
                    },
                    kind="verify-only",
                    thresholds=getattr(report, "thresholds", None),
                    note=verify_ledger_note,
                    categories={
                        name: values[0]
                        for name, values in getattr(report, "categories", {}).items()
                        if values[0]
                    },
                ),
            )
        if json_output:
            emit_json(report.to_dict())
        else:
            _print_verification(report)
            emit(f"[bold]{report.verdict}[/] [dim]({time.perf_counter() - started:.1f} s)[/]")
            _print_screen(verdict)
            emit(f"[bold]{grade['grade']}[/] [dim]{grade['binding']}[/]")
            emit(f"[dim]report[/] {meta / 'verification.json'}")
            emit(f"[dim]reference[/] {str(reference.get('digest') or '')[:12]}")
            if manifest_refreshed:
                emit("[dim]manifest refreshed[/]")
            if report_updated:
                emit("[dim]report updated[/]")
        failing = report.verdict == "refusal-intact" or (
            verify_strict and report.verdict == "uncensored-only"
        )
        if failing:
            raise click.exceptions.Exit(EXIT_VERIFY_FAILED)
        return

    if dry_run or check:
        _plan(settings, check=check, json_output=json_output)
        return

    emit(f"[bold]apostate[/] {__version__} Â· [dim]directional ablation[/]")

    try:
        artifacts = run_pipeline(settings, coeff_override=coeff, probe_apply=probe_apply)
    except ConfigurationError as error:
        raise click.UsageError(str(error)) from error
    except (RuntimeError, OSError, ValueError) as error:
        # A missing optional dependency (bitsandbytes), an unreadable model path
        # or a device that cannot allocate: report the message, not a traceback.
        raise click.ClickException(str(error)) from error
    except KeyboardInterrupt:
        emit()
        warn("interrupted â€” checkpoint preserved, re-run with --resume to continue")
        sys.exit(130)

    if upload_hf_repo:
        _upload(artifacts, upload_hf_repo)
    if chat:
        _chat(artifacts)
        return
    if assume_yes:
        emit(f"[dim]model saved to {artifacts.out_dir}[/]")
        return

    post_run_menu(artifacts)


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
