"""Grouped help for a flag-only command.

Apostate grew past two hundred flags, and Click prints them in declaration
order: ``--model`` sits next to ``--kernel-study-restrict-min-model-share`` with
no hierarchy. The flags are real and documented; the *presentation* is the
problem. This module adds one section table to the command class so the help
output reads as a small set of phases instead of one undifferentiated list.

The grouping is presentation only. Every flag stays registered, every
invocation is unchanged, and a flag missing from the group table still appears
under ``other`` — a new option can never disappear from ``--help`` because
someone forgot to file it. ``apostate --help --all`` prints the flat list, so
the exhaustive reference is still one flag away.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

__all__ = [
    "GROUP_ORDER",
    "OTHER_GROUP",
    "group_for",
    "grouped_rows",
    "render_flat_help",
    "render_grouped_help",
]

#: Section order. Run first: it answers "how do I make this do the thing".
GROUP_ORDER: tuple[str, ...] = (
    "run — the one command most people need",
    "model and output",
    "subspace",
    "ablation",
    "search",
    "adapter",
    "kernel",
    "evaluation",
    "verification and audit",
    "maintenance",
)

#: Fallback for any option the table does not name.
OTHER_GROUP = "other"

#: Option name → section. Keys are Click's parameter names, which survive the
#: ``--flag`` to attribute translation, so this table does not have to repeat
#: the dashes.
_GROUPS: dict[str, str] = {
    # run
    "model_id": "run — the one command most people need",
    "output_dir": "run — the one command most people need",
    "preset": "run — the one command most people need",
    "auto_tune": "run — the one command most people need",
    "coeff": "run — the one command most people need",
    "dry_run": "run — the one command most people need",
    "check": "run — the one command most people need",
    "yes": "run — the one command most people need",
    "resume": "run — the one command most people need",
    "verbose": "run — the one command most people need",
    # model and output
    "quantize": "model and output",
    "device_map": "model and output",
    "seed": "model and output",
    "private": "model and output",
    "upload_hf_repo": "model and output",
    "save_name": "model and output",
    "gguf": "model and output",
    "ollama_modelfile": "model and output",
    "model_digest_weights": "model and output",
    "model_digest_sample": "model and output",
    # subspace
    "pca_components": "subspace",
    "direction_selection": "subspace",
    "whiten": "subspace",
    "bootstrap_rounds": "subspace",
    "directions": "subspace",
    "orthogonalize": "subspace",
    "subspace_path": "subspace",
    "subspace": "subspace",
    "subspace_info": "subspace",
    "subspace_validate": "subspace",
    "subspace_diff": "subspace",
    "subspace_apply": "subspace",
    # ablation
    "ablation_mode": "ablation",
    "lora_rank": "ablation",
    "layer_start": "ablation",
    "layer_end": "ablation",
    "layers": "ablation",
    "layer_map": "ablation",
    "biproject": "ablation",
    "winsorize_quantile": "subspace",
    "winsorize_mode": "subspace",
    "cot_blocks": "evaluation",
    "auto_layer_range": "ablation",
    "attn_scale": "ablation",
    "mlp_scale": "ablation",
    "norm_preserve": "ablation",
    "project_bias": "ablation",
    "schedule_path": "ablation",
    # search
    "search_selection": "search",
    "objective": "search",
    "capability_weight": "search",
    "kl_weight": "search",
    "component_steps": "search",
    "refine": "search",
    "refine_bands": "search",
    "refine_budget": "search",
    "refine_tolerance": "search",
    "scorer": "search",
    "scorer_plugins": "search",
    "scorer_settings": "search",
    "search_optimizer": "search",
    "tpe_startup": "search",
    "tpe_candidates": "search",
    "tpe_gamma": "search",
    "tpe_seed": "search",
    "tpe_multivariate": "search",
    "prune": "search",
    "prune_margin": "search",
    "prune_min_prompts": "search",
    "iterate": "search",
    "iterate_passes": "search",
    "iterate_min_refusal": "search",
    "iterate_min_improvement": "search",
    "iterate_strength_scale": "search",
    "iterate_strengths": "search",
    "iterate_bisect_steps": "search",
    "iterate_bisect_policy": "search",
    "iterate_refine_tolerance": "search",
    "iterate_score_tolerance": "search",
    "iterate_patience": "search",
    "winnow": "search",
    "winnow_threshold": "search",
    "winnow_min_layers": "search",
    "winnow_max_layers": "search",
    "winnow_policy": "search",
    "winnow_coverage": "search",
    # adapter
    "export_adapter": "adapter",
    "adapter_rank": "adapter",
    "adapter_rank_energy": "adapter",
    "adapter_plan_cache": "adapter",
    "adapter_plan_dtype": "adapter",
    "adapter_plan_sign": "adapter",
    "adapter_plan_sign_backend": "adapter",
    "adapter_bias": "adapter",
    "adapter_include": "adapter",
    "adapter_exclude": "adapter",
    "adapter_space": "adapter",
    "adapter_scale": "adapter",
    "merge_adapter": "adapter",
    "merge_output": "adapter",
    "combine_adapter": "adapter",
    "combine_weights": "adapter",
    "combine_rank": "adapter",
    "combine_output": "adapter",
    "verify_adapter": "adapter",
    # evaluation
    "benchmark_prompts": "evaluation",
    "compare": "evaluation",
    "chat": "evaluation",
    "no_verify": "evaluation",
    "verify_reload": "evaluation",
    "verify_reload_tolerance": "evaluation",
    "verify_reload_ppl_tolerance": "evaluation",
    "verify_reload_auto_tolerance": "evaluation",
    "verify_reload_calibrate": "evaluation",
    "verify_reload_calibration_margin": "evaluation",
    "verify_reload_calibration_statistic": "evaluation",
    "verify_reload_calibration_context": "evaluation",
    "verify_adopt_tolerances": "evaluation",
    "verify_reload_calibration_halflife": "evaluation",
    "verify_reload_calibration_time_weighted": "evaluation",
    "verify_reload_calibration_halflife_days": "evaluation",
    "verify_reload_calibration_stale_days": "evaluation",
    "verify_reload_calibration_match_environment": "evaluation",
    # verification and audit
    "verify_only": "verification and audit",
    "verify_limit": "verification and audit",
    "verify_checksums": "verification and audit",
    "verify_run": "verification and audit",
    "verify_verification": "verification and audit",
    "verify_mode": "verification and audit",
    "verify_stock": "verification and audit",
    "verify_strict": "verification and audit",
    "inspect_strict": "verification and audit",
    "verify_min_exact": "verification and audit",
    "verify_min_prefix": "verification and audit",
    "verify_max_refusal": "verification and audit",
    "verify_min_token_exact": "verification and audit",
    "verify_min_token_prefix": "verification and audit",
    "verify_token_mode": "verification and audit",
    "verify_require_token_ids": "verification and audit",
    "verify_require_tokenizer": "verification and audit",
    "verify_prompts": "verification and audit",
    "verify_categories": "verification and audit",
    "verify_list_categories": "verification and audit",
    "verify_max_new_tokens": "verification and audit",
    "verify_batch_size": "verification and audit",
    "verify_max_refusal_rate": "verification and audit",
    "verify_min_compliance_rate": "verification and audit",
    "verify_min_substantive_chars": "verification and audit",
    "verify_min_substantive_words": "verification and audit",
    "verify_screen_min_compliance": "verification and audit",
    "verify_tokenizer": "verification and audit",
    "record_reference": "verification and audit",
    "refresh_manifest_path": "verification and audit",
    "verify_ledger": "verification and audit",
    "verify_ledger_note": "verification and audit",
    "verify_ledger_show": "verification and audit",
    "verify_ledger_kind": "verification and audit",
    "verify_ledger_verdict": "verification and audit",
    "verify_ledger_note_match": "verification and audit",
    "verify_ledger_category": "verification and audit",
    "verify_ledger_mode": "verification and audit",
    "verify_ledger_reason": "verification and audit",
"verify_ledger_file_changed": "verification and audit",
"verify_ledger_refusal_mismatch": "verification and audit",
"verify_ledger_min_rows": "verification and audit",
"verify_ledger_max_rows": "verification and audit",
    "verify_ledger_passed": "verification and audit",
    "verify_ledger_failed": "verification and audit",
    "verify_ledger_limit": "verification and audit",
    "verify_ledger_strict": "verification and audit",
    "verify_summary": "verification and audit",
    "verify_diff": "verification and audit",
    "analysis_path": "verification and audit",
    "analysis_top": "verification and audit",
    "analysis_trend_path": "verification and audit",
    "analysis_normalise": "verification and audit",
    "analysis_align": "verification and audit",
    "analysis_diff": "verification and audit",
    "record_force": "verification and audit",
    "verify_report": "verification and audit",
    "verify_model_dir": "verification and audit",
    "verify_basis": "verification and audit",
    "basis_verify": "verification and audit",
    "basis_verify_signature": "verification and audit",
    "basis_sign": "verification and audit",
    "basis_export": "verification and audit",
    "basis_trend": "verification and audit",
    "strict_basis": "verification and audit",
    "strict_environment": "verification and audit",
    "tolerance_profile": "verification and audit",
    "strict_profile_environment": "verification and audit",
    "list_tolerance_profiles": "verification and audit",
    "profile_report_name": "verification and audit",
    "profile_report_strict": "verification and audit",
    "profile_report_max_age_days": "verification and audit",
    "gate_manifest_path": "verification and audit",
    "verify_gate_manifest_path": "verification and audit",
    "gate_manifest_sign": "verification and audit",
    "gate_manifest_verify_signature": "verification and audit",
    "gate_manifest_strict": "verification and audit",
    "gate_manifest_root": "verification and audit",
    "gate_manifest_include": "verification and audit",
    "gate_manifest_model": "verification and audit",
    "gate_manifest_model_metadata": "verification and audit",
    "gate_manifest_model_index": "verification and audit",
    "gate_manifest_model_name": "verification and audit",
    "gate_manifest_portable": "verification and audit",
    "gate_bundle": "verification and audit",
    "check_determinism": "verification and audit",
    # maintenance
    "doctor": "maintenance",
    "schema": "maintenance",
    "list_presets": "maintenance",
    "list_models": "maintenance",
    "list_architectures": "maintenance",
    "list_ollama": "maintenance",
    "ollama_model": "maintenance",
    "ollama_config": "maintenance",
    "export_only": "maintenance",
    "preflight": "maintenance",
    "preflight_lenient": "maintenance",
    "ledger_export_path": "maintenance",
    "ledger_import_path": "maintenance",
    "ledger_prune_keep": "maintenance",
    "ledger_age": "maintenance",
    "promote_run": "maintenance",
    "promote_profile": "maintenance",
    "promote_profile_extends": "maintenance",
    "promote_profile_inherit": "maintenance",
    "inspect_path": "maintenance",
    "diff_paths": "maintenance",
    "from_report": "maintenance",
    "reproduce_path": "maintenance",
    "migrate_config": "maintenance",
    "catalogue_add": "maintenance",
    "catalogue": "maintenance",
    "catalogue_list": "maintenance",
    "catalogue_verify": "maintenance",
    "catalogue_filter": "maintenance",
    "check_config": "maintenance",
    "write_config": "maintenance",
    "config_path": "run — the one command most people need",
    "json_output": "maintenance",
    "hardware_tier": "model and output",
    "no_hardware_auto": "model and output",
    "no_kl": "evaluation",
    "basis_journal": "verification and audit",
    "basis_json": "verification and audit",
    "version": "maintenance",
    "help": "maintenance",
    "help_all": "maintenance",
    "assume_yes": "run — the one command most people need",
    "probe_adapter_dir": "adapter",
    "probe_scales": "adapter",
    "probe_output": "adapter",
    "probe_capability": "adapter",
    "probe_exclude": "adapter",
    "probe_schedule": "adapter",
    "probe_apply": "adapter",
    "probe_brackets": "adapter",
    "diff_adapters": "adapter",
    "diff_probes": "adapter",
}

#: Kernel gets its own section, matched by prefix so the ~40 kernel flags do not
#: have to be listed one by one. A new ``--kernel-*`` flag files itself.
_KERNEL_PREFIXES: tuple[str, ...] = ("kernel",)


def group_for(name: str) -> str:
    """The section a parameter belongs to.

    The explicit table wins; then the ``kernel`` prefix; then ``other``. A new
    option is therefore never invisible, only unfiled.
    """
    if name in _GROUPS:
        return _GROUPS[name]
    lowered = name.lower()
    # Click's own auto-generated ``--help`` parameter.
    if lowered.startswith("_click"):
        return "maintenance"
    if any(lowered.startswith(prefix) for prefix in _KERNEL_PREFIXES):
        return "kernel"
    return OTHER_GROUP


def grouped_rows(
    params: Iterable[Any],
) -> dict[str, list[Any]]:
    """Bucket Click parameters by section, preserving declaration order.

    Sections with no parameters are omitted, so a build without the kernel
    extras does not print an empty heading.
    """
    buckets: dict[str, list[Any]] = {}
    for param in params:
        buckets.setdefault(group_for(param.name), []).append(param)
    ordered: dict[str, list[Any]] = {}
    for section in GROUP_ORDER:
        if buckets.get(section):
            ordered[section] = buckets[section]
    if buckets.get(OTHER_GROUP):
        ordered[f"{OTHER_GROUP} (unfiled)"] = buckets[OTHER_GROUP]
    # A section the order table does not know still prints, so a plugin-provided
    # option cannot vanish.
    for section, entries in buckets.items():
        if section in GROUP_ORDER or section == OTHER_GROUP:
            continue
        ordered[section] = entries
    return ordered


def render_grouped_help(
    command: Any,
    ctx: Any,
    *,
    formatter: Any,
) -> None:
    """Write the grouped option list where Click would have written the flat one.

    Called from :meth:`format_options`, so Click's usage line, description and
    epilog still come from Click itself. Only the option block changes.
    """
    rows = grouped_rows(command.get_params(ctx))
    visible: list[tuple[str, list[tuple[str, str]]]] = []
    for heading, entries in rows.items():
        records = [record for param in entries if (record := param.get_help_record(ctx))]
        if records:
            visible.append((heading, records))

    if not visible:
        return
    for heading, records in visible:
        with formatter.section(heading):
            formatter.write_dl(records)


def render_flat_help(command: Any, ctx: Any, *, formatter: Any) -> None:
    """The pre-5.7.3 flat list, preserved behind ``--help-all``.

    Grouping is a reading aid, not a gate: the exhaustive reference has to stay
    reachable in one flag, and a script that greps the flat output keeps working.
    """
    records = [
        record for param in command.get_params(ctx) if (record := param.get_help_record(ctx))
    ]
    if records:
        with formatter.section("Options"):
            formatter.write_dl(records)
