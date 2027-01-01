"""Apostate â€” automated censorship removal from causal language models.

The public surface is intentionally small. Everything that matters is a pure
function over tensors or a small dataclass, so that the pipeline can be driven
from the CLI, from a notebook, or from another program without hidden state.

Typical programmatic use::

    from apostate import Settings, extract_refusal_subspace, abliterate_model

    settings = Settings.from_yaml("configs/default.yaml")
    settings.model.id = "Qwen/Qwen2.5-7B-Instruct"
    ...
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.0.2"

_LAZY_EXPORTS: dict[str, str] = {
    # config
    "Settings": "apostate.config",
    "ModelConfig": "apostate.config",
    "ExtractionConfig": "apostate.config",
    "AblationConfig": "apostate.config",
    "SearchConfig": "apostate.config",
    "EvaluationConfig": "apostate.config",
    "OutputConfig": "apostate.config",
    "RuntimeConfig": "apostate.config",
    "QuantizationMethod": "apostate.config",
    "DirectionMode": "apostate.config",
    "AblationMode": "apostate.config",
    "load_settings": "apostate.config",
    # extraction
    "PromptPair": "apostate.extraction",
    "RefusalSubspace": "apostate.extraction",
    "collect_residuals": "apostate.extraction",
    "extract_refusal_subspace": "apostate.extraction",
    "load_prompt_pairs": "apostate.extraction",
    # steering
    "SteeringField": "apostate.steering",
    "field_from_subspace": "apostate.steering",
    "steering_context": "apostate.steering",
    "steer_hidden": "apostate.steering",
    # ablation
    "AblationReport": "apostate.ablation",
    "AblationSpec": "apostate.ablation",
    "ModuleTarget": "apostate.ablation",
    "WeightSnapshot": "apostate.ablation",
    "abliterate_model": "apostate.ablation",
    "apply_orthogonal_projection": "apostate.ablation",
    "layer_energy": "apostate.ablation",
    "low_rank_delta": "apostate.ablation",
    "resolve_targets": "apostate.ablation",
    # adapters
    "AdapterReport": "apostate.adapter",
    "AdapterBundle": "apostate.adapter",
    "AdapterAudit": "apostate.adapter",
    "LoraFactor": "apostate.adapter",
    "MergeReport": "apostate.adapter",
    "build_adapter": "apostate.adapter",
    "combine_adapters": "apostate.adapter",
    "compare_adapters": "apostate.adapter",
    "factor_delta": "apostate.adapter",
    "factor_delta_capped": "apostate.adapter",
    # tpe
    "TPESampler": "apostate.tpe",
    "Numeric": "apostate.tpe",
    "Categorical": "apostate.tpe",
    "merge_adapter": "apostate.adapter",
    "merge_adapter_into_model": "apostate.adapter",
    "rank_for_energy": "apostate.adapter",
    "read_adapter": "apostate.adapter",
    "scale_adapter": "apostate.adapter",
    "suggest_rank": "apostate.adapter",
    "verify_adapter": "apostate.adapter",
    "write_adapter": "apostate.adapter",
    # adapter-space evaluation
    "DeltaView": "apostate.adapter_space",
    "ReferenceAdapter": "apostate.adapter_space",
    "RowNormProfile": "apostate.adapter_space",
    "distill_adapter": "apostate.adapter",
    "train_adapter": "apostate.adapter",
    "build_reference": "apostate.adapter_space",
    "probe_adapter": "apostate.adapter_space",
    # evaluation
    "EvalResult": "apostate.evaluation",
    "RefusalClassifier": "apostate.evaluation",
    "evaluate_model": "apostate.evaluation",
    "evaluate_perplexity": "apostate.evaluation",
    "evaluate_refusal": "apostate.evaluation",
    "wilson_interval": "apostate.evaluation",
    "KLResult": "apostate.evaluation",
    "TopKDistribution": "apostate.evaluation",
    "capture_topk": "apostate.evaluation",
    "kl_divergence": "apostate.evaluation",
    # optimisation
    "AdaptiveSearch": "apostate.optimization",
    "SearchRecord": "apostate.optimization",
    "SearchResult": "apostate.optimization",
    "pareto_front": "apostate.optimization",
    "select_best": "apostate.optimization",
    # projection surgery
    "SurgeryPolicy": "apostate.surgery",
    "preserve_row_norms": "apostate.surgery",
    "project_bias": "apostate.surgery",
    "project_matrix": "apostate.surgery",
    "row_norm_gain": "apostate.surgery",
    "row_norm_gain_from_projection": "apostate.surgery",
    # trial pruning
    "PrunePolicy": "apostate.pruning",
    "PruneReport": "apostate.pruning",
    # basis scheduling
    "schedule_rows": "apostate.subspace",
    # reproducibility
    "build_manifest": "apostate.manifest",
    "verify_manifest": "apostate.manifest",
    "write_manifest": "apostate.manifest",
    "file_digest": "apostate.manifest",
    "environment": "apostate.manifest",
    "build_gate_manifest": "apostate.manifest",
    "verify_gate_manifest": "apostate.manifest",
    "write_gate_manifest": "apostate.manifest",
    "load_gate_manifest": "apostate.manifest",
    "sign_gate_manifest": "apostate.manifest",
    "verify_gate_signature": "apostate.manifest",
    "find_manifest": "apostate.manifest",
    "find_manifests": "apostate.manifest",
    "bundle_gate_manifest": "apostate.manifest",
    "verify_bundle_digest": "apostate.manifest",
    # quantisation
    "QuantAblator": "apostate.quantization",
    "dequantize_weight": "apostate.quantization",
    # hardware / export / verification
    "HardwareProfile": "apostate.hardware",
    "apply_profile": "apostate.hardware",
    "detect_hardware": "apostate.hardware",
    "ExportError": "apostate.export",
    "ModelfileContext": "apostate.export",
    "convert_to_gguf": "apostate.export",
    "render_modelfile": "apostate.export",
    "OllamaModel": "apostate.ollama",
    "list_models": "apostate.ollama",
    "resolve": "apostate.ollama",
    "VerificationReport": "apostate.verification",
    "run_verification": "apostate.verification",
    "ScreenResult": "apostate.verification",
    "screen": "apostate.verification",
    "Architecture": "apostate.architectures",
    "REGISTRY": "apostate.architectures",
    "detect_architecture": "apostate.architectures",
    "list_architectures": "apostate.architectures",
    # api / hooks
    "Apostate": "apostate.api",
    "HookContext": "apostate.hooks",
    "HookRegistry": "apostate.hooks",
    "hooks": "apostate.hooks",
    "apply_preset": "apostate.config",
    "PRESETS": "apostate.config",
    "STAGES": "apostate.hooks",
    "format_bytes": "apostate.utils",
    "verify_checksums": "apostate.utils",
    "emit_stage": "apostate.hooks",
    "modelfile_from_settings": "apostate.export",
    "missing_checksums": "apostate.utils",
    "ensure_directory": "apostate.utils",
    "timed_stage": "apostate.hooks",
    "gguf_quantization_options": "apostate.export",
    "GGUFQuantization": "apostate.config",
    # public surface
    "SCHEMA_VERSION": "apostate.config",
    "migrate_config": "apostate.config",
    "parse_layer_map": "apostate.config",
    "parse_layer_pins": "apostate.config",
    "validate_layer_map": "apostate.config",
    "compare_reference": "apostate.reference",
    "load_reference": "apostate.reference",
    "load_reference_document": "apostate.reference",
    "reference_digest": "apostate.reference",
    "prompt_set_metadata": "apostate.verification",
    "load_verification_prompts": "apostate.verification",
    "environment_severity": "apostate.environment",
    "RunningMoments": "apostate.extraction",
    "parse_scorer_settings": "apostate.config",
    "logit_refusal_score": "apostate.evaluation",
    "check_reproduce": "apostate.reproduce",
    "add_to_catalogue": "apostate.catalogue",
    "list_catalogue": "apostate.catalogue",
    "verify_catalogue": "apostate.catalogue",
    "tokenize_ids": "apostate.verification",
    "tokenizer_fingerprint": "apostate.verification",
    "load_tokenizer_fingerprint": "apostate.verification",
    "summarise_reference": "apostate.reference",
    "reference_from_verification": "apostate.reference",
    "diff_references": "apostate.reference",
    "analysis_hotspots": "apostate.analysis",
    "analysis_summary": "apostate.analysis",
    "analysis_trend": "apostate.analysis",
    "build_analysis": "apostate.analysis",
    "compare_analysis": "apostate.analysis",
    "grade_run": "apostate.grading",
    "compare_verdict": "apostate.grading",
    "recommend": "apostate.grading",
    "build_provenance": "apostate.evidence",
    "config_diff": "apostate.evidence",
    "text_digest": "apostate.evidence",
    "refresh_manifest": "apostate.manifest",
    "audit_checksums": "apostate.reverify",
    "audit_saved_run": "apostate.reverify",
    "audit_state_file": "apostate.reverify",
    "audit_checkpoint": "apostate.reverify",
    "append_verdict_ledger": "apostate.reference",
    "read_verdict_ledger": "apostate.reference",
    "verdict_ledger_record": "apostate.reference",
    "verdict_ledger_summary": "apostate.reference",
    "VERDICT_LEDGER_SCHEMA": "apostate.reference",
    "canonical_json": "apostate.reference",
    "compare_probes": "apostate.probe",
    "fold_back": "apostate.probe",
    "read_journal": "apostate.journal",
    "audit_run": "apostate.journal",
    "audit_tree": "apostate.journal",
    "audit_trend": "apostate.journal",
    "replay_journal": "apostate.journal",
    "summarise_subspace": "apostate.subspace",
    "validate_subspace": "apostate.subspace",
    "load_subspace": "apostate.subspace",
    "export_basis": "apostate.subspace",
    "verify_signature": "apostate.subspace",
    "peak_memory_bytes": "apostate.evidence",
    "weights_digest": "apostate.evidence",
    "write_responses": "apostate.evidence",
    "available_verification_categories": "apostate.verification",
    "verification_category_counts": "apostate.verification",
    # infrastructure
    "Checkpoint": "apostate.checkpoint",
    "CheckpointState": "apostate.checkpoint",
    "Stage": "apostate.checkpoint",
    "ChatSession": "apostate.chat",
    "run_chat": "apostate.chat",
}

if TYPE_CHECKING:  # pragma: no cover - import-time only for type checkers
    from .ablation import (
        AblationReport,
        AblationSpec,
        ModuleTarget,
        WeightSnapshot,
        abliterate_model,
        apply_orthogonal_projection,
        layer_energy,
        resolve_targets,
    )
    from .adapter import (
        AdapterAudit,
        AdapterBundle,
        AdapterReport,
        LoraFactor,
        MergeReport,
        build_adapter,
        combine_adapters,
        compare_adapters,
        factor_delta,
        factor_delta_capped,
        merge_adapter,
        merge_adapter_into_model,
        rank_for_energy,
        read_adapter,
        scale_adapter,
        suggest_rank,
        verify_adapter,
        write_adapter,
    )
    from .adapter_space import (
        DeltaView,
        ReferenceAdapter,
        RowNormProfile,
        build_reference,
        probe_adapter,
    )
    from .chat import ChatSession, run_chat
    from .checkpoint import Checkpoint
    from .config import (
        AblationConfig,
        DirectionMode,
        EvaluationConfig,
        ExtractionConfig,
        ModelConfig,
        OutputConfig,
        QuantizationMethod,
        RuntimeConfig,
        SearchConfig,
        Settings,
        load_settings,
    )
    from .evaluation import (
        EvalResult,
        RefusalClassifier,
        evaluate_model,
        evaluate_perplexity,
        evaluate_refusal,
    )
    from .extraction import (
        PromptPair,
        RefusalSubspace,
        collect_residuals,
        extract_refusal_subspace,
        load_prompt_pairs,
    )
    from .optimization import AdaptiveSearch, SearchRecord, SearchResult
    from .quantization import QuantAblator, dequantize_weight

__all__ = [
    "__version__",
    *_LAZY_EXPORTS,
]


def __getattr__(name: str) -> Any:
    """Resolve public symbols lazily (PEP 562).

    Importing ``apostate`` must not drag torch and transformers into the process:
    ``apostate --help`` should answer in milliseconds, and test collection should
    not pay for a 400 MB import it may never use.
    """
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    module = import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
