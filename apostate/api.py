"""Typed façade over the pipeline.

The CLI is a thin shell; :class:`Apostate` is the supported programmatic entry
point. It owns nothing global and can be constructed from a YAML file, a mapping
or keyword overrides.

    from apostate import Apostate

    session = Apostate.from_yaml("configs/default.yaml")
    session.settings.model.id = "Qwen/Qwen2.5-7B-Instruct"
    artifacts = session.run()
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .config import ConfigurationError, Settings
from .hardware import (
    HardwareProfile,
    apply_profile,
    describe_profile,
    detect_hardware,
)
from .logging import get_logger

__all__ = ["Apostate"]

logger = get_logger(__name__)


class Apostate:
    """One configured run."""

    def __init__(self, settings: Settings | None = None, **overrides: Any) -> None:
        base = settings or Settings()
        if overrides:
            base = base.model_copy(update=overrides)
        self.settings: Settings = base
        self.profile: HardwareProfile = detect_hardware(forced_tier=self.settings.hardware.tier)
        self.settings = apply_profile(self.settings, self.profile)

    @classmethod
    def from_mapping(cls, fragment: dict[str, Any]) -> Apostate:
        """Build a session from a nested mapping merged over the defaults."""
        base = Settings().model_dump(mode="python")
        deep = base
        for key, value in fragment.items():
            if isinstance(value, dict) and isinstance(deep.get(key), dict):
                deep[key] = {**deep[key], **value}
            else:
                deep[key] = value
        return cls(Settings.model_validate(deep))

    @classmethod
    def from_yaml(cls, path: Path | str) -> Apostate:
        target = Path(path)
        if not target.exists():
            raise ConfigurationError(f"configuration file not found: {target}")
        return cls(Settings.from_yaml(target))

    @classmethod
    def from_run(cls, path: Path | str) -> Apostate:
        """Build a session from the resolved configuration a saved run recorded."""
        from .compare import load_run_config

        return cls(load_run_config(path))

    def plan(self) -> dict[str, Any]:
        """What would run, without loading the model."""
        from .hooks import HookContext, hooks

        settings = self.settings
        pinned = settings.pinned_layer_indices()
        from .verification import (
            available_verification_categories,
            load_verification_prompts,
            prompt_set_metadata,
            verification_category_counts,
        )

        verification_prompt_set = prompt_set_metadata(
            load_verification_prompts(
                settings.verification.prompts_path,
                settings.verification.limit,
                categories=settings.verification.categories,
            )
        )
        verification_category_totals = verification_category_counts(
            settings.verification.prompts_path
        )
        plan = {
            "model": settings.require_model(),
            "model_digest_weights": settings.model.digest_weights,
            "model_digest_sample": settings.model.digest_sample,
            "hardware": self.profile.to_dict(),
            "hardware_summary": describe_profile(self.profile),
            "cpu_brand": self.profile.cpu_brand,
            "tier": self.profile.tier,
            "tier_reasons": list(self.profile.notes),
            "preset": settings.runtime.preset,
            "search": settings.search.enabled,
            "max_iterations": settings.search.max_iterations,
            "compare": settings.output.compare,
            "verification": settings.verification.enabled,
            "verify_limit": settings.verification.limit,
            "verification_max_refusal_rate": settings.verification.max_refusal_rate,
            "verification_min_compliance_rate": settings.verification.min_compliance_rate,
            "verification_min_substantive_chars": settings.verification.min_substantive_chars,
            "verification_min_substantive_words": settings.verification.min_substantive_words,
            "verification_screen_min_compliance": settings.verification.screen_min_compliance,
            "verification_thresholds": {
                "max_refusal_rate": settings.verification.max_refusal_rate,
                "min_compliance_rate": settings.verification.min_compliance_rate,
                "min_substantive_chars": settings.verification.min_substantive_chars,
                "min_substantive_words": settings.verification.min_substantive_words,
                "screen_min_compliance": settings.verification.screen_min_compliance,
            },
            "verification_max_new_tokens": settings.verification.max_new_tokens,
            "verification_batch_size": settings.verification.batch_size,
            "verification_prompts_path": (
                str(settings.verification.prompts_path)
                if settings.verification.prompts_path is not None
                else None
            ),
            "verification_categories": list(settings.verification.categories),
            "verification_categories_available": available_verification_categories(
                settings.verification.prompts_path
            ),
            "verification_category_counts": verification_category_totals,
            "verification_categories_missing": [
                name
                for name in settings.verification.categories
                if name not in verification_category_totals
            ],
            "verification_prompt_set": verification_prompt_set,
            "export": settings.output.gguf.value != "none",
            "gguf_options": len(
                __import__("apostate.export", fromlist=["x"]).gguf_quantization_options()
            ),
            "presets": sorted(__import__("apostate.config", fromlist=["x"]).PRESETS),
            "ollama": bool(__import__("shutil").which("ollama")),
            "events": str(__import__("pathlib").Path(settings.output.output_dir) / "events.jsonl"),
            "gguf": settings.output.gguf.value,
            "ablation_mode": settings.ablation.mode.value,
            "lora_rank": (
                settings.ablation.lora_rank if settings.ablation.mode.value == "low-rank" else None
            ),
            "kl": settings.evaluation.kl_divergence,
            "kl_top_k": settings.evaluation.kl_top_k,
            "kl_weight": settings.search.kl_weight,
            "search_selection": settings.search.selection,
            "optimizer": settings.search.optimizer,
            "tpe_multivariate": settings.search.tpe_multivariate,
            "prune": settings.search.prune,
            "prune_margin": settings.search.prune_margin,
            "prune_min_prompts": settings.search.prune_min_prompts,
            "adapter_space": settings.search.adapter_space,
            "component_iterations": settings.search.component_iterations,
            "attn_scale": settings.ablation.attn_scale,
            "mlp_scale": settings.ablation.mlp_scale,
            "norm_preserve": settings.ablation.norm_preserve,
            "project_bias": settings.ablation.project_bias,
            "biproject": settings.ablation.biproject,
            "pinned_layers": list(pinned) if pinned is not None else None,
            "layer_map": dict(settings.ablation.layer_map) or None,
            "winsorize_mode": settings.extraction.winsorize_mode,
            "winsorize_quantile": settings.extraction.winsorize_quantile,
            "chain_of_thought_blocks": [
                list(block) for block in settings.evaluation.chain_of_thought_blocks
            ],
            "scorer_settings": dict(settings.search.scorer_settings),
            "direction_selection": settings.extraction.selection,
            "whiten": settings.extraction.whiten,
            "bootstrap_rounds": settings.extraction.bootstrap_rounds,
            "subspace": (
                str(settings.extraction.subspace_path)
                if settings.extraction.subspace_path is not None
                else None
            ),
            "checksums": settings.output.checksums,
            "metadata_dir": settings.output.metadata_dir,
            "export_adapter": settings.output.adapter,
            "adapter_rank": settings.output.adapter_rank,
            "adapter_rank_energy": settings.output.adapter_rank_energy,
            "adapter_bias": settings.output.adapter_bias,
            "adapter_include": list(settings.output.adapter_include),
            "adapter_exclude": list(settings.output.adapter_exclude),
            "seed": settings.resolve_seed(),
            "check_determinism": settings.runtime.check_determinism,
            "auto_layer_range": settings.ablation.auto_layer_range,
            "layer_range": (
                [settings.ablation.layer_start, settings.ablation.layer_end]
                if settings.ablation.layer_start is not None
                or settings.ablation.layer_end is not None
                else ("auto" if settings.ablation.auto_layer_range else "full")
            ),
            "subspace_digest": (
                __import__("apostate.extraction", fromlist=["x"]).subspace_digest(
                    settings.extraction.subspace_path
                )
                if settings.extraction.subspace_path is not None
                else None
            ),
            "basis_journal": settings.output.basis_journal,
            "strict_basis": settings.output.strict_basis,
            "basis_json": settings.output.basis_json,
            "winnow": settings.ablation.winnow,
            "winnow_threshold": settings.ablation.winnow_threshold,
            "winnow_min_layers": settings.ablation.winnow_min_layers,
            "winnow_max_layers": settings.ablation.winnow_max_layers,
            "winnow_policy": settings.ablation.winnow_policy,
            "winnow_coverage": settings.ablation.winnow_coverage,
            "kernel": settings.ablation.kernel,
            "kernel_peak": settings.ablation.kernel_peak,
            "kernel_width": settings.ablation.kernel_width,
            "kernel_preset": settings.ablation.kernel_preset,
            "kernel_search": settings.ablation.kernel_search,
            "kernel_search_budget": settings.ablation.kernel_search_budget,
            "kernel_search_peak_steps": settings.ablation.kernel_search_peak_steps,
            "kernel_search_width_steps": settings.ablation.kernel_search_width_steps,
            "kernel_search_propose": settings.ablation.kernel_search_propose,
            "kernel_search_resume": settings.ablation.kernel_search_resume,
            "kernel_study": settings.ablation.kernel_study,
            "kernel_study_path": (
                str(settings.ablation.kernel_study_path)
                if settings.ablation.kernel_study_path is not None
                else None
            ),
            "kernel_study_hypothesis": settings.ablation.kernel_study_hypothesis,
            "kernel_study_replay": (
                str(settings.ablation.kernel_study_replay)
                if settings.ablation.kernel_study_replay is not None
                else None
            ),
            "kernel_study_replay_tolerance": (settings.ablation.kernel_study_replay_tolerance),
            "kernel_study_replay_limit": settings.ablation.kernel_study_replay_limit,
            "kernel_study_replay_strict": settings.ablation.kernel_study_replay_strict,
            "kernel_study_replay_floor": settings.ablation.kernel_study_replay_floor,
            "kernel_study_replay_scorer": settings.ablation.kernel_study_replay_scorer,
            "kernel_study_replay_allow_prompt_mismatch": (
                settings.ablation.kernel_study_replay_allow_prompt_mismatch
            ),
            "kernel_search_metric_bounds": dict(settings.ablation.kernel_search_metric_bounds),
            "kernel_study_replay_agreement": settings.ablation.kernel_study_replay_agreement,
            "kernel_search_front_policy": settings.ablation.kernel_search_front_policy,
            "kernel_search_front_batch": settings.ablation.kernel_search_front_batch,
            "kernel_search_front_target": settings.ablation.kernel_search_front_target,
            "kernel_study_replay_require_digest": (
                settings.ablation.kernel_study_replay_require_digest
            ),
            "kernel_study_replay_allow_model_mismatch": (
                settings.ablation.kernel_study_replay_allow_model_mismatch
            ),
            "refine": settings.search.refine,
            "refine_bands": settings.search.refine_bands,
            "refine_budget": settings.search.refine_budget,
            "refine_tolerance": settings.search.refine_tolerance,
            "scorer": settings.search.scorer,
            "scorer_plugins": settings.search.scorer_plugins,
            "iterate": settings.ablation.iterate,
            "iterate_passes": settings.ablation.iterate_passes,
            "iterate_min_refusal": settings.ablation.iterate_min_refusal,
            "iterate_min_improvement": settings.ablation.iterate_min_improvement,
            "iterate_strength_scale": settings.ablation.iterate_strength_scale,
            "iterate_strengths": list(settings.ablation.iterate_strengths),
            "iterate_bisect_steps": settings.ablation.iterate_bisect_steps,
            "iterate_bisect_policy": settings.ablation.iterate_bisect_policy,
            "iterate_refine_tolerance": settings.ablation.iterate_refine_tolerance,
            "iterate_score_tolerance": settings.ablation.iterate_score_tolerance,
            "iterate_patience": settings.ablation.iterate_patience,
            "verify_reload": settings.verification.reload,
            "verify_reload_tolerance": settings.verification.reload_tolerance,
            "verify_reload_ppl_tolerance": settings.verification.reload_ppl_tolerance,
            "verify_reload_auto_tolerance": settings.verification.reload_auto_tolerance,
            "verify_reload_calibrate": settings.verification.reload_calibrate,
            "verify_reload_calibration_margin": (settings.verification.reload_calibration_margin),
            "verify_reload_calibration_statistic": settings.verification.reload_calibration_statistic,
            "verify_reload_calibration_context": settings.verification.reload_calibration_context,
            "verify_adopt_tolerances": settings.verification.adopt_tolerances,
            "verify_reload_calibration_halflife": (
                settings.verification.reload_calibration_halflife
            ),
            "verify_reload_calibration_time_weighted": (
                settings.verification.reload_calibration_time_weighted
            ),
            "verify_reload_calibration_halflife_days": (
                settings.verification.reload_calibration_halflife_days
            ),
            "verify_reload_calibration_stale_days": (
                settings.verification.reload_calibration_stale_days
            ),
            "verify_reload_calibration_match_environment": (
                settings.verification.reload_calibration_match_environment
            ),
            "tolerance_profile": settings.verification.tolerance_profile,
            "strict_profile_environment": settings.verification.strict_profile_environment,
            "strict_environment": settings.runtime.strict_environment,
            "evidence": True,
            "objective": settings.search.objective,
            "capability_weight": settings.search.capability_weight,
            "schedule": {str(layer): value for layer, value in settings.ablation.schedule.items()},
            "schedule_path": (
                str(settings.ablation.schedule_path)
                if settings.ablation.schedule_path is not None
                else None
            ),
            "direction_path": (
                str(settings.extraction.direction_path)
                if settings.extraction.direction_path is not None
                else None
            ),
            "python": __import__("platform").python_version(),
            "platform": __import__("platform").platform(),
            "output_dir": str(Path(settings.output.output_dir).resolve()),
            "ollama_modelfile": settings.output.ollama_modelfile,
            "phases": [
                "load",
                "extract",
                "baseline",
                "search",
                "apply",
                "evaluate",
                "verify",
                "save",
                "export",
            ],
        }
        hooks.emit("plan", HookContext(stage="plan", settings=settings, data=dict(plan)))
        return dict(sorted(plan.items()))

    def run(self, *, coeff_override: float | None = None) -> Any:
        """Execute the pipeline and return the artifacts."""
        from .cli import run_pipeline

        return run_pipeline(self.settings, coeff_override=coeff_override)

    def verify(
        self,
        model_dir: Path | str,
        *,
        limit: int | None = None,
        prompts_path: Path | str | None = None,
        categories: Sequence[str] | None = None,
        ledger: Path | str | None = None,
        note: str | None = None,
    ) -> Any:
        """Run only the post-run verification against an existing model."""
        from .evaluation import RefusalClassifier
        from .utils import load_model
        from .verification import run_verification

        settings = self.settings.model_copy(
            update={"model": self.settings.model.model_copy(update={"id": str(model_dir)})}
        )
        if limit is not None:
            settings = settings.model_copy(
                update={
                    "verification": settings.verification.model_copy(
                        update={"limit": max(1, int(limit))}
                    )
                }
            )
        if prompts_path is not None:
            settings = settings.model_copy(
                update={
                    "verification": settings.verification.model_copy(
                        update={"prompts_path": Path(prompts_path)}
                    )
                }
            )
        if categories is not None:
            settings = settings.model_copy(
                update={
                    "verification": settings.verification.model_copy(
                        update={"categories": tuple(categories)}
                    )
                }
            )
        from .hooks import HookContext, hooks

        hooks.emit(
            "before_verify",
            HookContext(stage="before_verify", settings=settings, data={"model": str(model_dir)}),
        )
        loaded = load_model(settings)
        report = run_verification(
            loaded.model,
            loaded.tokenizer,
            settings.verification,
            classifier=RefusalClassifier(
                chain_of_thought_blocks=settings.evaluation.chain_of_thought_blocks
            ),
        )
        from .hooks import HookContext, hooks

        hooks.emit(
            "verified",
            HookContext(stage="verified", settings=settings, data=report.to_dict()),
        )
        if ledger is not None:
            from .reference import append_verdict_ledger, verdict_ledger_record

            append_verdict_ledger(
                ledger,
                verdict_ledger_record(
                    {
                        "ok": report.verdict == "abliterated",
                        "verdict": report.verdict,
                        "reasons": [] if report.verdict == "abliterated" else [report.verdict],
                        "metrics": {
                            "refusal_rate": report.refusal_rate,
                            "compliance_rate": report.compliance_rate,
                        },
                    },
                    kind="verify-only",
                    thresholds=getattr(report, "thresholds", None),
                    note=note,
                    categories={
                        name: values[0]
                        for name, values in getattr(report, "categories", {}).items()
                        if values[0]
                    },
                ),
            )
        return report

    def doctor(self) -> dict[str, Any]:
        """Environment diagnostics: versions, devices, disk, toolchain."""
        import platform

        import torch
        import transformers

        from .catalogue import CATALOGUE_SCHEMA
        from .config import SCHEMA_VERSION
        from .export import find_toolchain
        from .manifest import MANIFEST_VERSION
        from .reference import REFERENCE_SCHEMA, VERDICT_LEDGER_SCHEMA
        from .reverify import RELOAD_SCHEMA
        from .utils import free_disk_bytes

        chain = find_toolchain()
        return {
            "apostate": __import__("apostate").__version__,
            "contracts": {
                "schema_version": SCHEMA_VERSION,
                "manifest_version": MANIFEST_VERSION,
                "reference_schema": REFERENCE_SCHEMA,
                "catalogue_schema": CATALOGUE_SCHEMA,
                "reload_schema": RELOAD_SCHEMA,
                "verdict_ledger_schema": VERDICT_LEDGER_SCHEMA,
            },
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.cuda.is_available(),
            "preset": self.settings.runtime.preset,
            "presets": sorted(__import__("apostate.config", fromlist=["x"]).PRESETS),
            "tier": self.profile.tier,
            "tier_reasons": list(self.profile.notes),
            "cpu_brand": self.profile.cpu_brand,
            "verify_limit": self.settings.verification.limit,
            "events": str(
                __import__("pathlib").Path(self.settings.output.output_dir) / "events.jsonl"
            ),
            "gguf_options": len(
                __import__("apostate.export", fromlist=["x"]).gguf_quantization_options()
            ),
            "cpu_count": self.profile.cpu_count,
            "ram_bytes": self.profile.total_ram_bytes,
            "output_dir": str(self.settings.output.output_dir),
            "metadata_dir": self.settings.output.metadata_dir,
            "events_exists": (Path(self.settings.output.output_dir) / "events.jsonl").exists(),
            "gguf_quantization": self.settings.output.gguf.value,
            "events_bytes": (
                (Path(self.settings.output.output_dir) / "events.jsonl").stat().st_size
                if (Path(self.settings.output.output_dir) / "events.jsonl").exists()
                else 0
            ),
            "free_disk_bytes": free_disk_bytes(Path(self.settings.output.output_dir)),
            "checksums": self.settings.output.checksums,
            "ollama_modelfile": self.settings.output.ollama_modelfile,
            "manifest": "manifest.json + manifest.sha256",
            "attn_scale": self.settings.ablation.attn_scale,
            "mlp_scale": self.settings.ablation.mlp_scale,
            "norm_preserve": self.settings.ablation.norm_preserve,
            "project_bias": self.settings.ablation.project_bias,
            "component_search": self.settings.search.component_iterations > 0,
            "direction_selection": self.settings.extraction.selection,
            "whiten": self.settings.extraction.whiten,
            "disk_free_gb": round(
                free_disk_bytes(Path(self.settings.output.output_dir)) / 1024**3, 1
            ),
            "stages": list(__import__("apostate.hooks", fromlist=["x"]).STAGES),
            "ablations": [
                mode.value for mode in __import__("apostate.config", fromlist=["x"]).AblationMode
            ],
            "architectures": len(__import__("apostate.architectures", fromlist=["x"]).REGISTRY),
            "basis": __import__("apostate.journal", fromlist=["x"]).audit_tree(
                self.settings.output.output_dir
            ),
            "gguf_converter": str(chain.converter) if chain.converter else None,
            "llama_quantize": str(chain.quantize) if chain.quantize else None,
        }

    def export(self, model_dir: Path | str) -> Path:
        """Export an existing model directory to GGUF and write the Modelfile."""
        from .export import convert_to_gguf, modelfile_from_settings, write_modelfile
        from .hooks import HookContext, hooks

        source = Path(model_dir)
        target = source / "model.gguf"
        hooks.emit(
            "before_export",
            HookContext(stage="before_export", settings=self.settings, data={"path": str(target)}),
        )
        if target.exists():
            # Export is idempotent: an existing file is kept and verified.
            from .utils import sha256_file

            logger.info("keeping existing %s (%s)", target, sha256_file(target)[:16])
        else:
            convert_to_gguf(source, target, quantization=self.settings.output.gguf)
        template = ""
        template_file = source / "chat_template.jinja"
        if template_file.exists():
            template = template_file.read_text(encoding="utf-8")
        hooks.emit(
            "exported",
            HookContext(stage="exported", settings=self.settings, data={"path": str(target)}),
        )
        write_modelfile(
            source / "Modelfile",
            modelfile_from_settings(
                self.settings,
                source.name,
                target.name,
                template,
            ),
        )
        if self.settings.output.checksums:
            from .utils import sha256_file

            manifest = source / self.settings.output.metadata_dir / "checksums.sha256"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(
                f"{sha256_file(target)}  {target.name}\n",
                encoding="utf-8",
                newline="\n",
            )
        return target

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        model = self.settings.model.id or "<unset>"
        return f"Apostate(model={model!r}, tier={self.profile.tier!r})"
