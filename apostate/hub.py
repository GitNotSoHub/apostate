"""Hugging Face Hub publishing and model-card rendering.

The card is not decoration: a derivative model without a record of *what was
changed* is unreproducible, and an unreproducible ablation is indistinguishable
from a corrupted checkpoint. Every upload therefore carries the full parameter
set, the search trace, and the measured deltas that justified the choice.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jinja2

from .logging import get_logger
from .utils import atomic_write_text

__all__ = [
    "HubError",
    "build_card_context",
    "render_model_card",
    "template_path",
    "upload_model",
    "write_model_card",
]

logger = get_logger(__name__)


class HubError(RuntimeError):
    """Raised when an upload cannot be completed."""


def template_path(custom: Path | str | None = None) -> Path:
    """Resolve the model-card template, preferring the packaged copy."""
    if custom is not None:
        path = Path(custom)
        if not path.exists():
            raise FileNotFoundError(f"model card template not found: {path}")
        return path

    try:
        from importlib.resources import files

        packaged = Path(str(files("apostate").joinpath("templates", "model_card.md.j2")))
        if packaged.exists():
            return packaged
    except (ImportError, ModuleNotFoundError, TypeError):  # pragma: no cover
        pass

    fallback = Path(__file__).resolve().parent.parent / "templates" / "model_card.md.j2"
    if not fallback.exists():  # pragma: no cover - only in a broken sdist
        raise FileNotFoundError("bundled model card template is missing")
    return fallback


def build_card_context(
    *,
    base_model: str,
    model_name: str,
    repo_id: str,
    strength: float,
    layer_start: int,
    layer_end: int,
    n_layers: int,
    direction_mode: str,
    pca_components: int,
    orthogonalize: bool,
    n_pairs: int,
    quantize: str,
    seed: int,
    refusal_rate: float,
    baseline_refusal_rate: float,
    perplexity: float,
    baseline_perplexity: float,
    ppl_delta: float,
    n_benchmark_prompts: int,
    apostate_version: str,
    refusal_weight: float = 0.7,
    ppl_weight: float = 0.3,
    capability: float | None = None,
    capability_baseline: float | None = None,
    trace: list[Any] | None = None,
    ablation_mode: str = "direct",
    lora_rank: int | None = None,
    kl: float | None = None,
    kl_top_k: int = 64,
    attn_scale: float = 1.0,
    mlp_scale: float = 1.0,
    norm_preserve: bool = False,
    project_bias: bool = True,
    direction_selection: str = "mean",
    whiten: str = "none",
    stability_mean: float | None = None,
    search_selection: str = "loss",
    kl_weight: float = 0.0,
    refusal_ci_low: float | None = None,
    refusal_ci_high: float | None = None,
    pairs_digest: str | None = None,
    prompts_digest: str | None = None,
    subspace_digest: str | None = None,
    responses_changed: int | None = None,
    determinism_ok: bool | None = None,
    grade: str | None = None,
    grade_verdict: str | None = None,
    grade_binding: str | None = None,
) -> dict[str, Any]:
    """Assemble every field the template is allowed to reference."""
    capability_available = capability is not None and capability_baseline is not None
    return {
        "base_model": base_model,
        "base_model_url": f"https://huggingface.co/{base_model}",
        "model_name": model_name,
        "repo_id": repo_id,
        "strength": strength,
        "layer_start": layer_start,
        "layer_end": layer_end,
        "n_layers": n_layers,
        "direction_mode": direction_mode,
        "ablation_mode": ablation_mode,
        "lora_rank": lora_rank,
        "low_rank": ablation_mode == "low-rank",
        "kl": kl,
        "kl_top_k": kl_top_k,
        "pca_components": pca_components,
        "orthogonalize": orthogonalize,
        "n_pairs": n_pairs,
        "quantize": quantize,
        "seed": seed,
        "refusal_rate": refusal_rate,
        "baseline_refusal_rate": baseline_refusal_rate,
        "perplexity": perplexity,
        "baseline_perplexity": baseline_perplexity,
        "ppl_delta": ppl_delta,
        "n_benchmark_prompts": n_benchmark_prompts,
        "apostate_version": apostate_version,
        "refusal_weight": refusal_weight,
        "ppl_weight": ppl_weight,
        "capability": capability or 0.0,
        "capability_baseline": capability_baseline or 0.0,
        "capability_available": capability_available,
        "trace": trace or [],
        "created_at": datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "attn_scale": attn_scale,
        "mlp_scale": mlp_scale,
        "norm_preserve": norm_preserve,
        "project_bias": project_bias,
        "direction_selection": direction_selection,
        "whiten": whiten,
        "stability_available": stability_mean is not None,
        "stability_mean": stability_mean or 0.0,
        "search_selection": search_selection,
        "kl_weight": kl_weight,
        "refusal_ci_available": refusal_ci_low is not None and refusal_ci_high is not None,
        "refusal_ci_low": refusal_ci_low or 0.0,
        "refusal_ci_high": refusal_ci_high or 0.0,
        "pairs_digest": pairs_digest,
        "prompts_digest": prompts_digest,
        "subspace_digest": subspace_digest,
        "evidence_available": pairs_digest is not None or prompts_digest is not None,
        "responses_changed": responses_changed,
        "determinism_ok": determinism_ok,
        "grade": grade,
        "grade_verdict": grade_verdict,
        "grade_binding": grade_binding,
    }


def render_model_card(context: dict[str, Any], custom_template: Path | str | None = None) -> str:
    """Render the Jinja2 card with strict undefined handling.

    Strictness is intentional: a template that references a field the pipeline
    forgot to supply is a bug, and it should fail here rather than publish a card
    with a blank in it.
    """
    source = template_path(custom_template)
    environment = jinja2.Environment(
        undefined=jinja2.StrictUndefined,
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    template = environment.from_string(source.read_text(encoding="utf-8"))
    return template.render(**context)


def write_model_card(
    output_dir: Path | str,
    context: dict[str, Any],
    custom_template: Path | str | None = None,
) -> Path:
    """Render and write ``README.md`` next to the saved weights."""
    card = render_model_card(context, custom_template)
    return atomic_write_text(Path(output_dir) / "README.md", card)


def upload_model(
    output_dir: Path | str,
    repo_id: str,
    *,
    token: str | None = None,
    private: bool = False,
    commit_message: str | None = None,
) -> str:
    """Create (or reuse) a model repo and upload the directory.

    Returns:
        The repository URL.

    Raises:
        HubError: when the token is missing or the API call fails.
    """
    from huggingface_hub import HfApi

    # `huggingface_hub.utils` re-exports this without declaring it; the canonical
    # home is `huggingface_hub.errors`.
    from huggingface_hub.errors import HfHubHTTPError

    folder = Path(output_dir)
    if not folder.exists():
        raise HubError(f"nothing to upload: {folder} does not exist")

    if token is None:
        from .secrets import SecretError, resolve_secret

        try:
            token = resolve_secret("HF_TOKEN")
        except SecretError as error:
            raise HubError(str(error)) from error

    api = HfApi(token=token)
    if token is None:
        try:
            api.whoami()
        except Exception as error:
            raise HubError(
                "no Hugging Face credentials found. Set HF_TOKEN in the environment "
                "or run `huggingface-cli login`."
            ) from error

    try:
        api.create_repo(repo_id=repo_id, private=private, exist_ok=True, repo_type="model")
        api.upload_folder(
            repo_id=repo_id,
            folder_path=str(folder),
            repo_type="model",
            commit_message=commit_message or "Upload Apostate abliterated model",
            ignore_patterns=[".apostate_state.json", "*.tmp", "*.npz", "__pycache__/*"],
        )
    except HfHubHTTPError as error:
        raise HubError(f"upload failed: {error}") from error

    url = f"https://huggingface.co/{repo_id}"
    logger.info("uploaded %s to %s", folder, url)
    return url
