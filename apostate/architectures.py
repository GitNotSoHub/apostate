"""Architecture registry: where the residual stream lives.

Apostate removes refusal directions by projecting the matrices that *write into*
the residual stream. It never needs to know what a model is called, only which
module list holds the blocks and which child modules perform the two writes:
the attention output projection and the MLP down projection.

Discovery used to be a fixed list of guessed paths followed by a structural
fallback. That works, but it makes every new architecture a debugging session
and it gives the same answer whether the layout was known or merely lucky. The
registry turns the knowledge into data: one entry per family, keyed by the
``model_type`` field in ``config.json``, with the block paths and component
chains that family actually uses. Discovery asks the registry first and falls
back to the structural scan only for models it has never seen.

The registry is descriptive, not aspirational. ``evidence`` says how an entry
was established:

``"verified"``
    Exercised by the test suite against a real checkpoint of that family.
``"layout"``
    Derived from the family's published ``config.json`` / modelling source.
    The block path and component names are those the architecture defines;
    the entry has not been exercised end to end on this machine.

Nothing here claims a benchmark result. It claims where the weights are.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from torch import nn

__all__ = [
    "COMPONENT_CHAINS",
    "EXPERT_CHAINS",
    "EXPERT_CONTAINERS",
    "SHARED_EXPERT_PATHS",
    "Architecture",
    "architecture_for",
    "detect_architecture",
    "list_architectures",
    "merged_components",
    "merged_expert_containers",
    "merged_expert_paths",
]

#: Attribute chains that terminate at a residual-stream write, most common first.
#: The union covers Llama/Qwen/Mistral (``o_proj``/``down_proj``), GPT-2 and
#: GPT-NeoX (``c_proj``), Falcon (``dense``/``dense_h_to_4h`` output), MPT
#: (``out_proj``), and the mixer-based hybrid families (``mixer.out_proj``).
COMPONENT_CHAINS: dict[str, tuple[str, ...]] = {
    "attn.o_proj": (
        "self_attn.o_proj",
        "attn.o_proj",
        "attention.out_proj",
        "self_attn.out_proj",
        "attention.wo",
        "linear_attn.out_proj",
        "attn.c_proj",
        "conv.out_proj",
        "attention.dense",
        "mixer.out_proj",
        "attn.out_proj",
        "self_attention.out_proj",
    ),
    "mlp.down_proj": (
        "mlp.down_proj",
        "mlp.c_proj",
        "feed_forward.w2",
        "mlp.fc2",
        "ffn.down_proj",
        "mlp.output_linear",
        "feed_forward.out_proj",
        "feed_forward.down_proj",
        "mlp.fc_out",
    ),
}

#: Containers that hold per-expert MLPs in the MoE families.
EXPERT_CONTAINERS: tuple[str, ...] = (
    "mlp.experts",
    "block_sparse_moe.experts",
    "feed_forward.experts",
    "moe.experts",
    "ffn.experts",
    "transformer.experts",
)

#: The residual write inside one expert. Routers are deliberately absent:
#: projecting a router changes which experts fire, which is a different edit.
EXPERT_CHAINS: tuple[str, ...] = (
    "down_proj",
    "w2",
    "output_linear",
    "c_proj",
    "fc2",
)

#: Always-on experts that write into the residual stream alongside the routed ones.
SHARED_EXPERT_PATHS: tuple[str, ...] = (
    "mlp.shared_expert.down_proj",
    "mlp.shared_experts.down_proj",
    "mlp.shared_mlp.output_linear",
)

#: Block paths shared by the Llama-family layouts, including multimodal wrappers
#: that nest the text decoder under ``model.language_model``.
_LLAMA_BLOCKS: tuple[str, ...] = (
    "model.layers",
    "model.model.layers",
    "model.language_model.layers",
    "language_model.model.layers",
    "model.text_model.layers",
    "backbone.layers",
)

_GPT2_BLOCKS: tuple[str, ...] = (
    "transformer.h",
    "model.transformer.h",
    "gpt2.transformer.h",
)

_NEOX_BLOCKS: tuple[str, ...] = ("gpt_neox.layers", "model.gpt_neox.layers")

_OPT_BLOCKS: tuple[str, ...] = ("model.decoder.layers", "decoder.layers")

_MPT_BLOCKS: tuple[str, ...] = ("transformer.blocks", "model.transformer.blocks")

_GLM_BLOCKS: tuple[str, ...] = (
    "model.layers",
    "transformer.encoder.layers",
    "transformer.layers",
)

_HYBRID_BLOCKS: tuple[str, ...] = ("model.layers", "backbone.layers", "model.decoder.layers")


@dataclass(frozen=True)
class Architecture:
    """One model family's residual-stream layout."""

    name: str
    model_types: tuple[str, ...]
    block_paths: tuple[str, ...]
    components: dict[str, tuple[str, ...]] | None = None
    expert_containers: tuple[str, ...] = ()
    expert_chains: tuple[str, ...] = ()
    shared_expert_paths: tuple[str, ...] = ()
    evidence: str = "layout"
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("architecture name must not be empty")
        if not self.model_types:
            raise ValueError(f"{self.name} must name at least one model_type")
        if not self.block_paths:
            raise ValueError(f"{self.name} must name at least one block path")

    @property
    def is_moe(self) -> bool:
        return bool(self.expert_containers)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model_types": list(self.model_types),
            "block_paths": list(self.block_paths),
            "components": {
                component: list(chains) for component, chains in merged_components(self).items()
            },
            "expert_containers": list(merged_expert_containers(self)),
            "moe": self.is_moe,
            "evidence": self.evidence,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

REGISTRY: tuple[Architecture, ...] = (
    Architecture(
        name="llama",
        model_types=(
            "llama",
            "mistral",
            "mistral3",
            "qwen2",
            "qwen3",
            "yi",
            "internlm2",
            "internlm3",
            "granite",
            "nemotron",
            "olmo",
            "olmo2",
            "olmo3",
            "stablelm",
            "exaone",
            "exaone4",
            "phi3",
            "phi4",
            "gemma",
            "gemma2",
            "gemma3_text",
            "cohere",
            "cohere2",
            "command_r",
            "deepseek_v2",
            "deepseek_v3",
            "glm4",
            "seed_oss",
        ),
        block_paths=(*_LLAMA_BLOCKS, "transformer.h"),
        evidence="verified",
        notes=(
            "The dominant post-2024 layout. Qwen/Mistral/Llama use o_proj + down_proj; "
            "GPT-NeoX-style c_proj variants are covered by the shared chains."
        ),
    ),
    Architecture(
        name="gpt2",
        model_types=("gpt2", "gpt_neo", "gptj", "gpt_bigcode", "codegen"),
        block_paths=_GPT2_BLOCKS,
        evidence="verified",
        notes="Conv1D stores (in, out); the engine transposes before projecting.",
    ),
    Architecture(
        name="gpt_neox",
        model_types=("gpt_neox", "pythia"),
        block_paths=_NEOX_BLOCKS,
        evidence="verified",
        notes="Parallel attention/MLP; both writes land in the same residual stream.",
    ),
    Architecture(
        name="falcon",
        model_types=("falcon",),
        block_paths=("transformer.h", "model.transformer.h"),
        evidence="layout",
        notes="Falcon uses attention.dense and mlp.dense_h_to_4h + dense_4h_to_h.",
    ),
    Architecture(
        name="mpt",
        model_types=("mpt",),
        block_paths=_MPT_BLOCKS,
        evidence="layout",
        notes="MPT blocks expose attn.out_proj and ffn.down_proj.",
    ),
    Architecture(
        name="opt",
        model_types=("opt",),
        block_paths=_OPT_BLOCKS,
        evidence="layout",
        notes="OPT decoder layers use self_attn.out_proj and fc2.",
    ),
    Architecture(
        name="bloom",
        model_types=("bloom",),
        block_paths=("transformer.h", "model.transformer.h"),
        evidence="layout",
        notes="Bloom is GPT-2-shaped with a different config and tokenizer.",
    ),
    Architecture(
        name="moe",
        model_types=(
            "mixtral",
            "qwen2_moe",
            "qwen3_moe",
            "dbrx",
            "granitemoe",
            "granitemoehybrid",
            "deepseek_v2_moe",
        ),
        block_paths=(*_LLAMA_BLOCKS, "transformer.blocks"),
        expert_containers=EXPERT_CONTAINERS,
        expert_chains=EXPERT_CHAINS,
        shared_expert_paths=SHARED_EXPERT_PATHS,
        evidence="layout",
        notes=(
            "Every expert's down projection is a residual write; the router is not. "
            "Shared experts are projected once per block, not once per token."
        ),
    ),
    Architecture(
        name="hybrid",
        model_types=("jamba", "zamba", "zamba2", "mamba", "mamba2", "falcon_mamba"),
        block_paths=_HYBRID_BLOCKS,
        components={
            "attn.o_proj": COMPONENT_CHAINS["attn.o_proj"],
            "mlp.down_proj": COMPONENT_CHAINS["mlp.down_proj"],
        },
        evidence="layout",
        notes=(
            "Mamba/SSM mixers write through mixer.out_proj; attention and MLP blocks "
            "keep their usual projections."
        ),
    ),
    Architecture(
        name="glm",
        model_types=("glm", "chatglm", "glm4v_text"),
        block_paths=_GLM_BLOCKS,
        evidence="layout",
        notes="Legacy ChatGLM nests the encoder under transformer.encoder.layers.",
    ),
)


def architecture_for(model_type: str | None) -> Architecture | None:
    """Look up a family by the ``model_type`` string from ``config.json``."""
    if not model_type:
        return None
    key = str(model_type).strip().lower().replace("-", "_")
    for entry in REGISTRY:
        if key in entry.model_types:
            return entry
    return None


def detect_architecture(model: nn.Module) -> Architecture:
    """Resolve the family of a loaded model.

    The config's ``model_type`` is authoritative. When it is missing or unknown,
    the class name is tried as a last resort; ``unknown`` keeps the structural
    fallback reachable rather than refusing to run on a model that would have
    worked anyway.
    """
    config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", None) if config is not None else None
    entry = architecture_for(model_type)
    if entry is not None:
        return entry

    class_name = type(model).__name__.lower().replace("forcausallm", "")
    entry = architecture_for(class_name)
    if entry is not None:
        return entry

    return Architecture(
        name="unknown",
        model_types=(str(model_type or class_name or "unknown"),),
        block_paths=_LLAMA_BLOCKS + _GPT2_BLOCKS + _NEOX_BLOCKS + _OPT_BLOCKS + _MPT_BLOCKS,
        evidence="fallback",
        notes="Not in the registry; resolved by structural scan.",
    )


def merged_components(architecture: Architecture) -> dict[str, tuple[str, ...]]:
    """Component chains for a family, defaults first, family-specific extras kept."""
    merged: dict[str, tuple[str, ...]] = {
        component: tuple(chains) for component, chains in COMPONENT_CHAINS.items()
    }
    if architecture.components:
        for component, chains in architecture.components.items():
            existing = merged.get(component, ())
            merged[component] = tuple(dict.fromkeys((*chains, *existing)))
    return merged


def merged_expert_containers(architecture: Architecture) -> tuple[str, ...]:
    return tuple(dict.fromkeys((*architecture.expert_containers, *EXPERT_CONTAINERS)))


def merged_expert_paths(architecture: Architecture) -> tuple[str, ...]:
    """Chain names tried inside one expert, plus the shared-expert locations."""
    chains = architecture.expert_chains or EXPERT_CHAINS
    return tuple(dict.fromkeys((*chains, *SHARED_EXPERT_PATHS)))


def list_architectures() -> list[dict[str, Any]]:
    """Registry as plain rows, sorted by name, for the CLI and diagnostics."""
    return [entry.to_dict() for entry in sorted(REGISTRY, key=lambda item: item.name)]
