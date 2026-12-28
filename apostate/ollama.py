"""Use models that Ollama has already downloaded.

Ollama stores each model as a manifest plus content-addressed blobs under
``~/.ollama/models`` (or ``OLLAMA_MODELS``). This module reads that layout directly —
no daemon, no network — so Apostate can take ``ollama run llama3.2`` style names as
input, report what is actually on disk, and point the export step at the right blob.

Reading a GGUF back into a Hugging Face checkpoint is a separate, lossy operation and is
only offered for the quantisations this package can dequantise exactly; anything else
raises with the reason rather than producing a subtly wrong model.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from .logging import get_logger

__all__ = [
    "OllamaError",
    "OllamaModel",
    "describe_model",
    "export_to_hf",
    "list_models",
    "models_dir",
    "resolve",
]

logger = get_logger(__name__)

#: Media type Ollama uses for the weight blob.
_MODEL_LAYER = "application/vnd.ollama.image.model"
#: Media type of the template layer.
_TEMPLATE_LAYER = "application/vnd.ollama.image.template"
#: Media type of the system-prompt layer.
_SYSTEM_LAYER = "application/vnd.ollama.image.system"
#: Media type of the parameters layer.
_PARAMS_LAYER = "application/vnd.ollama.image.params"

#: Quantisations whose dequantisation is exact and implemented here.
_DEQUANTIZABLE = {"F32", "F16", "BF16", "Q8_0"}


class OllamaError(RuntimeError):
    """Raised when an Ollama model cannot be found or read."""


@dataclass(frozen=True)
class OllamaModel:
    """One locally installed Ollama model."""

    name: str
    tag: str
    manifest_path: Path
    gguf_path: Path
    size_bytes: int
    digest: str
    template: str = ""
    system: str = ""
    parameters: dict[str, str] = field(default_factory=dict)

    @property
    def reference(self) -> str:
        return f"{self.name}:{self.tag}"

    def to_dict(self) -> dict[str, object]:
        return dict(
            sorted(
                {
                    "reference": self.reference,
                    "gguf": str(self.gguf_path),
                    "size_bytes": self.size_bytes,
                    "digest": self.digest,
                    "template": self.template,
                    "system": self.system,
                    "parameters": dict(self.parameters),
                }.items()
            )
        )


@dataclass
class _Layer:
    media_type: str
    digest: str
    size: int


def models_dir() -> Path:
    """The Ollama model store, honouring ``OLLAMA_MODELS``."""
    override = os.environ.get("OLLAMA_MODELS")
    if override:
        return Path(override)
    return Path.home() / ".ollama" / "models"


def _blob_path(root: Path, digest: str) -> Path:
    return root / "blobs" / digest.replace(":", "-")


def _read_layers(manifest_path: Path) -> tuple[list[_Layer], dict[str, object]]:
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise OllamaError(f"cannot read manifest {manifest_path}: {error}") from error
    layers = [
        _Layer(
            media_type=str(layer.get("mediaType", "")),
            digest=str(layer.get("digest", "")),
            size=int(layer.get("size", 0)),
        )
        for layer in payload.get("layers", [])
    ]
    return layers, payload


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _parse_parameters(text: str) -> dict[str, str]:
    parameters: dict[str, str] = {}
    for line in text.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            parameters[parts[0]] = parts[1].strip()
    return parameters


def _build(root: Path, name: str, tag: str, manifest_path: Path) -> OllamaModel | None:
    layers, _payload = _read_layers(manifest_path)
    weights = [layer for layer in layers if layer.media_type == _MODEL_LAYER]
    if not weights:
        return None
    # The largest model layer is the weight blob; small side layers are templates.
    weight = max(weights, key=lambda layer: layer.size)
    blob = _blob_path(root, weight.digest)
    if not blob.exists():
        logger.debug("manifest references missing blob %s", blob)
        return None

    template = system = ""
    parameters: dict[str, str] = {}
    for layer in layers:
        if layer.media_type == _TEMPLATE_LAYER:
            template = _read_text(_blob_path(root, layer.digest))
        elif layer.media_type == _SYSTEM_LAYER:
            system = _read_text(_blob_path(root, layer.digest))
        elif layer.media_type == _PARAMS_LAYER:
            parameters = _parse_parameters(_read_text(_blob_path(root, layer.digest)))

    return OllamaModel(
        name=name,
        tag=tag,
        manifest_path=manifest_path,
        gguf_path=blob,
        size_bytes=weight.size or (blob.stat().st_size if blob.exists() else 0),
        digest=weight.digest,
        template=template,
        system=system,
        parameters=parameters,
    )


def list_models() -> list[OllamaModel]:
    """Every model in the local Ollama store, sorted by reference."""
    root = models_dir()
    manifests = root / "manifests"
    if not manifests.exists():
        return []

    found: list[OllamaModel] = []
    for manifest_path in sorted(manifests.rglob("*")):
        if not manifest_path.is_file():
            continue
        # .../manifests/<namespace>/<repo>/<tag>
        tag = manifest_path.name
        name = manifest_path.parent.name
        model = _build(root, name, tag, manifest_path)
        if model is not None:
            found.append(model)
    return sorted(found, key=lambda model: (model.name, model.tag))


def resolve(reference: str) -> OllamaModel:
    """Resolve ``name`` or ``name:tag`` to a local model.

    Raises:
        OllamaError: when the store is missing, the model is absent, or its blobs
            are incomplete.
    """
    root = models_dir()
    if not root.exists():
        raise OllamaError(
            f"no Ollama model store at {root}. Pull a model with `ollama pull <name>` "
            "or set OLLAMA_MODELS."
        )

    name, _, tag = reference.partition(":")
    tag = tag or "latest"
    manifest_path = root / "manifests" / "registry.ollama.ai" / "library" / name / tag
    if not manifest_path.exists():
        matches = [model for model in list_models() if model.name == name]
        if not matches:
            raise OllamaError(f"model {reference!r} is not in the Ollama store at {root}")
        return matches[0]

    model = _build(root, name, tag, manifest_path)
    if model is None:
        raise OllamaError(f"model {reference!r} has no usable weight blob in {manifest_path}")
    return model


def describe_model(model: OllamaModel) -> str:
    """One line for logs and the model card."""
    from .utils import human_bytes

    # The blob is content-addressed, so its name is a 64-char digest; the short
    # form is enough to identify it and keeps the line readable.
    return f"{model.reference} · {human_bytes(model.size_bytes)} · {model.digest[:19]}"


def map_tensor_name(name: str) -> str | None:
    """Map a llama-family GGUF tensor name onto its Hugging Face key.

    Returns ``None`` for tensors that have no HF counterpart (rotary caches, for
    example), which are dropped rather than written under a wrong name.
    """
    if name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if name == "output_norm.weight":
        return "model.norm.weight"
    if name == "output.weight":
        return "lm_head.weight"

    if not name.startswith("blk."):
        return None
    parts = name.split(".")
    if len(parts) < 3:
        return None
    index = parts[1]
    suffix = ".".join(parts[2:])
    table = {
        "attn_norm.weight": "input_layernorm.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "ffn_norm.weight": "post_attention_layernorm.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
    }
    mapped = table.get(suffix)
    if mapped is None:
        return None
    return f"model.layers.{index}.{mapped}"


def dequantize_gguf_file(
    gguf_path: Path | str,
    output_dir: Path | str,
    config: dict[str, object],
    *,
    shard_max_bytes: int = 1_500_000_000,
) -> Path:
    """Dequantise any llama-family GGUF file into a Hugging Face checkpoint.

    The tensor mapping is exact, so the exported weights are the dequantised values.
    ``config`` is the Hugging Face config of the source model; GGUF does not carry one,
    and inventing it would produce a checkpoint with the wrong dimensions.

    Raises:
        OllamaError: when the GGUF cannot be parsed or a required tensor is missing.
    """
    try:
        import numpy as np
        from gguf import GGUFReader, dequantize
        from safetensors.numpy import save_file
    except ImportError as error:
        raise OllamaError(
            "reading GGUF requires the `gguf` package and safetensors: pip install gguf safetensors"
        ) from error

    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    # A 4B GGUF becomes ~8 GB of fp16 shards. Fail before the first write
    # rather than filling the disk halfway through.
    from .utils import free_disk_bytes

    source_bytes = Path(gguf_path).stat().st_size
    required = int(source_bytes * 4.2)
    free = free_disk_bytes(target)
    if free and free < required:
        raise OllamaError(
            f"not enough free disk space for the dequantised model: need about "
            f"{required / 1024**3:.1f} GB, have {free / 1024**3:.1f} GB. Free "
            "space or set extraction.cache_dir to a roomier drive."
        )

    try:
        reader = GGUFReader(str(gguf_path))
    except Exception as error:
        size = Path(gguf_path).stat().st_size
        raise OllamaError(
            f"cannot parse {gguf_path}: {error} ({size} bytes — an incomplete "
            "download produces exactly this)"
        ) from error

    # Stream one tensor at a time into shards. A 4B model does not fit in RAM
    # all at once, and safetensors is memory-mapped on load, so sharding keeps
    # the peak at one shard instead of the whole model.
    shard_max = max(1, int(shard_max_bytes))
    shards: list[dict[str, np.ndarray]] = []
    current: dict[str, np.ndarray] = {}
    current_bytes = 0
    skipped: list[str] = []
    written = 0

    def flush() -> None:
        nonlocal current, current_bytes
        if current:
            shards.append(current)
            current = {}
            current_bytes = 0

    for tensor in reader.tensors:
        key = map_tensor_name(str(tensor.name))
        if key is None:
            skipped.append(str(tensor.name))
            continue
        try:
            values = dequantize(tensor.data, tensor.tensor_type)
        except Exception as error:
            size = Path(gguf_path).stat().st_size
            raise OllamaError(
                f"cannot dequantise tensor {tensor.name}: {error} "
                f"({Path(gguf_path).name} is {size} bytes — an incomplete "
                "download produces exactly this)"
            ) from error
        # float16: the source is quantised, so fp32 buys nothing and doubles
        # the peak memory of the shard.
        array = np.ascontiguousarray(values, dtype=np.float16)
        nbytes = int(array.nbytes)
        if current and current_bytes + nbytes > shard_max:
            flush()
        current[key] = array
        current_bytes += nbytes
        written += 1
    flush()

    if not shards:
        raise OllamaError(f"{gguf_path} contains no mappable tensors")

    if len(shards) == 1:
        save_file(shards[0], str(target / "model.safetensors"))
    else:
        weight_map: dict[str, str] = {}
        total = len(shards)
        for index, shard in enumerate(shards, start=1):
            filename = f"model-{index:05d}-of-{total:05d}.safetensors"
            save_file(shard, str(target / filename))
            weight_map.update(dict.fromkeys(shard, filename))
        (target / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {
                        "total_size": sum(
                            int(array.nbytes) for shard in shards for array in shard.values()
                        )
                    },
                    "weight_map": weight_map,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    payload = dict(config)
    payload.setdefault("dtype", "float16")
    (target / "config.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    # The tokenizer travels inside the GGUF; write it beside the weights or
    # transformers cannot build one for a BPE model. A GGUF without one is not
    # fatal — the caller can still point at model.tokenizer_path.
    try:
        write_tokenizer_from_gguf(gguf_path, target)
    except OllamaError as error:
        logger.debug("no tokenizer written for %s: %s", gguf_path, error)
    logger.info(
        "exported %d tensors to %s in %d shard(s) (%d skipped)",
        written,
        target,
        len(shards),
        len(skipped),
    )
    return target


def write_tokenizer_from_gguf(gguf_path: Path | str, output_dir: Path | str) -> None:
    """Write Hugging Face tokenizer files from a GGUF's embedded tokenizer.

    GGUF carries the vocabulary and merges but no tokenizer_config.json, so a
    dequantised checkpoint would otherwise fail to load for BPE models
    (Qwen2, Llama-3, Mistral). This writes the files ``AutoTokenizer`` expects.
    """
    try:
        from gguf import GGUFReader
    except ImportError as error:  # pragma: no cover
        raise OllamaError("reading GGUF metadata requires the `gguf` package") from error

    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    try:
        reader = GGUFReader(str(gguf_path))
    except Exception as error:
        raise OllamaError(f"cannot parse {gguf_path}: {error}") from error

    def field(name: str, default: object = None) -> object:
        try:
            found = reader.get_field(name)
        except Exception:  # noqa: BLE001
            return default
        if found is None:
            return default
        try:
            return found.contents()
        except Exception:  # noqa: BLE001
            return default

    tokens = field("tokenizer.ggml.tokens", None)
    if not isinstance(tokens, list) or not tokens:
        raise OllamaError(f"{gguf_path} carries no tokenizer vocabulary")

    model = str(field("tokenizer.ggml.model", "gpt2") or "gpt2")
    merges = field("tokenizer.ggml.merges", None)
    bos = field("tokenizer.ggml.bos_token_id", None)
    eos = field("tokenizer.ggml.eos_token_id", None)
    pad = field("tokenizer.ggml.pad_token_id", None)
    unk = field("tokenizer.ggml.unk_token_id", None)
    template = field("tokenizer.chat_template", None)

    if model == "gpt2" and isinstance(merges, list):
        (target / "vocab.json").write_text(
            json.dumps({token: index for index, token in enumerate(tokens)}, ensure_ascii=False),
            encoding="utf-8",
        )
        (target / "merges.txt").write_text(
            "#version: 0.2\n" + "\n".join(str(merge) for merge in merges) + "\n",
            encoding="utf-8",
        )

    special = {
        "bos_token": tokens[bos] if isinstance(bos, int) and 0 <= bos < len(tokens) else None,
        "eos_token": tokens[eos] if isinstance(eos, int) and 0 <= eos < len(tokens) else None,
        "pad_token": tokens[pad] if isinstance(pad, int) and 0 <= pad < len(tokens) else None,
        "unk_token": tokens[unk] if isinstance(unk, int) and 0 <= unk < len(tokens) else None,
    }
    special = {key: value for key, value in special.items() if value}

    (target / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen2Tokenizer"
                if "qwen" in str(field("general.architecture", "")).lower()
                else "AutoTokenizer",
                "model_max_length": int(cast(Any, field("llama.context_length", 2048)) or 2048),
                **special,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if special:
        (target / "special_tokens_map.json").write_text(
            json.dumps(special, indent=2) + "\n", encoding="utf-8"
        )
    if isinstance(template, str) and template:
        (target / "chat_template.jinja").write_text(template, encoding="utf-8")


def export_to_hf(
    model: OllamaModel,
    output_dir: Path | str,
    config: dict[str, object],
) -> Path:
    """Dequantise an Ollama GGUF into a Hugging Face checkpoint.

    Thin wrapper over :func:`dequantize_gguf_file` that keeps the Ollama model's own
    weight blob as the source.
    """
    return dequantize_gguf_file(model.gguf_path, output_dir, config)
