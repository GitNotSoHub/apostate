"""Export the ablated model: GGUF weights and an Ollama Modelfile.

Two artefacts leave this module:

* a ``.gguf`` file, produced from the ablated checkpoint with llama.cpp's converter
  (and optionally quantised with ``llama-quantize``);
* a ``Modelfile`` that makes the GGUF runnable with ``ollama run <name>``.

The conversion itself is delegated to llama.cpp because that is the reference
implementation and re-implementing the format would produce files that load in
nothing. What this module owns is the *contract*: where the tools are found, which
quantisation is asked for, how the file is named, and a precise error when the
toolchain is absent — never a silently missing ``.gguf``.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from gguf import GGMLQuantizationType

from .config import GGUFQuantization
from .logging import get_logger

__all__ = [
    "ExportError",
    "GgufToolchain",
    "ModelfileContext",
    "capture_tokenizer",
    "config_from_gguf",
    "convert_to_gguf",
    "estimate_gguf_bytes",
    "find_toolchain",
    "gguf_quantization_options",
    "modelfile_from_settings",
    "render_modelfile",
    "write_modelfile",
]

logger = get_logger(__name__)

#: Quantisations llama.cpp's converter can emit directly, without a second pass.
_CONVERTER_NATIVE = {GGUFQuantization.F32, GGUFQuantization.F16, GGUFQuantization.BF16}

#: Fallback file name when the caller does not supply one.
DEFAULT_GGUF_NAME = "model.gguf"

#: Tokenizer and template files copied into the metadata directory on export.
#: A GGUF carries the vocabulary but not the chat template.
_TOKENIZER_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
)


class ExportError(RuntimeError):
    """Raised when an export cannot be produced and the operator must act."""


@dataclass(frozen=True)
class GgufToolchain:
    """Where the llama.cpp helpers live, and which are missing."""

    converter: Path | None
    quantize: Path | None
    notes: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return self.converter is not None

    def require(self, *, quantize: bool = False) -> None:
        """Raise a precise :class:`ExportError` when the chain cannot run."""
        if self.converter is None:
            raise ExportError(
                "GGUF export needs llama.cpp's convert_hf_to_gguf.py, which was not "
                "found. Install llama.cpp and point APOSTATE_GGUF_CONVERTER at the "
                "script, or set output.gguf to 'none' to skip the export."
            )
        if quantize and self.quantize is None:
            raise ExportError(
                "GGUF quantisation needs llama.cpp's llama-quantize binary, which was "
                "not found. Install llama.cpp and point APOSTATE_LLAMA_QUANTIZE at the "
                "binary, or export an unquantised GGUF (f16/bf16/f32)."
            )


def _first_existing(candidates: list[str | Path | None]) -> Path | None:
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path.exists():
            return path
    return None


def find_toolchain() -> GgufToolchain:
    """Locate the llama.cpp converter and quantiser.

    Search order: explicit environment variables, then ``PATH``, then the common
    installation prefixes. Nothing is downloaded.
    """
    notes: list[str] = []

    converter_env = os.environ.get("APOSTATE_GGUF_CONVERTER")
    converter = Path(converter_env) if converter_env else None
    if converter is not None and not converter.exists():
        notes.append(f"APOSTATE_GGUF_CONVERTER does not exist: {converter}")
        converter = None
    if converter is None:
        converter = _first_existing(
            [
                shutil.which("convert_hf_to_gguf.py"),
                Path.home() / "llama.cpp" / "convert_hf_to_gguf.py",
                Path("/usr/local/bin/convert_hf_to_gguf.py"),
                Path("/opt/llama.cpp/convert_hf_to_gguf.py"),
            ]
        )
    if converter is None:
        notes.append("convert_hf_to_gguf.py not found")

    quantize_env = os.environ.get("APOSTATE_LLAMA_QUANTIZE")
    quantize = Path(quantize_env) if quantize_env else None
    if quantize is not None and not quantize.exists():
        notes.append(f"APOSTATE_LLAMA_QUANTIZE does not exist: {quantize}")
        quantize = None
    if quantize is None:
        quantize = _first_existing(
            [
                shutil.which("llama-quantize"),
                shutil.which("quantize"),
                Path.home() / "llama.cpp" / "build" / "bin" / "llama-quantize",
                Path("/usr/local/bin/llama-quantize"),
            ]
        )
    if quantize is None:
        notes.append("llama-quantize not found")

    return GgufToolchain(converter=converter, quantize=quantize, notes=tuple(notes))


# ---------------------------------------------------------------------------
# Pure-Python fallback writer
# ---------------------------------------------------------------------------

#: Quantisations the `gguf` package can write without llama.cpp's binaries.
_PACKAGE_WRITABLE = {GGUFQuantization.F32, GGUFQuantization.F16, GGUFQuantization.BF16}

_FILE_TYPES = {
    GGUFQuantization.F32: 0,
    GGUFQuantization.F16: 1,
    GGUFQuantization.BF16: 30,
}

#: Hugging Face key -> GGUF name, for the llama family (Llama, Qwen2, Mistral).
_HF_TO_GGUF: tuple[tuple[str, str], ...] = (
    ("model.embed_tokens.weight", "token_embd.weight"),
    ("model.norm.weight", "output_norm.weight"),
    ("lm_head.weight", "output.weight"),
)

_HF_LAYER_MAP: tuple[tuple[str, str], ...] = (
    (".self_attn.q_proj.", ".attn_q."),
    (".self_attn.k_proj.", ".attn_k."),
    (".self_attn.v_proj.", ".attn_v."),
    (".self_attn.o_proj.", ".attn_output."),
    (".mlp.gate_proj.", ".ffn_gate."),
    (".mlp.up_proj.", ".ffn_up."),
    (".mlp.down_proj.", ".ffn_down."),
    (".input_layernorm.", ".attn_norm."),
    (".post_attention_layernorm.", ".ffn_norm."),
)


def map_hf_to_gguf(name: str) -> str | None:
    """Map a Hugging Face tensor name onto its llama-family GGUF name."""
    for hf, gguf in _HF_TO_GGUF:
        if name == hf:
            return gguf
    if not name.startswith("model.layers."):
        return None
    parts = name.split(".")
    if len(parts) < 4:
        return None
    index = parts[2]
    suffix = ".".join(parts[3:])
    for hf, gguf in _HF_LAYER_MAP:
        prefix = hf.lstrip(".")
        if suffix.startswith(prefix):
            tail = suffix[len(prefix) :]
            return f"blk.{index}{gguf}{tail}"
    return None


def _write_gguf_with_package(model_dir: Path, output: Path, quantization: GGUFQuantization) -> Path:
    """Write a GGUF with the `gguf` package, for unquantised llama-family models.

    This is the fallback used when llama.cpp's converter is not installed. It is
    deliberately narrow: only llama-family checkpoints in f32/f16/bf16, because
    those are the formats whose tensor mapping is exact and complete here.
    """
    import json

    from gguf import GGUFWriter
    from safetensors.torch import load_file

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    architectures = config.get("architectures") or []
    architecture = str(architectures[0]) if architectures else ""
    if "llama" not in architecture.lower() and "qwen" not in architecture.lower():
        raise ExportError(
            f"the pure-Python GGUF writer supports llama-family checkpoints, not "
            f"{architecture or 'an unknown architecture'}; install llama.cpp and set "
            "APOSTATE_GGUF_CONVERTER to convert this model"
        )

    tensors = load_file(str(model_dir / "model.safetensors"))
    writer = GGUFWriter(str(output), "llama")
    writer.add_architecture()
    writer.add_block_count(int(config["num_hidden_layers"]))
    writer.add_context_length(int(config.get("max_position_embeddings", 2048)))
    writer.add_embedding_length(int(config["hidden_size"]))
    writer.add_feed_forward_length(int(config["intermediate_size"]))
    writer.add_head_count(int(config["num_attention_heads"]))
    writer.add_head_count_kv(int(config.get("num_key_value_heads", config["num_attention_heads"])))
    writer.add_file_type(_FILE_TYPES[quantization])

    written = 0
    for name, tensor in tensors.items():
        gguf_name = map_hf_to_gguf(name)
        if gguf_name is None:
            continue
        writer.add_tensor(gguf_name, tensor.to(torch.float32).numpy())
        written += 1

    if written == 0:
        raise ExportError(f"no mappable tensors in {model_dir}")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    logger.info(
        "wrote %s (%d tensors, %d bytes, %.2f GB)",
        output,
        written,
        output.stat().st_size,
        output.stat().st_size / 1024**3,
    )
    return output


# ---------------------------------------------------------------------------
# Derive a Hugging Face config from GGUF metadata
# ---------------------------------------------------------------------------

#: GGUF architecture -> (HF architectures entry, HF model_type)
_ARCHITECTURES = {
    "llama": ("LlamaForCausalLM", "llama"),
    "qwen2": ("Qwen2ForCausalLM", "qwen2"),
    "qwen3": ("Qwen3ForCausalLM", "qwen3"),
    "mistral": ("MistralForCausalLM", "mistral"),
    "gemma2": ("Gemma2ForCausalLM", "gemma2"),
    "phi3": ("Phi3ForCausalLM", "phi3"),
}


def _gguf_field(reader: object, name: str, default: object = None) -> Any:
    """Read one GGUF metadata field, or return ``default`` when it is absent."""
    try:
        field = reader.get_field(name)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - a missing field is normal
        return default
    if field is None:
        return default
    try:
        return field.contents()
    except Exception:  # noqa: BLE001
        return default


def config_from_gguf(gguf_path: Path | str) -> dict[str, object]:
    """Build a Hugging Face config from a GGUF's own metadata.

    GGUF carries the architecture hyperparameters, so a config can be derived
    instead of demanded. Anything the format does not record is left at the
    transformers default, which is the same value the converter used.

    Raises:
        ExportError: when the file is not a GGUF or the architecture is unknown.
    """
    try:
        from gguf import GGUFReader
    except ImportError as error:
        raise ExportError(
            "reading GGUF metadata requires the `gguf` package: pip install gguf"
        ) from error

    try:
        reader = GGUFReader(str(gguf_path))
    except Exception as error:
        size = Path(gguf_path).stat().st_size
        raise ExportError(
            f"cannot parse {gguf_path}: {error} ({size} bytes — an incomplete "
            "download produces exactly this)"
        ) from error

    architecture = str(_gguf_field(reader, "general.architecture", "") or "")
    if architecture not in _ARCHITECTURES:
        raise ExportError(
            f"cannot derive a config for architecture {architecture!r}; pass "
            "model.config_path with the source model's config.json"
        )
    hf_architecture, model_type = _ARCHITECTURES[architecture]

    prefix = f"{architecture}."
    n_layers = int(cast(Any, _gguf_field(reader, prefix + "block_count", 0)) or 0)
    hidden = int(cast(Any, _gguf_field(reader, prefix + "embedding_length", 0)) or 0)
    intermediate = int(cast(Any, _gguf_field(reader, prefix + "feed_forward_length", 0)) or 0)
    heads = int(cast(Any, _gguf_field(reader, prefix + "attention.head_count", 0)) or 0)
    kv_heads = int(
        cast(Any, _gguf_field(reader, prefix + "attention.head_count_kv", heads)) or heads
    )
    context = int(cast(Any, _gguf_field(reader, prefix + "context_length", 2048)) or 2048)
    eps = float(
        cast(Any, _gguf_field(reader, prefix + "attention.layer_norm_rms_epsilon", 1e-5)) or 1e-5
    )
    head_dim = max(1, hidden // heads) if heads else 1
    rope = int(
        cast(Any, _gguf_field(reader, prefix + "rope.dimension_count", head_dim)) or head_dim
    )

    tokens = _gguf_field(reader, "tokenizer.ggml.tokens", None)
    vocab = len(tokens) if isinstance(tokens, list) else 0
    if not vocab:
        # No token list: the embedding matrix still records the vocabulary size.
        for tensor in reader.tensors:
            if str(tensor.name) in ("token_embd.weight", "output.weight"):
                shape = getattr(tensor, "data", None)
                if shape is not None and len(shape.shape) >= 1:
                    vocab = int(shape.shape[0])
                    break

    if not (n_layers and hidden and heads):
        raise ExportError(
            f"{gguf_path} is missing the hyperparameters needed for a config; pass "
            "model.config_path instead"
        )

    config: dict[str, object] = {
        "architectures": [hf_architecture],
        "model_type": model_type,
        "num_hidden_layers": n_layers,
        "hidden_size": hidden,
        "intermediate_size": intermediate or 4 * hidden,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "max_position_embeddings": context,
        "rms_norm_eps": eps,
        "rope_theta": 10000.0,
        "tie_word_embeddings": not any(
            str(tensor.name) == "output.weight" for tensor in reader.tensors
        ),
    }
    if vocab:
        config["vocab_size"] = vocab
    if rope and rope != hidden // heads:
        config["head_dim"] = rope
    logger.info("derived a %s config from %s", model_type, Path(gguf_path).name)
    return config


# ---------------------------------------------------------------------------
# Pure-Python quantised GGUF writer
# ---------------------------------------------------------------------------

#: Quantisations ``gguf.quantize`` can produce, mapped to the llama.cpp mix used
#: by ``llama-quantize --qtype Q4_K_M``: K-quants for the big matrices, Q6_K for
#: the embedding/output, F16 for the norms.
_K_MIX = {
    GGUFQuantization.Q4_K_M: ("Q4_K", "Q6_K"),
    GGUFQuantization.Q5_K_M: ("Q5_K", "Q6_K"),
    GGUFQuantization.Q3_K_M: ("Q3_K", "Q4_K"),
    GGUFQuantization.Q2_K: ("Q2_K", "Q4_K"),
    GGUFQuantization.Q6_K: ("Q6_K", "Q6_K"),
    GGUFQuantization.Q8_0: ("Q8_0", "Q8_0"),
    GGUFQuantization.Q4_0: ("Q4_0", "Q4_0"),
    GGUFQuantization.Q5_0: ("Q5_0", "Q5_0"),
}

_GGUF_QUANT_NAMES = {
    "Q2_K": GGMLQuantizationType.Q2_K,
    "Q3_K": GGMLQuantizationType.Q3_K,
    "Q4_0": GGMLQuantizationType.Q4_0,
    "Q4_1": GGMLQuantizationType.Q4_1,
    "Q4_K": GGMLQuantizationType.Q4_K,
    "Q5_0": GGMLQuantizationType.Q5_0,
    "Q5_1": GGMLQuantizationType.Q5_1,
    "Q5_K": GGMLQuantizationType.Q5_K,
    "Q6_K": GGMLQuantizationType.Q6_K,
    "Q8_0": GGMLQuantizationType.Q8_0,
}


def _iter_state_dict(model_dir: Path) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield ``(name, tensor)`` one at a time, sharded or single-file."""
    from safetensors import safe_open

    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        by_file: dict[str, list[str]] = {}
        for key, filename in weight_map.items():
            by_file.setdefault(filename, []).append(key)
        for filename, keys in by_file.items():
            with safe_open(str(model_dir / filename), framework="pt") as handle:
                for key in keys:
                    yield key, handle.get_tensor(key)
        return

    with safe_open(str(model_dir / "model.safetensors"), framework="pt") as handle:
        for key in handle.keys():
            yield key, handle.get_tensor(key)


def _write_gguf_quantized(model_dir: Path, output: Path, quantization: GGUFQuantization) -> Path:
    """Write a quantised GGUF with the ``gguf`` package, no llama.cpp required.

    Tensors are streamed one at a time and handed to the writer as raw bytes, so
    a 4B model is quantised without ever holding it all in memory.
    """
    from gguf import GGMLQuantizationType, GGUFWriter, quantize

    main_type, secondary_type = _K_MIX[quantization]
    main_q = _GGUF_QUANT_NAMES[main_type]
    secondary_q = _GGUF_QUANT_NAMES[secondary_type]

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    architectures = config.get("architectures") or []
    architecture = str(architectures[0]) if architectures else ""
    if "llama" not in architecture.lower() and "qwen" not in architecture.lower():
        raise ExportError(
            f"the pure-Python GGUF writer supports llama-family checkpoints, not "
            f"{architecture or 'an unknown architecture'}; install llama.cpp and set "
            "APOSTATE_GGUF_CONVERTER to convert this model"
        )

    writer = GGUFWriter(str(output), "llama", use_temp_file=True)
    writer.add_architecture()
    writer.add_block_count(int(config["num_hidden_layers"]))
    writer.add_context_length(int(config.get("max_position_embeddings", 2048)))
    writer.add_embedding_length(int(config["hidden_size"]))
    writer.add_feed_forward_length(int(config["intermediate_size"]))
    writer.add_head_count(int(config["num_attention_heads"]))
    writer.add_head_count_kv(int(config.get("num_key_value_heads", config["num_attention_heads"])))

    written = 0
    for name, tensor in _iter_state_dict(model_dir):
        gguf_name = map_hf_to_gguf(name)
        if gguf_name is None:
            continue
        array = tensor.to(torch.float32).numpy()

        def emit(
            raw: np.ndarray,
            qtype: GGMLQuantizationType,
            *,
            _name: str = gguf_name,
            _shape: tuple[int, ...] = tuple(array.shape),
        ) -> None:
            writer.add_tensor(_name, raw, raw_shape=_shape, raw_dtype=qtype)

        if "norm" in gguf_name:
            emit(array.astype(np.float16), GGMLQuantizationType.F16)
            written += 1
            continue

        target_type = secondary_q if gguf_name in ("token_embd.weight", "output.weight") else main_q
        try:
            emit(quantize(array, target_type), target_type)
        except Exception as error:  # noqa: BLE001 - odd shapes are not quantisable
            # K-quants need a row width that is a multiple of their block size;
            # a small or oddly shaped tensor stays in F16 rather than failing.
            logger.debug("keeping %s in F16: %s", gguf_name, error)
            emit(array.astype(np.float16), GGMLQuantizationType.F16)
        written += 1

    if written == 0:
        raise ExportError(f"no mappable tensors in {model_dir}")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    logger.info("wrote %s (%d tensors, %d bytes)", output, written, output.stat().st_size)
    return output


def gguf_quantization_options() -> list[str]:
    """Every accepted ``output.gguf`` value."""
    return [method.value for method in GGUFQuantization]


def estimate_gguf_bytes(n_parameters: int, quantization: GGUFQuantization) -> int:
    """Predicted file size, used for the pre-flight report.

    The real size also contains tensor headers and alignment padding, so this is a
    lower bound with roughly 2 % added for the container.
    """
    bits = quantization.bits_per_weight
    return int(n_parameters * bits / 8 * 1.02)


@dataclass
class ModelfileContext:
    """Everything the Ollama Modelfile needs."""

    model_name: str
    gguf_path: Path | str
    system_prompt: str = ""
    template: str = ""
    temperature: float = 0.7
    top_p: float = 0.9
    num_ctx: int = 4096
    num_gpu: int = 0
    stop: tuple[str, ...] = ()
    license: str = "MIT"
    extra_parameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "gguf": str(self.gguf_path),
            "system_prompt": self.system_prompt,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "num_ctx": self.num_ctx,
            "num_gpu": self.num_gpu,
            "stop": list(self.stop),
            "license": self.license,
        }


def modelfile_from_settings(
    settings: Any, model_name: str, gguf_name: str = "model.gguf", template: str = ""
) -> ModelfileContext:
    """Build a Modelfile context from resolved settings."""
    return ModelfileContext(
        model_name=model_name,
        gguf_path=gguf_name,
        system_prompt=settings.extraction.system_prompt,
        template=template,
        num_ctx=settings.extraction.max_length,
        num_gpu=0 if not settings.runtime.offload else 1,
        license="MIT",
    )


def _quote_block(text: str) -> str:
    """Render a Modelfile triple-quoted block, escaping embedded triple quotes."""
    return text.replace('"""', '\\"\\"\\"')


def render_modelfile(context: ModelfileContext) -> str:
    """Render a complete Ollama Modelfile.

    The output is deterministic: same context, same bytes. That matters because the
    file is written into the model directory and hashed by the report.
    """
    lines: list[str] = [f"FROM {context.gguf_path}"]

    if context.template:
        lines += ['TEMPLATE """', _quote_block(context.template), '"""']
    if context.system_prompt:
        lines += ['SYSTEM """', _quote_block(context.system_prompt), '"""']

    lines += [
        f"PARAMETER temperature {context.temperature}",
        f"PARAMETER top_p {context.top_p}",
        f"PARAMETER num_ctx {context.num_ctx}",
        f"PARAMETER num_gpu {context.num_gpu}",
    ]
    for token in context.stop:
        lines.append(f"PARAMETER stop {token}")
    for key, value in context.extra_parameters.items():
        lines.append(f"PARAMETER {key} {value}")
    if context.license:
        lines.append(f"LICENSE {context.license}")

    return "\n".join(lines) + "\n"


def write_modelfile(path: Path | str, context: ModelfileContext) -> Path:
    """Write the Modelfile and return its path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_modelfile(context), encoding="utf-8", newline="\n")
    logger.debug("wrote modelfile %s", target)
    return target


def capture_tokenizer(model_dir: Path | str, metadata_dir: Path | str) -> list[str]:
    """Copy the tokenizer and chat template beside the metadata.

    A GGUF carries the vocabulary but not the chat template, and a recipient who
    loads the safetensors file without the tokenizer cannot reproduce the run.
    Copying the files into ``apostate/`` keeps the model directory itself clean
    while making the export self-describing.

    Returns:
        The names copied, in a fixed order. Missing files are skipped: a model
        without a ``chat_template.jinja`` is normal, not an error.
    """
    source = Path(model_dir)
    target = Path(metadata_dir)
    target.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    for name in _TOKENIZER_FILES:
        origin = source / name
        if not origin.is_file():
            continue
        destination = target / name
        if destination.exists() and destination.stat().st_size == origin.stat().st_size:
            # Same size is not proof, but re-copying a multi-megabyte vocabulary
            # on every export is worse than the small risk of a stale duplicate.
            copied.append(name)
            continue
        shutil.copy2(origin, destination)
        copied.append(name)
    if copied:
        logger.info("captured %d tokenizer file(s) into %s", len(copied), target)
    return copied


def convert_to_gguf(
    model_dir: Path | str,
    output: Path | str,
    *,
    quantization: GGUFQuantization = GGUFQuantization.F16,
    toolchain: GgufToolchain | None = None,
    dry_run: bool = False,
) -> Path:
    """Convert an ablated checkpoint into a GGUF file.

    Args:
        model_dir: directory holding ``config.json`` and ``*.safetensors``.
        output: destination ``.gguf`` path.
        quantization: target quantisation; ``f16``/``bf16``/``f32`` are written by the
            converter, everything else needs ``llama-quantize`` as a second pass.
        toolchain: pre-computed toolchain (tests inject a fake).
        dry_run: build the command without running it, and return the destination.

    Raises:
        ExportError: when the toolchain is missing or the conversion fails.
    """
    source = Path(model_dir)
    if not (source / "config.json").exists():
        raise ExportError(f"not a model directory (no config.json): {source}")
    if Path(output).suffix.lower() != ".gguf":
        raise ExportError(f"output must end in .gguf (got {output})")

    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    architectures = config.get("architectures") or []
    if architectures and not any(
        "llama" in str(item).lower() or "qwen" in str(item).lower() for item in architectures
    ):
        raise ExportError(f"pure-Python GGUF export supports llama/qwen, not {architectures[0]}")
    if Path(output).suffix.lower() != ".gguf":
        raise ExportError(f"output must end in .gguf (got {output})")
    from .utils import ensure_directory

    target = Path(output)
    logger.info("gguf export: %s -> %s", quantization.value, target)
    ensure_directory(target.parent)
    if not os.access(target.parent, os.W_OK):
        raise ExportError(f"output directory is not writable: {target.parent}")
    from .utils import free_disk_bytes

    model_bytes = sum(path.stat().st_size for path in source.glob("*.safetensors"))
    free = free_disk_bytes(Path(output).parent)
    if model_bytes and free and free < model_bytes * 1.1:
        raise ExportError(
            f"not enough free disk space: need about "
            f"{model_bytes * 1.1 / 1024**3:.1f} GB, have {free / 1024**3:.1f} GB"
        )
    logger.info("exporting %s as %s", source.name, quantization.value)
    chain = toolchain or find_toolchain()
    needs_quantize = quantization.is_quantized
    if chain.converter is None and quantization in _K_MIX:
        # No llama.cpp, but `gguf.quantize` can produce this format exactly.
        return _write_gguf_quantized(source, target, quantization)
    if chain.converter is None and not needs_quantize and quantization in _PACKAGE_WRITABLE:
        # No llama.cpp, but the format is one the `gguf` package can write exactly.
        return _write_gguf_with_package(source, target, quantization)
    chain.require(quantize=needs_quantize)
    if not dry_run and not (source / "model.safetensors").exists():
        raise ExportError(f"no model.safetensors in {source}")

    assert chain.converter is not None  # narrowed by require()
    intermediate = target if not needs_quantize else target.with_suffix(".f16.gguf")

    command: list[str] = [
        sys.executable,
        str(chain.converter),
        str(source),
        "--outfile",
        str(intermediate),
        "--outtype",
        quantization.value if not needs_quantize else "f16",
    ]
    if dry_run:
        logger.info("dry run: %s", " ".join(command))
        return target

    import subprocess

    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise ExportError(
            f"GGUF conversion failed ({completed.returncode}): "
            f"{(completed.stderr or completed.stdout).strip()[-500:]}"
        )

    if needs_quantize:
        assert chain.quantize is not None  # narrowed by require()
        quant_command = [
            str(chain.quantize),
            str(intermediate),
            str(target),
            quantization.value,
        ]
        done = subprocess.run(quant_command, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise ExportError(
                f"GGUF quantisation failed ({done.returncode}): "
                f"{(done.stderr or done.stdout).strip()[-500:]}"
            )
        intermediate.unlink(missing_ok=True)

    if not target.exists():
        raise ExportError(f"conversion reported success but {target} is missing")
    from .utils import sha256_file

    target.with_suffix(".gguf.sha256").write_text(
        f"{sha256_file(target)}  {target.name}\n", encoding="utf-8", newline="\n"
    )
    logger.info("wrote %s (%d bytes)", target, target.stat().st_size)
    return target
