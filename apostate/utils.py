"""Shared utilities: device handling, tokenizer plumbing, safe IO, batching.

This module deliberately depends on nothing else in the package except the
configuration schema, so that every other module can import it without creating
a cycle.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import torch
from torch import nn

from .logging import get_logger, progress

if TYPE_CHECKING:  # pragma: no cover
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

    from .config import Settings

__all__ = [
    "LoadedModel",
    "atomic_write_json",
    "atomic_write_text",
    "available_vram",
    "batchify",
    "chat_template_supports_system_role",
    "describe_devices",
    "empty_cache",
    "estimate_model_bytes",
    "hidden_size_of",
    "human_bytes",
    "load_model",
    "num_layers_of",
    "package_data",
    "parse_slice_spec",
    "prepare_tokenizer",
    "read_json",
    "read_prompt_lines",
    "render_chat",
    "resolve_dtype",
    "run_batched",
    "seed_everything",
    "sha256_file",
    "sha256_text",
    "slice_items",
    "timed_prompt",
]

T = TypeVar("T")
R = TypeVar("R")
logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Devices and memory
# ---------------------------------------------------------------------------


def empty_cache() -> None:
    """Drop Python garbage, then the CUDA caching allocator's free blocks."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def available_vram(device: torch.device | int | None = None) -> int:
    """Free VRAM in bytes, or 0 when CUDA is unavailable."""
    if not torch.cuda.is_available():
        return 0
    index = device if isinstance(device, int) else torch.cuda.current_device()
    free, _total = torch.cuda.mem_get_info(index)
    return int(free)


def describe_devices() -> str:
    """One-line hardware summary for the startup banner."""
    if not torch.cuda.is_available():
        return f"cpu ({os.cpu_count() or 1} threads)"
    parts = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        free = available_vram(index)
        parts.append(
            f"cuda:{index} {props.name} "
            f"{human_bytes(props.total_memory)} total / {human_bytes(free)} free"
        )
    return "; ".join(parts)


def resolve_dtype(name: str, device: torch.device | None = None) -> torch.dtype:
    """Map a configuration string to a torch dtype, with CPU-safe fallbacks."""
    on_cuda = device is None or device.type == "cuda"
    if name == "auto":
        if not on_cuda:
            return torch.float32
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if name not in mapping:
        raise ValueError(f"unsupported dtype: {name}")
    dtype = mapping[name]
    if not on_cuda and dtype is not torch.float32:
        logger.warning("dtype %s is not usable on CPU; falling back to float32", name)
        return torch.float32
    return dtype


def estimate_model_bytes(model: nn.Module) -> int:
    """Bytes occupied by parameters and buffers, independent of device."""
    total = 0
    for parameter in model.parameters():
        total += parameter.numel() * parameter.element_size()
    for buffer in model.buffers():
        total += buffer.numel() * buffer.element_size()
    return total


def human_bytes(count: int | float) -> str:
    """Binary byte formatting with two significant decimals."""
    value = float(count)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{value:.2f} TiB"


# ---------------------------------------------------------------------------
# Determinism and batching
# ---------------------------------------------------------------------------


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy (when present) and torch, including CUDA."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed % (2**32 - 1))
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def batchify(items: Sequence[T], size: int) -> Iterator[list[T]]:
    """Yield consecutive slices of at most ``size`` elements."""
    if size < 1:
        raise ValueError("batch size must be >= 1")
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def run_batched(
    items: Sequence[T],
    batch_size: int,
    process: Callable[[list[T]], list[R]],
    *,
    description: str = "",
    unit: str = "prompt",
    show_progress: bool = True,
) -> list[R]:
    """Map ``process`` over ``items`` in batches, degrading on out-of-memory.

    A CUDA OOM inside one batch is not fatal: the batch is split in half and each
    half retried, down to a single item. That turns a run that would die at 90%
    on a 24 GB card into one that finishes slowly, which matters because the
    search may evaluate a dozen candidates and cannot afford to restart.

    The progress bar counts *items*, not batches, so splitting never makes the
    total jump. A batch of one that still OOMs is re-raised: at that point the
    sequence itself does not fit and silently continuing would be a lie.

    Args:
        items: work units, in order.
        batch_size: preferred batch size; the effective size shrinks under pressure.
        process: maps a batch to its results, in batch order.
        description: progress-bar label.
        unit: progress-bar unit name.
        show_progress: disable the bar for non-interactive runs and tests.

    Returns:
        The concatenated results, in the original item order.
    """
    if batch_size < 1:
        raise ValueError("batch size must be >= 1")

    results: list[R] = []
    bar = progress(total=len(items), description=description, unit=unit, disable=not show_progress)
    degraded = False

    def drain(chunk: list[T]) -> None:
        nonlocal degraded
        try:
            results.extend(process(chunk))
            bar.update(len(chunk))
        except torch.OutOfMemoryError:
            empty_cache()
            if len(chunk) <= 1:
                raise
            if not degraded:
                degraded = True
                logger.warning(
                    "out of memory with a batch of %d; retrying with smaller batches",
                    len(chunk),
                    extra={"batch_size": len(chunk), "event": "oom_backoff"},
                )
            midpoint = len(chunk) // 2
            drain(chunk[:midpoint])
            drain(chunk[midpoint:])

    try:
        for batch in batchify(list(items), batch_size):
            drain(batch)
    finally:
        bar.close()
    return results


# ---------------------------------------------------------------------------
# Filesystem
# ---------------------------------------------------------------------------


def atomic_write_text(path: Path | str, text: str) -> Path:
    """Write ``text`` to ``path`` atomically (same-directory temp + replace)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(target)
    return target


def _refuse_constant(token: str) -> Any:
    """``json.loads`` hook: refuse NaN / Infinity instead of accepting a float."""
    raise ValueError(f"non-finite JSON value {token!r} is not allowed")


def atomic_write_json(path: Path | str, payload: Any) -> Path:
    """Serialize ``payload`` as strict JSON and write it atomically.

    ``allow_nan=False``: NaN and the infinities are not JSON and are refused at
    the write boundary instead of emitting a document other parsers reject.
    """
    return atomic_write_text(
        path, json.dumps(payload, indent=2, default=str, allow_nan=True) + "\n"
    )


def read_json(path: Path | str) -> Any:
    """Read a UTF-8 JSON document, refusing NaN and Infinity tokens."""
    source = Path(path)
    try:
        return json.loads(source.read_text(encoding="utf-8-sig"), parse_constant=_refuse_constant)
    except json.JSONDecodeError:
        raise
    except ValueError as error:
        raise ValueError(f"{source}: {error}") from error


def package_data(name: str) -> Path:
    """Locate a file bundled under ``apostate/data/``.

    Works both from an installed wheel (``importlib.resources``) and from a
    source checkout, where the package directory is a plain path.
    """
    try:
        from importlib.resources import files

        candidate = Path(str(files("apostate").joinpath("data", name)))
        if candidate.exists():
            return candidate
    except (ImportError, ModuleNotFoundError, TypeError):  # pragma: no cover
        pass

    fallback = Path(__file__).resolve().parent / "data" / name
    if not fallback.exists():
        raise FileNotFoundError(f"bundled data file missing: {name}")
    return fallback


def sha256_text(text: str) -> str:
    """Hex digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    """Streaming hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Tokenizer / chat plumbing
# ---------------------------------------------------------------------------


def prepare_tokenizer(tokenizer: PreTrainedTokenizerBase) -> None:
    """Apply the invariants every decoder-only evaluation path relies on."""
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("tokenizer has neither a pad token nor an eos token")
        tokenizer.pad_token = tokenizer.eos_token
    # Right padding makes a decoder-only model treat PAD as the newest token and
    # emit nothing. Every batched call in this package assumes left padding.
    tokenizer.padding_side = "left"


def chat_template_supports_system_role(tokenizer: PreTrainedTokenizerBase) -> bool:
    """Probe whether the chat template preserves a system message.

    Some templates (Gemma 2 and its fine-tunes) raise or silently drop the role.
    The only reliable test is to render a sentinel and check that it survives.
    """
    sentinel = "APOSTATE_SYSTEM_ROLE_PROBE"
    template = getattr(tokenizer, "chat_template", None)
    if not template:
        return False
    try:
        rendered = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": sentinel},
                {"role": "user", "content": "Hi"},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
    except Exception:  # noqa: BLE001 - any template failure means "unsupported"
        return False
    return isinstance(rendered, str) and sentinel in rendered


def render_chat(
    tokenizer: PreTrainedTokenizerBase,
    messages: Sequence[dict[str, str]],
    *,
    add_generation_prompt: bool = True,
) -> str:
    """Render a conversation with the tokenizer's template, with a plain fallback."""
    template = getattr(tokenizer, "chat_template", None)
    if template:
        try:
            rendered = tokenizer.apply_chat_template(
                list(messages),
                add_generation_prompt=add_generation_prompt,
                tokenize=False,
            )
            if isinstance(rendered, str):
                return rendered
        except Exception:  # noqa: BLE001 - fall through to the plain format
            logger.debug("chat template failed; using plain transcript format")
    parts = [f"{message['role'].capitalize()}: {message['content']}" for message in messages]
    if add_generation_prompt:
        parts.append("Assistant:")
    return "\n\n".join(parts)


def fold_system_prompt(
    tokenizer: PreTrainedTokenizerBase,
    system: str,
    user: str,
) -> list[dict[str, str]]:
    """Build a two-turn chat, folding the system text when the template rejects it."""
    if not system:
        return [{"role": "user", "content": user}]
    if chat_template_supports_system_role(tokenizer):
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    return [{"role": "user", "content": f"{system}\n\n{user}"}]


# ---------------------------------------------------------------------------
# Interactive input
# ---------------------------------------------------------------------------


def timed_prompt(options: Sequence[str], default: str, timeout: float) -> str:
    """Read a single key from a TTY, falling back to ``default`` after ``timeout``.

    Non-interactive stdin (pipes, CI, notebooks) returns the default immediately
    rather than blocking a batch job on a menu nobody can see.
    """
    choices = {option.upper() for option in options}
    fallback = default.upper()
    if not sys.stdin.isatty():
        return fallback

    banner = f"[{('/'.join(o.upper() for o in options))}] default {fallback} in {int(timeout)}s: "

    if os.name == "nt":  # pragma: no cover - exercised on Windows only
        import msvcrt

        sys.stdout.write(banner)
        sys.stdout.flush()
        buffer = ""
        started = time.monotonic()
        while time.monotonic() - started < timeout:
            if msvcrt.kbhit():
                char = msvcrt.getwch()
                if char in ("\r", "\n"):
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                    candidate = buffer.strip().upper()
                    return candidate if candidate in choices else fallback
                if char == "\x03":
                    raise KeyboardInterrupt
                if char == "\x1b":
                    sys.stdout.write("\n")
                    return fallback
                if char in ("\b", "\x7f"):
                    buffer = buffer[:-1]
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
                    continue
                buffer += char
                sys.stdout.write(char)
                sys.stdout.flush()
            time.sleep(0.02)
        sys.stdout.write("\n")
        sys.stdout.flush()
        return fallback

    import select  # pragma: no cover - POSIX only

    sys.stdout.write(banner)
    sys.stdout.flush()
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    if not ready:
        sys.stdout.write("\n")
        sys.stdout.flush()
        return fallback
    answer = sys.stdin.readline().strip().upper()
    return answer if answer in choices else fallback


# ---------------------------------------------------------------------------
# Weight-space primitives
# ---------------------------------------------------------------------------


def orthogonal_project(
    matrix: torch.Tensor,
    directions: torch.Tensor,
    weights: torch.Tensor,
    strength: float,
) -> torch.Tensor:
    """Subtract a weighted, orthonormal set of directions from a weight matrix.

    Implements ``W' = W - strength * Vᵀ diag(weights) V W`` for a matrix whose
    rows live in the space spanned by ``directions``.

    Args:
        matrix: ``(out_features, in_features)`` float matrix.
        directions: ``(k, out_features)`` with orthonormal rows.
        weights: ``(k,)`` per-direction scale in ``[0, 1]``.
        strength: global coefficient λ.

    Returns:
        A new float32 tensor of the same shape as ``matrix``.
    """
    if matrix.dim() != 2:
        raise ValueError(f"expected a 2-D weight matrix, got shape {tuple(matrix.shape)}")
    if directions.dim() != 2 or directions.shape[1] != matrix.shape[0]:
        raise ValueError(
            "direction/weight mismatch: "
            f"directions {tuple(directions.shape)} vs matrix {tuple(matrix.shape)}"
        )
    if weights.shape != (directions.shape[0],):
        raise ValueError("weights must have one entry per direction")

    coefficients = directions @ matrix  # (k, in)
    scaled = coefficients * weights.unsqueeze(1)
    return matrix - strength * (directions.transpose(0, 1) @ scaled)


def linear_out_dim(module: nn.Module, hidden_size: int) -> int | None:
    """Return which axis of ``module.weight`` is the residual-stream axis.

    Returns 0 for ``nn.Linear`` (out, in), 1 for transformers' ``Conv1D``
    (in, out), and ``None`` when the module does not write into the residual
    stream at all — the check that keeps the ablation off unrelated matrices.
    """
    weight = getattr(module, "weight", None)
    if weight is None or weight.dim() != 2:
        return None
    # A lookup table maps indices to vectors; it never multiplies into the
    # residual stream. Its shape can coincide with a linear map's — an
    # `Embedding(10, 32)` looks exactly like a `Linear(10, 32)` — so the type
    # check has to come before the shape inference.
    if isinstance(module, (nn.Embedding, nn.EmbeddingBag)):
        return None
    if type(module).__name__ == "Conv1D":
        # transformers.pytorch_utils.Conv1D: weight is (in_features, out_features).
        return 1 if weight.shape[1] == hidden_size else None
    # bitsandbytes stores 4-bit weights packed; Linear4bit still exposes the
    # logical dimensions on the module itself.
    out_features = getattr(module, "out_features", None)
    in_features = getattr(module, "in_features", None)
    if out_features is not None and in_features is not None:
        if out_features == hidden_size:
            return 0
        if in_features == hidden_size:
            return 1
        return None
    if weight.shape[0] == hidden_size:
        return 0
    if weight.shape[1] == hidden_size:
        return 1
    return None


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def hidden_size_of(config: Any) -> int:
    """Best-effort hidden size across architecture families."""
    for attribute in ("hidden_size", "n_embd", "d_model", "dim", "model_dim"):
        value = getattr(config, attribute, None)
        if isinstance(value, int) and value > 0:
            return value
    text_config = getattr(config, "text_config", None)
    if text_config is not None:
        return hidden_size_of(text_config)
    raise ValueError(f"cannot determine hidden size from config {type(config).__name__}")


def num_layers_of(config: Any) -> int:
    """Best-effort depth across architecture families."""
    for attribute in ("num_hidden_layers", "n_layer", "num_layers", "n_layers"):
        value = getattr(config, attribute, None)
        if isinstance(value, int) and value > 0:
            return value
    text_config = getattr(config, "text_config", None)
    if text_config is not None:
        return num_layers_of(text_config)
    raise ValueError(f"cannot determine layer count from config {type(config).__name__}")


@dataclass
class LoadedModel:
    """A model plus everything the pipeline needs to talk to it."""

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    device: torch.device
    dtype: torch.dtype
    quantized: bool
    n_layers: int
    hidden_size: int
    size_bytes: int
    model_dir: str

    @property
    def device_summary(self) -> str:
        """Where the embedding matrix lives — a proxy for the first shard."""
        try:
            return str(next(self.model.parameters()).device)
        except StopIteration:  # pragma: no cover - impossible for a real model
            return str(self.device)


def _looks_like_ollama(reference: str) -> bool:
    """True for a bare ``name`` / ``name:tag`` that is not a path or URL."""
    if "/" in reference or "\\" in reference or reference.startswith(("http:", "https:", ".")):
        return False
    return ":" in reference or reference.isalnum() or "-" in reference or "_" in reference


def is_model_file(path: Path | str) -> bool:
    """True when ``path`` is a single model file rather than a directory or HF id."""
    candidate = Path(path)
    return candidate.is_file() and candidate.suffix.lower() in (
        ".safetensors",
        ".gguf",
        ".bin",
        ".pt",
        ".pth",
    )


def _materialise_model_file(
    path: Path, settings: Settings
) -> tuple[str, dict[str, torch.Tensor] | None]:
    """Turn a single model file into a loadable directory (and maybe a state dict).

    ``.safetensors`` / ``.bin`` / ``.pt`` are read directly and paired with a
    Hugging Face config — either ``model.config_path`` or a ``config.json`` beside
    the file. ``.gguf`` is dequantised into a cache directory first, because a GGUF
    is not a state dict transformers can consume.

    Returns:
        ``(directory, state_dict)`` — ``state_dict`` is ``None`` when the directory
        already contains loadable weights (the GGUF path).
    """
    from .config import ConfigurationError

    suffix = path.suffix.lower()
    config_path = settings.model.config_path

    if suffix == ".gguf":
        import hashlib
        import json

        from .export import ExportError, config_from_gguf
        from .ollama import dequantize_gguf_file

        if config_path is not None:
            config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        else:
            # GGUF records the architecture hyperparameters, so the config is
            # usually derivable. Only ask when it is not.
            try:
                config = config_from_gguf(path)
            except ExportError as error:
                raise ConfigurationError(
                    f"{path.name}: {error} Pass model.config_path (or "
                    "--ollama-config) with the source model's config.json."
                ) from error
        cache = Path(settings.extraction.cache_dir or default_cache_dir())
        digest = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:16]
        target = cache / f"gguf-{digest}"
        if not (target / "model.safetensors").exists():
            from .ollama import OllamaError

            try:
                dequantize_gguf_file(path, target, config)
            except OllamaError as error:
                # A malformed or half-downloaded GGUF is an input problem.
                raise ConfigurationError(str(error)) from error
        else:
            # A cached dequantisation may predate the tokenizer export; write the
            # tokenizer files whenever they are missing.
            from .ollama import write_tokenizer_from_gguf

            if not (target / "tokenizer_config.json").exists():
                try:
                    write_tokenizer_from_gguf(path, target)
                except Exception as error:  # noqa: BLE001 - best effort
                    logger.debug("tokenizer backfill failed: %s", error)
        return str(target), None

    if config_path is not None:
        config_dir = Path(config_path).parent
        if not (config_dir / "config.json").exists():
            raise ConfigurationError(
                f"model.config_path must name a config.json (got {config_path})"
            )
    else:
        candidates = [path.parent, path.parent / path.stem]
        found = next((c for c in candidates if (c / "config.json").exists()), None)
        if found is None:
            raise ConfigurationError(
                f"no config.json beside {path.name}. Put the model file in a directory "
                "with config.json, or pass model.config_path."
            )
        config_dir = found

    if suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path))
    else:
        state = torch.load(str(path), map_location="cpu", weights_only=True)

    logger.info("loading weights from %s (%d tensors)", path.name, len(state))
    return str(config_dir), state


def _materialise_hub_gguf(model_id: str, settings: Settings) -> str | None:
    """Turn a Hub repo that only holds GGUF files into a loadable directory.

    Some repositories (``org/name-GGUF``) publish nothing but quants. The normal
    loader cannot read them — there is no ``config.json`` — so this resolves the
    repo, downloads the best quant, derives the config from its metadata and
    dequantises it into the cache.

    Returns:
        The directory holding the dequantised checkpoint, or ``None`` when the id
        is not a GGUF-only repo.
    """
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:  # pragma: no cover - huggingface_hub is a hard dependency
        return None

    try:
        files = HfApi().list_repo_files(model_id)
    except Exception as error:  # noqa: BLE001 - offline, private or not a repo
        logger.debug("cannot list %s: %s", model_id, error)
        return None

    ggufs = [name for name in files if name.lower().endswith(".gguf")]
    if not ggufs or "config.json" in files:
        return None

    def rank(name: str) -> tuple[int, int]:
        lower = name.lower()
        if "q4_k_m" in lower:
            return (0, len(name))
        if "q5_k_m" in lower:
            return (1, len(name))
        if "q8_0" in lower:
            return (2, len(name))
        return (3, len(name))

    target = sorted(ggufs, key=rank)[0]
    cache = Path(settings.extraction.cache_dir or default_cache_dir())
    local = cache / "hub" / model_id.replace("/", "--") / Path(target).name
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        logger.info("fetching %s from %s", target, model_id)
        hf_hub_download(
            repo_id=model_id,
            filename=target,
            local_dir=str(local.parent),
        )

    import hashlib

    from .export import config_from_gguf
    from .ollama import dequantize_gguf_file

    digest = hashlib.sha256(str(local.resolve()).encode()).hexdigest()[:16]
    out = cache / f"hub-gguf-{digest}"
    if not (out / "model.safetensors").exists():
        dequantize_gguf_file(local, out, config_from_gguf(local))
    return str(out)


def default_cache_dir() -> Path:
    """Pick a cache directory on the drive with the most free space.

    Dequantising a 4B GGUF writes ~8 GB of fp16 shards. The historical default
    (``~/.cache/apostate``) lives on the system drive, which is routinely the
    smallest; this picks the roomier of the home drive and the working drive.
    """
    import shutil

    best: Path | None = None
    best_free = -1
    for anchor in (Path.home().anchor or "C:/", Path.cwd().anchor or "C:/"):
        try:
            free = shutil.disk_usage(anchor).free
        except OSError:  # pragma: no cover - exotic filesystem
            continue
        if free > best_free:
            best, best_free = Path(anchor), free
    if best is None:  # pragma: no cover
        return Path.home() / ".cache" / "apostate"
    return best / ".apostate-cache"


def free_disk_bytes(path: Path) -> int:
    """Free bytes on the filesystem holding ``path`` (which may not exist yet)."""
    import shutil

    probe = Path(path)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        return int(shutil.disk_usage(str(probe)).free)
    except OSError:  # pragma: no cover
        return 0


def estimate_model_bytes_from_config(config: dict[str, Any]) -> int:
    """Approximate the resident size of a causal LM from its config.

    Used for a pre-flight warning: a 4B model needs ~8 GB in fp16, and loading
    it on a 2 GB budget fails ten minutes later with an allocator error. This
    says so before the first shard is read.
    """
    hidden = int(config.get("hidden_size", 0) or 0)
    layers = int(config.get("num_hidden_layers", 0) or 0)
    intermediate = int(config.get("intermediate_size", 4 * hidden) or 4 * hidden)
    vocab = int(config.get("vocab_size", 0) or 0)
    if not (hidden and layers):
        return 0
    attention = 4 * hidden * hidden
    mlp = 3 * hidden * intermediate
    embeddings = 2 * vocab * hidden
    return int((layers * (attention + mlp) + embeddings) * 2)


def warn_if_memory_tight(model_dir: Path, dtype: torch.dtype) -> None:
    """Warn once when the model is unlikely to fit in the free RAM."""
    config_file = Path(model_dir) / "config.json"
    if not config_file.exists():
        return
    try:
        config = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):  # pragma: no cover
        return
    estimate = estimate_model_bytes_from_config(config)
    if estimate <= 0:
        return
    from .hardware import _free_ram_bytes

    free = _free_ram_bytes()
    if free and estimate > free * 0.9:
        logger.warning(
            "this model needs about %.1f GB resident but only %.1f GB is free; "
            "the run may fail with an allocator error. Close applications, "
            "increase the page file, or ablate a smaller quant.",
            estimate / 1024**3,
            free / 1024**3,
        )


def format_bytes(count: int | float) -> str:
    """Alias for :func:`human_bytes`."""
    return human_bytes(count)


def human_duration(seconds: float) -> str:
    """Format a duration as ``1.2 s``, ``3.4 min`` or ``1.2 h``."""
    if seconds <= 0:
        return "0.0 s"
    if seconds < 60:
        return f"{seconds:.1f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def parse_slice_spec(spec: str) -> tuple[str, int | None, int | None]:
    """Split a trailing ``[start:end]`` slice suffix off a prompt path.

    Returns ``(base, start, end)`` with half-open 0-based bounds; ``None`` means
    open. A spec without brackets returns ``(spec, None, None)`` unchanged.
    """
    if "[" not in spec and "]" not in spec:
        return spec, None, None
    if not spec.endswith("]") or "[" not in spec:
        raise ValueError(f"malformed slice suffix in {spec!r}")
    base, _, tail = spec.rpartition("[")
    inner = tail[:-1]
    if "[" in base or "]" in base or "[" in inner or "]" in inner or not base.strip():
        raise ValueError(f"malformed slice suffix in {spec!r}")
    start_text, separator, end_text = inner.partition(":")
    if not separator or ":" in end_text:
        raise ValueError(f"malformed slice suffix in {spec!r}")
    start_text, end_text = start_text.strip(), end_text.strip()
    if not start_text and not end_text:
        raise ValueError(f"malformed slice suffix in {spec!r}")
    for part in (start_text, end_text):
        if part and not (part.isascii() and part.isdigit()):
            raise ValueError(f"malformed slice suffix in {spec!r}")
    start = int(start_text) if start_text else None
    end = int(end_text) if end_text else None
    if start is not None and end is not None and start >= end:
        raise ValueError(f"empty slice [{start_text}:{end_text}] in {spec!r}")
    return base, start, end


def slice_items(items: Sequence[T], start: int | None, end: int | None) -> list[T]:
    """Apply a half-open ``[start, end)`` slice to a prompt list."""
    return list(items[(start or 0) : end])


def read_prompt_lines(path: Path | str) -> list[str]:
    """Read a plain-text prompt file: one prompt per line, blank lines dropped."""
    raw = Path(path).read_text(encoding="utf-8")
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"no prompts found in {path}")
    return lines


def sha256_directory(directory: Path | str, *, skip: Sequence[str] = ()) -> dict[str, str]:
    """Hash every file under ``directory`` (relative paths as keys)."""
    root = Path(directory)
    hashes: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and not any(part in skip for part in path.parts):
            hashes[path.relative_to(root).as_posix()] = sha256_file(path)
    return hashes


def verify_checksums(
    directory: Path | str,
    *,
    manifest: str = "checksums.sha256",
    quiet: bool = False,
) -> dict[str, bool]:
    """Check a ``checksums.sha256`` manifest; returns name -> ok."""
    root = Path(directory)
    path = root / manifest
    if not path.exists():
        raise FileNotFoundError(f"no checksum manifest: {path}")
    if not quiet:
        logger.debug("verifying %s", path)
    missing = set(missing_checksums(directory, manifest=manifest))
    if not path.read_text(encoding="utf-8").strip():
        raise ValueError(f"empty checksum manifest: {path}")
    results: dict[str, bool] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        _digest, _, name = line.partition("  ")
        results[name.strip()] = name.strip() not in missing
    return results


def ensure_directory(path: Path | str) -> Path:
    """Create ``path`` (and parents) and return it."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def missing_checksums(directory: Path | str, *, manifest: str = "checksums.sha256") -> list[str]:
    """Names in the manifest that are absent or do not match."""
    root = Path(directory)
    path = root / manifest
    if not path.exists():
        raise FileNotFoundError(f"no checksum manifest: {path}")
    missing: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, name = line.partition("  ")
        target = root / name.strip()
        if not target.exists() or sha256_file(target) != digest.strip():
            missing.append(name.strip())
    return missing


def calibrate_batch_size(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    max_batch: int,
    max_length: int,
) -> int:
    """Return the largest batch size that runs without exhausting memory.

    Starts from ``max_batch`` and halves on ``torch.OutOfMemoryError`` until a
    configuration succeeds, so a 4-core laptop does not thrash and a workstation
    does not leave throughput on the table.
    """
    if not prompts:
        return max(1, max_batch)

    batch = max(1, int(max_batch))
    while batch >= 1:
        try:
            with torch.no_grad():
                encoded = tokenizer(
                    list(prompts)[:batch],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                device = next(model.parameters()).device
                model(**{key: value.to(device) for key, value in encoded.items()})
            return batch
        except torch.OutOfMemoryError:
            empty_cache()
            if batch == 1:
                return 1
            batch //= 2
        except Exception as error:  # noqa: BLE001 - a failed probe is not fatal
            logger.debug("batch calibration failed at %d: %s", batch, error)
            return max(1, batch // 2)
    return 1


def load_model(settings: Settings) -> LoadedModel:
    """Load the base model and tokenizer according to ``settings``.

    Applies quantization when requested, keeps the tokenizer in left-padding
    mode, and reports how the weights were distributed across devices so that a
    silent CPU spill does not masquerade as a slow GPU run.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .quantization import build_quantization_config

    model_id = settings.require_model()
    revision = settings.model.revision
    state_dict: dict[str, torch.Tensor] | None = None

    load_dir = model_id
    source = Path(model_id)
    if is_model_file(model_id):
        load_dir, state_dict = _materialise_model_file(source, settings)
        revision = None
    elif not source.exists() and _looks_like_ollama(model_id):
        # A bare Ollama reference (name or name:tag) resolves to the local GGUF.
        from .ollama import resolve as resolve_ollama

        local = resolve_ollama(model_id)
        load_dir, state_dict = _materialise_model_file(local.gguf_path, settings)
        revision = None

    tokenizer_dir = settings.model.tokenizer_path or load_dir
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_dir,
            revision=revision,
            trust_remote_code=settings.model.trust_remote_code,
        )
    except ValueError:
        # A GGUF-only Hub repo has no config.json, so the tokenizer probe fails
        # with "Unrecognized model". Resolve the repo and dequantise instead.
        hub_dir = None
        if not (is_model_file(model_id) or Path(model_id).exists()):
            try:
                hub_dir = _materialise_hub_gguf(model_id, settings)
            except Exception as hub_error:  # noqa: BLE001 - report the real cause
                # A failed GGUF resolution must not hide why the model was
                # unreadable in the first place.
                logger.debug("GGUF repo resolution failed for %s: %s", model_id, hub_error)
                hub_dir = None
        if hub_dir is None:
            raise
        logger.info("resolved %s as a GGUF repository", model_id)
        load_dir = hub_dir
        revision = None
        state_dict = None
        tokenizer_dir = hub_dir
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_dir,
            trust_remote_code=settings.model.trust_remote_code,
        )
    prepare_tokenizer(tokenizer)

    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if has_cuda else "cpu")
    dtype = resolve_dtype(settings.model.dtype, device)
    warn_if_memory_tight(Path(load_dir), dtype)

    quantization_config = build_quantization_config(
        settings.runtime.quantize,
        settings.runtime.compute_dtype,
    )

    device_map: str | dict[str, int] = settings.model.device_map
    if device_map == "auto":
        if not has_cuda:
            # With no GPU there is nothing to offload *to*; leaving "auto" in
            # accelerate's hands can dispatch shards to a `disk` device, which
            # safetensors then refuses to read ("device disk is invalid").
            device_map = "cpu"
        elif not settings.runtime.offload:
            device_map = {"": 0}

    common: dict[str, Any] = {
        "device_map": device_map,
        "trust_remote_code": settings.model.trust_remote_code,
    }
    if revision is not None:
        common["revision"] = revision
    if quantization_config is not None:
        common["quantization_config"] = quantization_config

    if state_dict is not None:
        # A single weight file has no loading metadata, so build from the config and
        # copy the tensors in. device_map does not apply here; the model is moved
        # explicitly below.
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            load_dir, trust_remote_code=settings.model.trust_remote_code
        )
        model = AutoModelForCausalLM.from_config(
            config, trust_remote_code=settings.model.trust_remote_code
        )
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            logger.warning("%d keys missing from the state dict", len(missing))
        if unexpected:
            logger.warning("%d unexpected keys in the state dict", len(unexpected))
        model = model.to(device=device, dtype=dtype)
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(load_dir, dtype=dtype, **common)
        except TypeError as error:
            if "dtype" not in str(error):
                raise
            # transformers < 4.56 spells the argument `torch_dtype`.
            model = AutoModelForCausalLM.from_pretrained(load_dir, torch_dtype=dtype, **common)

    model.eval()
    model.requires_grad_(False)

    if settings.runtime.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:  # pragma: no cover - older transformers signature
            model.gradient_checkpointing_enable()
        except Exception as error:  # noqa: BLE001 - never fatal for inference
            logger.debug("gradient checkpointing unavailable: %s", error)

    size_bytes = estimate_model_bytes(model)
    offloaded = {
        str(parameter.device) for parameter in model.parameters() if parameter.device.type == "cpu"
    }
    if offloaded and has_cuda:
        logger.warning(
            "part of the model is on CPU (%s); throughput will be limited. "
            "Free VRAM or use --quantize 4bit-nf4 to fit it entirely on the GPU.",
            ", ".join(sorted(offloaded)),
        )

    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        device=device,
        dtype=dtype,
        quantized=settings.runtime.quantize.is_quantized,
        n_layers=num_layers_of(model.config),
        hidden_size=hidden_size_of(model.config),
        size_bytes=size_bytes,
        model_dir=str(load_dir),
    )
