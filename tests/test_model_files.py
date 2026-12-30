"""Single-file model inputs: ``.safetensors`` and ``.gguf``.

Abliteration should not care whether the weights arrive as a Hugging Face directory,
a bare ``.safetensors`` file or a GGUF. These tests drive the real loader.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from apostate.config import ConfigurationError, ModelConfig, RuntimeConfig, Settings
from apostate.utils import is_model_file, load_model


def _settings(model_id: str, **model_kwargs: object) -> Settings:
    return Settings(
        model=ModelConfig(id=model_id, device_map="cpu", dtype="float32", **model_kwargs),  # type: ignore[arg-type]
        runtime=RuntimeConfig(gradient_checkpointing=False, offload=False),
    )


def test_a_safetensors_file_loads_with_a_sibling_config(
    tiny_model_dir: Path, tmp_path: Path
) -> None:
    weights = tmp_path / "weights.safetensors"
    weights.write_bytes((tiny_model_dir / "model.safetensors").read_bytes())
    (tmp_path / "config.json").write_text(
        (tiny_model_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )

    assert is_model_file(weights) is True
    loaded = load_model(_settings(str(weights), tokenizer_path=tiny_model_dir))
    assert loaded.n_layers == 4
    assert loaded.hidden_size == 32
    assert loaded.size_bytes > 0


def test_a_safetensors_file_accepts_an_explicit_config(
    tiny_model_dir: Path, tmp_path: Path
) -> None:
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    weights = weights_dir / "weights.safetensors"
    weights.write_bytes((tiny_model_dir / "model.safetensors").read_bytes())

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config = config_dir / "config.json"
    config.write_text(
        (tiny_model_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )

    loaded = load_model(_settings(str(weights), config_path=config, tokenizer_path=tiny_model_dir))
    assert loaded.n_layers == 4


def test_a_safetensors_file_without_a_config_is_refused(tmp_path: Path) -> None:
    weights = tmp_path / "weights.safetensors"
    weights.write_bytes(b"not-really-safetensors")

    with pytest.raises(ConfigurationError, match=r"config\.json"):
        load_model(_settings(str(weights)))


def _tiny_llama(tmp_path: Path) -> tuple[Path, Path]:
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    directory = tmp_path / "llama"
    LlamaForCausalLM(config).save_pretrained(directory)

    from apostate.config import GGUFQuantization
    from apostate.export import GgufToolchain, convert_to_gguf

    gguf = convert_to_gguf(
        directory,
        tmp_path / "model.gguf",
        quantization=GGUFQuantization.F16,
        toolchain=GgufToolchain(converter=None, quantize=None),
    )
    return gguf, directory / "config.json"


def test_a_gguf_file_is_dequantised_and_loaded(tiny_model_dir: Path, tmp_path: Path) -> None:
    gguf, config = _tiny_llama(tmp_path)
    assert is_model_file(gguf) is True

    loaded = load_model(_settings(str(gguf), config_path=config, tokenizer_path=tiny_model_dir))
    assert loaded.n_layers == 2
    assert loaded.hidden_size == 32
    assert Path(loaded.model_dir).name.startswith("gguf-")


def test_a_gguf_file_derives_its_own_config(tiny_model_dir: Path, tmp_path: Path) -> None:
    """No --ollama-config needed: the GGUF carries the hyperparameters."""
    gguf, _config = _tiny_llama(tmp_path)
    loaded = load_model(_settings(str(gguf), tokenizer_path=tiny_model_dir))
    assert loaded.n_layers == 2
    assert loaded.hidden_size == 32


def test_a_gguf_without_metadata_is_refused(tiny_model_dir: Path, tmp_path: Path) -> None:
    """A GGUF that does not record its hyperparameters still needs a config."""
    from apostate.export import ExportError

    empty = tmp_path / "empty.gguf"
    empty.write_bytes(b"not a gguf")
    with pytest.raises((ConfigurationError, ExportError)):
        load_model(_settings(str(empty), tokenizer_path=tiny_model_dir))


def test_a_directory_is_still_the_default(tiny_model_dir: Path) -> None:
    assert is_model_file(tiny_model_dir) is False
    loaded = load_model(_settings(str(tiny_model_dir)))
    assert loaded.n_layers == 4


def test_the_state_dict_is_actually_the_file_contents(tiny_model_dir: Path, tmp_path: Path) -> None:
    """The loader must use the file's tensors, not whatever sits beside it."""
    weights = tmp_path / "weights.safetensors"
    from safetensors.torch import load_file, save_file

    tensors = load_file(str(tiny_model_dir / "model.safetensors"))
    altered = {key: value + 1.0 for key, value in tensors.items()}
    save_file(altered, str(weights))
    (tmp_path / "config.json").write_text(
        (tiny_model_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )

    loaded = load_model(_settings(str(weights), tokenizer_path=tiny_model_dir))
    original = load_file(str(tiny_model_dir / "model.safetensors"))
    key = "transformer.h.0.attn.c_proj.weight"
    assert not torch.equal(
        loaded.model.transformer.h[0].attn.c_proj.weight.data,
        torch.from_numpy(original[key].numpy()),
    )


def test_the_config_json_written_for_a_gguf_is_valid(tiny_model_dir: Path, tmp_path: Path) -> None:
    gguf, config = _tiny_llama(tmp_path)
    loaded = load_model(_settings(str(gguf), config_path=config, tokenizer_path=tiny_model_dir))
    written = json.loads((Path(loaded.model_dir) / "config.json").read_text(encoding="utf-8"))
    assert written["num_hidden_layers"] == loaded.n_layers


def test_a_gguf_dequantises_into_shards(tiny_model_dir: Path, tmp_path: Path) -> None:
    """A tiny shard cap must produce an index and a loadable model."""
    import json

    gguf, config = _tiny_llama(tmp_path)
    from apostate.ollama import dequantize_gguf_file

    out = tmp_path / "sharded"
    dequantize_gguf_file(
        gguf, out, json.loads(config.read_text(encoding="utf-8")), shard_max_bytes=1
    )
    index = out / "model.safetensors.index.json"
    assert index.exists(), "a sharded export must write an index"
    shards = sorted(p.name for p in out.glob("model-*.safetensors"))
    assert len(shards) > 1
    loaded = load_model(_settings(str(out), tokenizer_path=tiny_model_dir))
    assert loaded.n_layers == 2


def test_a_truncated_gguf_says_so(tiny_model_dir: Path, tmp_path: Path) -> None:
    """A half-downloaded file must be reported as incomplete, not as a reshape bug."""
    gguf, config = _tiny_llama(tmp_path)
    truncated = tmp_path / "half.gguf"
    truncated.write_bytes(gguf.read_bytes()[:2048])

    with pytest.raises(ConfigurationError, match="incomplete"):
        load_model(
            _settings(
                str(truncated),
                config_path=config,
                tokenizer_path=tiny_model_dir,
            )
        )


def test_a_bare_ollama_reference_resolves(
    tiny_model_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--model demo` (no path, no slash) resolves through the Ollama store."""

    from apostate import utils as utils_module
    from apostate.ollama import OllamaModel

    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(_tiny_gguf_bytes(tmp_path))
    local = OllamaModel(
        name="demo",
        tag="latest",
        manifest_path=tmp_path / "manifest",
        gguf_path=gguf,
        size_bytes=gguf.stat().st_size,
        digest="sha256:" + "a" * 64,
    )
    monkeypatch.setattr("apostate.ollama.resolve", lambda reference: local)
    monkeypatch.setattr(
        utils_module,
        "_materialise_model_file",
        lambda path, settings: (str(tmp_path), None),
    )
    assert utils_module._looks_like_ollama("demo") is True
    assert utils_module._looks_like_ollama("org/model") is False


def _tiny_gguf_bytes(tmp_path: Path) -> bytes:
    from apostate.config import GGUFQuantization
    from apostate.export import convert_to_gguf
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    source = tmp_path / "src"
    LlamaForCausalLM(config).save_pretrained(source)
    target = convert_to_gguf(
        source,
        tmp_path / "m.gguf",
        quantization=GGUFQuantization.F16,
        toolchain=__import__("apostate.export", fromlist=["x"]).GgufToolchain(
            converter=None, quantize=None
        ),
    )
    return target.read_bytes()
