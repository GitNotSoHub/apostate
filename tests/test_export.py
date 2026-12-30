"""GGUF export and the Ollama Modelfile.

The llama.cpp toolchain is external, so these tests inject a fake one: the property
under test is the contract — which command is built, when it raises, and what the
Modelfile contains — not llama.cpp's own arithmetic.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from apostate.config import GGUFQuantization
from apostate.export import (
    ExportError,
    GgufToolchain,
    ModelfileContext,
    convert_to_gguf,
    estimate_gguf_bytes,
    find_toolchain,
    render_modelfile,
    write_modelfile,
)


def _model_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "model"
    directory.mkdir()
    (directory / "config.json").write_text("{}", encoding="utf-8")
    return directory


def test_modelfile_contains_every_instruction() -> None:
    text = render_modelfile(
        ModelfileContext(
            model_name="demo",
            gguf_path="model.gguf",
            system_prompt="be terse",
            template="user: {{ .Prompt }}",
            temperature=0.3,
            top_p=0.8,
            num_ctx=2048,
            num_gpu=1,
            stop=("</s>",),
        )
    )
    assert text.startswith("FROM model.gguf\n")
    assert 'TEMPLATE """' in text and "user: {{ .Prompt }}" in text
    assert 'SYSTEM """' in text and "be terse" in text
    assert "PARAMETER temperature 0.3" in text
    assert "PARAMETER top_p 0.8" in text
    assert "PARAMETER num_ctx 2048" in text
    assert "PARAMETER num_gpu 1" in text
    assert "PARAMETER stop </s>" in text
    assert text.endswith("LICENSE MIT\n")


def test_modelfile_is_deterministic() -> None:
    context = ModelfileContext(model_name="demo", gguf_path="model.gguf")
    assert render_modelfile(context) == render_modelfile(context)


def test_write_modelfile_creates_the_file(tmp_path: Path) -> None:
    target = write_modelfile(
        tmp_path / "nested" / "Modelfile",
        ModelfileContext(model_name="demo", gguf_path="model.gguf"),
    )
    assert target.exists()
    assert target.read_text(encoding="utf-8").startswith("FROM model.gguf")


def test_a_missing_toolchain_is_reported(tmp_path: Path) -> None:
    # A quantised export cannot use the pure-Python fallback, so the missing
    # converter is reported instead.
    chain = GgufToolchain(converter=None, quantize=None)
    with pytest.raises(ExportError, match=r"convert_hf_to_gguf\.py"):
        convert_to_gguf(
            _model_dir(tmp_path),
            tmp_path / "model.gguf",
            quantization=GGUFQuantization.Q4_K_S,
            toolchain=chain,
        )


def test_quantisation_without_the_binary_is_reported(tmp_path: Path) -> None:
    chain = GgufToolchain(converter=Path("converter.py"), quantize=None)
    with pytest.raises(ExportError, match=r"llama-quantize"):
        convert_to_gguf(
            _model_dir(tmp_path),
            tmp_path / "model.gguf",
            quantization=GGUFQuantization.Q4_K_M,
            toolchain=chain,
        )


def test_a_dry_run_builds_the_command_without_running(tmp_path: Path) -> None:
    chain = GgufToolchain(converter=Path("converter.py"), quantize=None)
    target = convert_to_gguf(
        _model_dir(tmp_path),
        tmp_path / "model.gguf",
        quantization=GGUFQuantization.F16,
        toolchain=chain,
        dry_run=True,
    )
    assert target == tmp_path / "model.gguf"


def test_a_directory_without_config_is_refused(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ExportError, match=r"config\.json"):
        convert_to_gguf(empty, tmp_path / "model.gguf", dry_run=True)


def test_size_estimate_scales_with_quantisation() -> None:
    n = 1_000_000
    assert estimate_gguf_bytes(n, GGUFQuantization.Q4_K_M) < estimate_gguf_bytes(
        n, GGUFQuantization.F16
    )
    assert estimate_gguf_bytes(n, GGUFQuantization.F32) > estimate_gguf_bytes(
        n, GGUFQuantization.Q8_0
    )


def test_toolchain_honours_the_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    converter = tmp_path / "convert_hf_to_gguf.py"
    converter.write_text("", encoding="utf-8")
    quantize = tmp_path / "llama-quantize"
    quantize.write_text("", encoding="utf-8")
    monkeypatch.setenv("APOSTATE_GGUF_CONVERTER", str(converter))
    monkeypatch.setenv("APOSTATE_LLAMA_QUANTIZE", str(quantize))

    chain = find_toolchain()
    assert chain.converter == converter
    assert chain.quantize == quantize
    assert chain.complete


def test_a_broken_environment_path_is_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("APOSTATE_GGUF_CONVERTER", str(tmp_path / "missing.py"))
    chain = find_toolchain()
    assert chain.converter is None
    assert any("does not exist" in note for note in chain.notes)


# ---------------------------------------------------------------------------
# Pure-Python fallback writer (no llama.cpp required)
# ---------------------------------------------------------------------------


def _tiny_llama(tmp_path: Path) -> Path:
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
    return directory


def test_the_fallback_writes_a_real_gguf(tmp_path: Path) -> None:
    from gguf import GGUFReader

    source = _tiny_llama(tmp_path)
    target = tmp_path / "model.gguf"
    result = convert_to_gguf(
        source,
        target,
        quantization=GGUFQuantization.F16,
        toolchain=GgufToolchain(converter=None, quantize=None),
    )
    assert result.exists() and result.stat().st_size > 0
    reader = GGUFReader(str(result))
    assert len(reader.tensors) > 0


def test_the_fallback_refuses_a_non_llama_architecture(tmp_path: Path) -> None:
    source = _model_dir(tmp_path)
    (source / "config.json").write_text('{"architectures": ["GPT2LMHeadModel"]}', encoding="utf-8")
    with pytest.raises(ExportError, match="llama/qwen"):
        convert_to_gguf(
            source,
            tmp_path / "model.gguf",
            quantization=GGUFQuantization.F16,
            toolchain=GgufToolchain(converter=None, quantize=None),
        )


@pytest.mark.parametrize(
    ("hf", "gguf"),
    [
        ("model.layers.0.self_attn.q_proj.weight", "blk.0.attn_q.weight"),
        ("model.layers.3.mlp.up_proj.weight", "blk.3.ffn_up.weight"),
        ("model.layers.1.post_attention_layernorm.weight", "blk.1.ffn_norm.weight"),
        ("model.embed_tokens.weight", "token_embd.weight"),
    ],
)
def test_hf_to_gguf_mapping(hf: str, gguf: str) -> None:
    from apostate.export import map_hf_to_gguf

    assert map_hf_to_gguf(hf) == gguf


def test_a_config_is_derived_from_gguf_metadata(tmp_path: Path) -> None:
    from apostate.export import config_from_gguf

    source = _tiny_llama(tmp_path)
    gguf = convert_to_gguf(
        source,
        tmp_path / "cfg.gguf",
        quantization=GGUFQuantization.F16,
        toolchain=GgufToolchain(converter=None, quantize=None),
    )
    config = config_from_gguf(gguf)
    assert config["architectures"] == ["LlamaForCausalLM"]
    assert config["model_type"] == "llama"
    assert config["num_hidden_layers"] == 2
    assert config["hidden_size"] == 32
    assert config["num_attention_heads"] == 4
    assert config["num_key_value_heads"] == 2


def test_a_non_gguf_is_refused(tmp_path: Path) -> None:
    from apostate.export import config_from_gguf

    fake = tmp_path / "fake.gguf"
    fake.write_bytes(b"nope")
    with pytest.raises(ExportError):
        config_from_gguf(fake)


# ---------------------------------------------------------------------------
# Pure-Python quantised export (Q4_K_M without llama.cpp)
# ---------------------------------------------------------------------------


def test_q4_k_m_is_written_without_llama_cpp(tmp_path: Path) -> None:
    from gguf import GGUFReader

    source = _tiny_llama(tmp_path)
    target = tmp_path / "q4km.gguf"
    result = convert_to_gguf(
        source,
        target,
        quantization=GGUFQuantization.Q4_K_M,
        toolchain=GgufToolchain(converter=None, quantize=None),
    )
    assert result.exists() and result.stat().st_size > 0
    assert result.read_bytes()[:4] == b"GGUF"
    reader = GGUFReader(str(result))
    assert len(reader.tensors) > 0


def test_q4_k_m_round_trips_approximately(tmp_path: Path) -> None:
    """Dequantising the quantised file must land near the original weights."""
    import numpy as np
    from gguf import GGUFReader, dequantize

    source = _tiny_llama(tmp_path)
    original = convert_to_gguf(
        source,
        tmp_path / "f16.gguf",
        quantization=GGUFQuantization.F16,
        toolchain=GgufToolchain(converter=None, quantize=None),
    )
    quantised = convert_to_gguf(
        source,
        tmp_path / "q4.gguf",
        quantization=GGUFQuantization.Q4_K_M,
        toolchain=GgufToolchain(converter=None, quantize=None),
    )

    def first_tensor(path: Path) -> np.ndarray:
        reader = GGUFReader(str(path))
        tensor = reader.tensors[0]
        return dequantize(tensor.data, tensor.tensor_type).astype(np.float32)

    a = first_tensor(original)
    b = first_tensor(quantised)
    assert a.shape == b.shape
    error = float(np.abs(a - b).mean())
    assert error < 0.1, f"mean dequantisation error too high: {error}"


def test_an_unsupported_quantisation_still_asks_for_llama_cpp(tmp_path: Path) -> None:
    source = _tiny_llama(tmp_path)
    with pytest.raises(ExportError):
        convert_to_gguf(
            source,
            tmp_path / "x.gguf",
            quantization=GGUFQuantization.Q4_K_S,
            toolchain=GgufToolchain(converter=None, quantize=None),
        )
