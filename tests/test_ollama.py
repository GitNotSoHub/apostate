"""Ollama store discovery and GGUF dequantisation.

The store layout is faked on disk — manifests plus content-addressed blobs — which is
exactly what Ollama writes, so discovery is tested against the real format.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from apostate import ollama as ollama_module
from apostate.ollama import (
    OllamaError,
    export_to_hf,
    list_models,
    map_tensor_name,
    models_dir,
    resolve,
)


def _write_store(root: Path, *, with_weights: bool = True) -> Path:
    manifests = root / "manifests" / "registry.ollama.ai" / "library" / "demo"
    manifests.mkdir(parents=True, exist_ok=True)
    blobs = root / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)

    digest = "sha256:" + "a" * 64
    blob = blobs / digest.replace(":", "-")
    blob.write_bytes(b"gguf-weights" * 100)

    layers: list[dict[str, Any]] = [
        {
            "mediaType": "application/vnd.ollama.image.template",
            "digest": "sha256:" + "b" * 64,
            "size": 10,
        },
        {
            "mediaType": "application/vnd.ollama.image.system",
            "digest": "sha256:" + "c" * 64,
            "size": 10,
        },
        {
            "mediaType": "application/vnd.ollama.image.params",
            "digest": "sha256:" + "d" * 64,
            "size": 10,
        },
    ]
    if with_weights:
        layers.append(
            {
                "mediaType": "application/vnd.ollama.image.model",
                "digest": digest,
                "size": blob.stat().st_size,
            }
        )

    for layer in layers:
        target = blobs / layer["digest"].replace(":", "-")
        if layer["mediaType"].endswith("template"):
            target.write_text("{{ .Prompt }}", encoding="utf-8")
        elif layer["mediaType"].endswith("system"):
            target.write_text("be terse", encoding="utf-8")
        elif layer["mediaType"].endswith("params"):
            target.write_text("temperature 0.5\n", encoding="utf-8")

    manifest = manifests / "latest"
    manifest.write_text(json.dumps({"schemaVersion": 2, "layers": layers}), encoding="utf-8")
    return root


@pytest.fixture()
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = _write_store(tmp_path / "models")
    monkeypatch.setenv("OLLAMA_MODELS", str(root))
    return root


def test_models_dir_honours_the_environment(store: Path) -> None:
    assert models_dir() == store


def test_list_models_finds_the_manifest(store: Path) -> None:
    found = list_models()
    assert len(found) == 1
    assert found[0].reference == "demo:latest"
    assert found[0].gguf_path.exists()
    assert found[0].template == "{{ .Prompt }}"
    assert found[0].system == "be terse"
    assert found[0].parameters == {"temperature": "0.5"}


def test_resolve_finds_the_model(store: Path) -> None:
    model = resolve("demo")
    assert model.tag == "latest"
    assert model.size_bytes > 0


def test_resolve_reports_an_unknown_model(store: Path) -> None:
    with pytest.raises(OllamaError, match="not in the Ollama store"):
        resolve("absent")


def test_a_missing_store_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "nothing"))
    with pytest.raises(OllamaError, match="no Ollama model store"):
        resolve("demo")


def test_a_manifest_without_weights_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _write_store(tmp_path / "models", with_weights=False)
    monkeypatch.setenv("OLLAMA_MODELS", str(root))
    assert list_models() == []


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("token_embd.weight", "model.embed_tokens.weight"),
        ("output_norm.weight", "model.norm.weight"),
        ("output.weight", "lm_head.weight"),
        ("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight"),
        ("blk.12.ffn_down.weight", "model.layers.12.mlp.down_proj.weight"),
        ("blk.3.attn_norm.weight", "model.layers.3.input_layernorm.weight"),
        ("rotary_emb.inv_freq", None),
    ],
)
def test_tensor_name_mapping(name: str, expected: str | None) -> None:
    assert map_tensor_name(name) == expected


class _FakeTensor:
    def __init__(self, name: str, data: np.ndarray) -> None:
        self.name = name
        self.data = data
        self.tensor_type = 0


class _FakeReader:
    def __init__(self, path: str) -> None:
        self.tensors = [
            _FakeTensor("token_embd.weight", np.ones((2, 2), dtype=np.float32)),
            _FakeTensor("blk.0.attn_q.weight", np.zeros((2, 2), dtype=np.float32)),
            _FakeTensor("rotary_emb.inv_freq", np.zeros((2,), dtype=np.float32)),
        ]


def test_export_to_hf_writes_mapped_tensors(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = type(
        "M", (), {"GGUFReader": _FakeReader, "dequantize": staticmethod(lambda data, _t: data)}
    )
    monkeypatch.setitem(__import__("sys").modules, "gguf", fake)

    model = resolve("demo")
    out = export_to_hf(model, tmp_path / "hf", {"model_type": "llama"})

    from safetensors.numpy import load_file

    tensors = load_file(str(out / "model.safetensors"))
    assert set(tensors) == {"model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight"}
    # dequantised checkpoints are stored in float16 to halve peak memory
    assert all(value.dtype == np.float16 for value in tensors.values())
    assert json.loads((out / "config.json").read_text(encoding="utf-8")) == {
        "model_type": "llama",
        "dtype": "float16",
    }


def test_export_to_hf_needs_gguf(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(__import__("sys").modules, "gguf", None)
    with pytest.raises(OllamaError, match="gguf"):
        export_to_hf(resolve("demo"), tmp_path / "hf", {})


def test_describe_model_mentions_the_reference(store: Path) -> None:
    assert "demo:latest" in ollama_module.describe_model(resolve("demo"))


# ---------------------------------------------------------------------------
# CLI surface
# ---------------------------------------------------------------------------


def test_list_ollama_needs_no_model(store: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    result = CliRunner().invoke(cli, ["--list-ollama"])
    assert result.exit_code == 0, result.output
    assert "demo:latest" in result.output


def test_ollama_model_without_a_config_is_refused(
    store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Ollama model is the input, so --model must not be required."""
    from apostate.cli import cli
    from click.testing import CliRunner

    result = CliRunner().invoke(cli, ["--ollama-model", "demo", "--yes"])
    assert result.exit_code == 1
    assert "--model is required" not in result.output
    assert "--ollama-config" in result.output
