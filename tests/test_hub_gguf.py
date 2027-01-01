"""A Hub repository that only publishes GGUF quants must be usable directly."""

from __future__ import annotations

from pathlib import Path

import pytest
from apostate import utils as utils_module
from apostate.config import ModelConfig, RuntimeConfig, Settings


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        model=ModelConfig(id="org/name-GGUF", device_map="cpu", dtype="float32"),
        runtime=RuntimeConfig(gradient_checkpointing=False, offload=False),
        extraction={"cache_dir": str(tmp_path / "cache")},
    )


def _tiny_gguf(tmp_path: Path) -> Path:
    from apostate.config import GGUFQuantization
    from apostate.export import GgufToolchain, convert_to_gguf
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
    return convert_to_gguf(
        source,
        tmp_path / "model.gguf",
        quantization=GGUFQuantization.F16,
        toolchain=GgufToolchain(converter=None, quantize=None),
    )


def test_a_gguf_only_repo_is_resolved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gguf = _tiny_gguf(tmp_path)
    settings = _settings(tmp_path)

    class FakeApi:
        def list_repo_files(self, repo_id: str) -> list[str]:
            assert repo_id == "org/name-GGUF"
            return ["model.Q4_K_M.gguf", "README.md"]

    def fake_download(*, repo_id: str, filename: str, local_dir: str) -> str:
        target = Path(local_dir) / Path(filename).name
        target.write_bytes(gguf.read_bytes())
        return str(target)

    monkeypatch.setattr("huggingface_hub.HfApi", lambda *a, **k: FakeApi())
    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)

    load_dir = utils_module._materialise_hub_gguf("org/name-GGUF", settings)
    assert load_dir is not None
    assert (Path(load_dir) / "config.json").exists()
    assert (Path(load_dir) / "model.safetensors").exists()


def test_a_repo_with_a_config_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeApi:
        def list_repo_files(self, repo_id: str) -> list[str]:
            return ["config.json", "model.gguf"]

    monkeypatch.setattr("huggingface_hub.HfApi", lambda *a, **k: FakeApi())
    assert utils_module._materialise_hub_gguf("org/name", _settings(tmp_path)) is None


def test_a_repo_without_gguf_is_left_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeApi:
        def list_repo_files(self, repo_id: str) -> list[str]:
            return ["config.json", "model.safetensors"]

    monkeypatch.setattr("huggingface_hub.HfApi", lambda *a, **k: FakeApi())
    assert utils_module._materialise_hub_gguf("org/name", _settings(tmp_path)) is None


def test_an_unreachable_repo_is_left_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeApi:
        def list_repo_files(self, repo_id: str) -> list[str]:
            raise OSError("offline")

    monkeypatch.setattr("huggingface_hub.HfApi", lambda *a, **k: FakeApi())
    assert utils_module._materialise_hub_gguf("org/name", _settings(tmp_path)) is None
