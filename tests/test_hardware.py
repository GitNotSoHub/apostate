"""Hardware analytics: detection, tiering and profile application."""

from __future__ import annotations

import pytest
from apostate.config import (
    EvaluationConfig,
    ExtractionConfig,
    ModelConfig,
    RuntimeConfig,
    SearchConfig,
    Settings,
)
from apostate.hardware import (
    HardwareProfile,
    apply_profile,
    describe_profile,
    detect_hardware,
    profile_from_mapping,
)

BASE = HardwareProfile(
    cpu_count=8,
    cpu_threads=4,
    cpu_brand="test cpu",
    platform="test",
    total_ram_bytes=8 * 1024**3,
    free_ram_bytes=4 * 1024**3,
    has_cuda=False,
    gpu_name=None,
    total_vram_bytes=0,
    free_vram_bytes=0,
    unified_memory=False,
    tier="low",
    dtype="float32",
    device_map="cpu",
    compute_dtype="float32",
    batch_size=1,
    extraction_batch_size=1,
    max_length=1024,
    ppl_max_length=256,
    ppl_stride=128,
    gradient_checkpointing=False,
    offload=False,
    max_iterations=6,
    gguf_quantization="Q5_K_M",
)


def test_detection_returns_a_complete_profile() -> None:
    profile = detect_hardware()
    assert profile.cpu_count >= 1
    assert profile.tier in {"low", "mid", "high"}
    assert profile.device_map in {"cpu", "auto"}
    assert profile.batch_size >= 1
    assert profile.notes


def test_forced_tier_is_honoured() -> None:
    assert detect_hardware(forced_tier="high").tier == "high"


def test_an_unknown_tier_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown tier"):
        detect_hardware(forced_tier="enormous")


def test_summary_rows_cover_the_machine() -> None:
    rows = dict(BASE.summary_rows())
    assert "cpu" in rows and "ram" in rows and "tier" in rows


def test_describe_profile_is_one_line() -> None:
    text = describe_profile(BASE)
    assert "low" in text and "ram" in text


def test_to_dict_round_trips() -> None:
    assert profile_from_mapping(BASE.to_dict()) == BASE


def test_apply_profile_fills_only_defaults() -> None:
    settings = Settings()
    updated = apply_profile(settings, BASE)
    assert updated.model.device_map == "cpu"
    assert updated.runtime.offload is False
    assert updated.extraction.batch_size == 1
    assert updated.evaluation.batch_size == 1
    assert updated.search.max_iterations == 6


def test_apply_profile_respects_explicit_values() -> None:
    settings = Settings(
        model=ModelConfig(device_map="cuda:1", dtype="float16"),
        extraction=ExtractionConfig(batch_size=16, max_length=4096),
        evaluation=EvaluationConfig(batch_size=32, ppl_max_length=1024),
        search=SearchConfig(max_iterations=3),
        runtime=RuntimeConfig(offload=True, gradient_checkpointing=True),
    )
    updated = apply_profile(settings, BASE)
    assert updated.model.device_map == "cuda:1"
    assert updated.model.dtype == "float16"
    assert updated.extraction.batch_size == 16
    assert updated.extraction.max_length == 4096
    assert updated.evaluation.batch_size == 32
    assert updated.evaluation.ppl_max_length == 1024
    assert updated.search.max_iterations == 3
    assert updated.runtime.offload is True


def test_auto_can_be_disabled() -> None:
    settings = Settings(hardware={"auto": False})
    assert apply_profile(settings, BASE) is settings


def test_a_high_tier_profile_uses_bigger_batches() -> None:
    high = BASE.to_dict()
    high.update({"tier": "high", "batch_size": 4, "extraction_batch_size": 4})
    profile = profile_from_mapping(high)
    updated = apply_profile(Settings(), profile)
    assert updated.evaluation.batch_size == 4
    assert updated.extraction.batch_size == 4
