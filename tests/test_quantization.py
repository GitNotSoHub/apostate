"""Quantized ablation: dequantize → project → requantize, never in packed space.

bitsandbytes is CUDA-only and is not installed on the machine this suite was
developed on, so the quantizer is faked at the module boundary. That is the right
seam anyway: the property under test is the *order* of operations and the fact
that the projection never touches packed bytes, not bitsandbytes' own arithmetic.
"""

from __future__ import annotations

import importlib.machinery
import importlib.metadata
import sys
import types
from dataclasses import dataclass, field
from typing import Any

import pytest
import torch
from apostate.config import QuantizationMethod
from apostate.quantization import (
    QuantAblator,
    build_quantization_config,
    dequantize_weight,
    is_bitsandbytes_available,
    is_quantized_weight,
    quantization_note,
)
from torch import nn

# ---------------------------------------------------------------------------
# A fake bitsandbytes.functional
# ---------------------------------------------------------------------------


@dataclass
class FakeQuantState:
    """Stands in for bitsandbytes' `QuantState`."""

    values: torch.Tensor
    blocksize: int = 64
    compress_statistics: bool = True
    quant_type: str = "nf4"


@dataclass
class FakeQuantizer:
    """Records every call, so the order of operations is observable."""

    noise: float = 0.0
    calls: list[str] = field(default_factory=list)

    def dequantize_4bit(self, data: Any, state: FakeQuantState) -> torch.Tensor:
        self.calls.append("dequantize")
        return state.values.clone()

    def quantize_4bit(
        self,
        values: torch.Tensor,
        *,
        blocksize: int,
        compress_statistics: bool,
        quant_type: str,
    ) -> tuple[torch.Tensor, FakeQuantState]:
        self.calls.append("quantize")
        if self.noise:
            values = values + torch.randn_like(values) * self.noise
        return (
            # A real packed payload is a uint8 buffer; keeping the dtype honest
            # is what makes the "payload was replaced, not projected" check real.
            torch.zeros(1, dtype=torch.uint8),
            FakeQuantState(
                values=values.clone(),
                blocksize=blocksize,
                compress_statistics=compress_statistics,
                quant_type=quant_type,
            ),
        )


@pytest.fixture
def fake_bnb(monkeypatch: pytest.MonkeyPatch) -> FakeQuantizer:
    quantizer = FakeQuantizer()
    module = types.ModuleType("bitsandbytes.functional")
    # transformers probes `find_spec("bitsandbytes")` at import time, and a
    # module whose `__spec__` is None raises. A fake has to look loadable.
    module.__spec__ = importlib.machinery.ModuleSpec("bitsandbytes.functional", loader=None)
    module.dequantize_4bit = quantizer.dequantize_4bit  # type: ignore[attr-defined]
    module.quantize_4bit = quantizer.quantize_4bit  # type: ignore[attr-defined]
    parent = types.ModuleType("bitsandbytes")
    parent.__spec__ = importlib.machinery.ModuleSpec("bitsandbytes", loader=None)
    parent.functional = module  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "bitsandbytes", parent)
    monkeypatch.setitem(sys.modules, "bitsandbytes.functional", module)

    # `BitsAndBytesConfig` verifies the install through distribution metadata,
    # which a fake module does not have. Answer for bitsandbytes only.
    real_version = importlib.metadata.version

    def fake_version(name: str) -> str:
        if name == "bitsandbytes":
            return "0.44.0"
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", fake_version)
    return quantizer


def _quantized_linear(
    out_features: int, in_features: int, *, seed: int = 0
) -> tuple[nn.Linear, torch.Tensor]:
    """A module whose weight carries `quant_state`, plus its float values."""
    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(out_features, in_features, generator=generator)

    layer = nn.Linear(in_features, out_features, bias=False)
    # bitsandbytes replaces the parameter with a uint8 buffer carrying a
    # `quant_state`; `requires_grad=False` is what permits the integer dtype.
    layer.weight = nn.Parameter(torch.zeros(1, dtype=torch.uint8), requires_grad=False)
    layer.weight.quant_state = FakeQuantState(values=values)  # type: ignore[assignment]
    return layer, values


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def test_a_quantized_weight_is_detected_by_its_state() -> None:
    layer, _ = _quantized_linear(4, 4)
    assert is_quantized_weight(layer.weight) is True


def test_a_plain_float_weight_is_not_quantized() -> None:
    assert is_quantized_weight(nn.Linear(4, 4).weight) is False


def test_int8_with_scale_counts_as_quantized() -> None:
    weight = torch.zeros(4, 4, dtype=torch.int8)
    weight.SCB = torch.ones(1)  # type: ignore[attr-defined]
    assert is_quantized_weight(weight) is True


def test_dequantize_returns_float32(fake_bnb: FakeQuantizer) -> None:
    layer, values = _quantized_linear(4, 6)
    restored = dequantize_weight(layer.weight)
    assert restored.dtype is torch.float32
    assert torch.allclose(restored, values)


def test_dequantize_of_a_float_weight_is_a_copy(fake_bnb: FakeQuantizer) -> None:
    weight = nn.Linear(4, 6).weight
    restored = dequantize_weight(weight)
    assert restored.dtype is torch.float32
    assert torch.allclose(restored, weight.data)
    assert restored.data_ptr() != weight.data_ptr(), "a copy must not alias the weight"


# ---------------------------------------------------------------------------
# The ablation order
# ---------------------------------------------------------------------------


def test_ablation_dequantizes_projects_then_requantizes(fake_bnb: FakeQuantizer) -> None:
    layer, values = _quantized_linear(8, 8)
    direction = torch.zeros(8)
    direction[0] = 1.0

    delta = QuantAblator(verify=False).abliterate(layer, direction.unsqueeze(0), torch.ones(1), 1.0)

    assert fake_bnb.calls == ["dequantize", "quantize"], (
        "the projection must happen between a dequantize and a requantize"
    )
    # The requantized payload is the projected matrix, not the original. The
    # direction lives in the *output* space, so it is the first row that is
    # removed and every other row that must survive untouched.
    state = layer.weight.quant_state
    assert isinstance(state, FakeQuantState)
    assert torch.allclose(state.values[0], torch.zeros(8), atol=1e-6)
    assert torch.allclose(state.values[1:], values[1:], atol=1e-6)
    assert not torch.allclose(state.values, values)
    assert delta > 0.0


def test_ablation_preserves_the_quantization_scheme(fake_bnb: FakeQuantizer) -> None:
    """Requantizing must reuse the original blocksize and type, not invent one."""
    layer, _ = _quantized_linear(8, 8)
    original = layer.weight.quant_state
    original.blocksize = 32
    original.quant_type = "fp4"

    QuantAblator(verify=False).abliterate(layer, torch.eye(8)[:1], torch.ones(1), 0.5)

    state = layer.weight.quant_state
    assert state.blocksize == 32
    assert state.quant_type == "fp4"


def test_zero_strength_leaves_the_values_untouched(fake_bnb: FakeQuantizer) -> None:
    layer, values = _quantized_linear(8, 8)
    delta = QuantAblator(verify=False).abliterate(layer, torch.eye(8)[:1], torch.ones(1), 0.0)
    assert delta == 0.0
    assert torch.allclose(layer.weight.quant_state.values, values)


def test_the_packed_payload_is_replaced_not_projected(fake_bnb: FakeQuantizer) -> None:
    layer, values = _quantized_linear(8, 8)
    QuantAblator(verify=False).abliterate(layer, torch.eye(8)[:1], torch.ones(1), 1.0)
    # The payload is the quantizer's uint8 buffer, and the float values live in
    # `quant_state` — the projection never ran on packed bytes.
    assert layer.weight.data.dtype is torch.uint8
    assert isinstance(layer.weight.quant_state, FakeQuantState)
    assert not torch.allclose(layer.weight.quant_state.values, values)


def test_verification_rejects_a_lossy_requantization(fake_bnb: FakeQuantizer) -> None:
    fake_bnb.noise = 0.5
    layer, _ = _quantized_linear(8, 8)
    ablator = QuantAblator(verify=True, max_relative_error=0.01)

    with pytest.raises(RuntimeError, match="requantization error"):
        ablator.abliterate(layer, torch.eye(8)[:1], torch.ones(1), 1.0)


def test_verification_accepts_a_clean_roundtrip(fake_bnb: FakeQuantizer) -> None:
    layer, _ = _quantized_linear(8, 8)
    delta = QuantAblator(verify=True, max_relative_error=0.01).abliterate(
        layer, torch.eye(8)[:1], torch.ones(1), 1.0
    )
    assert delta > 0.0


def test_ablating_a_float_module_is_refused(fake_bnb: FakeQuantizer) -> None:
    with pytest.raises(ValueError, match="not quantized"):
        QuantAblator().abliterate(nn.Linear(4, 4), torch.eye(4)[:1], torch.ones(1), 1.0)


def test_supports_reports_per_module(fake_bnb: FakeQuantizer) -> None:
    quantized, _ = _quantized_linear(4, 4)
    ablator = QuantAblator()
    assert ablator.supports(quantized) is True
    assert ablator.supports(nn.Linear(4, 4)) is False
    assert ablator.supports(nn.Identity()) is False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_full_precision_needs_no_bitsandbytes() -> None:
    assert build_quantization_config(QuantizationMethod.NONE) is None


@pytest.mark.parametrize(
    ("method", "fragment"),
    [
        (QuantizationMethod.NF4, "4-bit NF4"),
        (QuantizationMethod.FP4, "4-bit FP4"),
        (QuantizationMethod.INT8, "8-bit"),
        (QuantizationMethod.NONE, "full precision"),
    ],
)
def test_quantization_note_is_human_readable(method: QuantizationMethod, fragment: str) -> None:
    assert fragment in quantization_note(method)


def test_quantized_load_without_bitsandbytes_explains_the_fix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "bitsandbytes", None)
    monkeypatch.setattr("apostate.quantization.is_bitsandbytes_available", lambda: False)

    with pytest.raises(RuntimeError, match="apostate\\[quant\\]"):
        build_quantization_config(QuantizationMethod.NF4)


def test_is_bitsandbytes_available_is_a_bool() -> None:
    assert isinstance(is_bitsandbytes_available(), bool)


# ---------------------------------------------------------------------------
# Load-time configuration
# ---------------------------------------------------------------------------


def test_a_quantized_load_builds_a_transformers_config(fake_bnb: FakeQuantizer) -> None:
    from transformers import BitsAndBytesConfig

    config = build_quantization_config(
        QuantizationMethod.NF4, compute_dtype="float16", offload=False
    )
    assert isinstance(config, BitsAndBytesConfig)
    assert config.load_in_4bit is True
    assert config.bnb_4bit_quant_type == "nf4"
    assert config.bnb_4bit_compute_dtype is torch.float16
    assert config.bnb_4bit_use_double_quant is True


def test_fp4_selects_its_own_quant_type(fake_bnb: FakeQuantizer) -> None:
    config = build_quantization_config(QuantizationMethod.FP4, compute_dtype="bfloat16")
    assert config is not None
    assert config.bnb_4bit_quant_type == "fp4"
    assert config.bnb_4bit_compute_dtype is torch.bfloat16


def test_int8_loads_eight_bit_weights(fake_bnb: FakeQuantizer) -> None:
    config = build_quantization_config(QuantizationMethod.INT8, offload=True)
    assert config is not None
    assert config.load_in_8bit is True
    assert config.llm_int8_enable_fp32_cpu_offload is True


def test_an_unsupported_compute_dtype_is_refused(fake_bnb: FakeQuantizer) -> None:
    with pytest.raises(ValueError, match="unsupported compute dtype"):
        build_quantization_config(QuantizationMethod.NF4, compute_dtype="float64")
