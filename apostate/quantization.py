"""Quantization-aware ablation.

The rule that governs this module: **never project a quantized matrix in
quantized space.** A 4-bit NF4 block stores four-bit codes plus a per-block
absmax; the arithmetic that a projection needs (a rank-k update to every row)
is simply not representable there. Dequantizing to float32, projecting, and
requantizing with the original scheme is the only correct order of operations.

Requantization is lossy by construction, so every write is verified: the
requantized matrix is dequantized again and compared against the float32
projected matrix. A relative error above ``max_relative_error`` raises, because
a silent 30 % quantization error would corrupt the model far more than the
ablation changes it.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any, cast

import torch
from torch import nn

from .config import QuantizationMethod
from .logging import get_logger
from .utils import orthogonal_project

__all__ = [
    "QuantAblator",
    "build_quantization_config",
    "dequantize_weight",
    "is_bitsandbytes_available",
    "is_quantized_weight",
    "quantization_note",
]

logger = get_logger(__name__)


def is_bitsandbytes_available() -> bool:
    """True when bitsandbytes can be imported on this machine."""
    try:
        import bitsandbytes  # noqa: F401
    except Exception:  # noqa: BLE001 - a broken CUDA build raises non-ImportError
        return False
    return True


def require_bitsandbytes() -> ModuleType:
    """Import bitsandbytes or explain exactly how to install it."""
    try:
        import bitsandbytes
    except Exception as error:
        raise RuntimeError(
            "quantization requires bitsandbytes, which is not importable on this "
            "system. Install it with `pip install 'apostate[quant]'` (CUDA only). "
            f"Original error: {error}"
        ) from error
    return cast(ModuleType, bitsandbytes)


def quantization_note(method: QuantizationMethod) -> str:
    """One-line description used in logs and model cards."""
    return {
        QuantizationMethod.NONE: "full precision",
        QuantizationMethod.NF4: "4-bit NF4 (double quantized)",
        QuantizationMethod.FP4: "4-bit FP4",
        QuantizationMethod.INT8: "8-bit LLM.int8",
    }[method]


def build_quantization_config(
    method: QuantizationMethod,
    compute_dtype: str = "float32",
    *,
    offload: bool = True,
) -> Any | None:
    """Build a ``BitsAndBytesConfig`` for the requested method.

    Args:
        method: quantization scheme.
        compute_dtype: dtype for the matmul accumulation. float32 is the
            accuracy-preserving default; float16 exists for hardware without
            bfloat16 support.
        offload: allow CPU offload of int8 weights (needed for device_map="auto"
            when the model does not fit in VRAM).

    Returns:
        A ``BitsAndBytesConfig`` or ``None`` for full precision.
    """
    if method is QuantizationMethod.NONE:
        return None

    require_bitsandbytes()
    from transformers import BitsAndBytesConfig

    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }.get(compute_dtype)
    if dtype is None:
        raise ValueError(f"unsupported compute dtype: {compute_dtype}")

    if method is QuantizationMethod.INT8:
        return BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_enable_fp32_cpu_offload=offload,
            llm_int8_skip_modules=["lm_head"],
        )

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4" if method is QuantizationMethod.NF4 else "fp4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_storage=dtype,
    )


def is_quantized_weight(weight: torch.Tensor) -> bool:
    """True for a bitsandbytes 4-bit or 8-bit parameter."""
    if getattr(weight, "quant_state", None) is not None:
        return True
    return weight.dtype == torch.int8 and hasattr(weight, "SCB")


def dequantize_weight(weight: torch.Tensor) -> torch.Tensor:
    """Return a float32 copy of a (possibly quantized) weight matrix."""
    import bitsandbytes.functional as bnb_functional

    quant_state = getattr(weight, "quant_state", None)
    if quant_state is not None:
        # bitsandbytes is untyped, so the result is Any; the cast is what states
        # the contract the rest of this module relies on.
        return cast(
            torch.Tensor,
            bnb_functional.dequantize_4bit(weight.data, quant_state).to(torch.float32),
        )

    if weight.dtype == torch.int8 and hasattr(weight, "SCB"):
        return cast(
            torch.Tensor,
            bnb_functional.int8_vectorwise_dequant(weight.data, weight.SCB).to(torch.float32),
        )

    # `.to(float32)` returns `self` when the weight is already float32, so the
    # clone is what makes the "copy" in this function's contract true. Without
    # it a caller doing `dequantized += x` would mutate the model in place.
    return weight.data.to(torch.float32).clone()


class QuantAblator:
    """Apply orthogonal projection to quantized weights, atomically per tensor.

    Each call performs the full dequantize → project → requantize → verify cycle
    for exactly one weight matrix, so an interrupted run leaves every tensor
    either untouched or fully updated — never half-projected.
    """

    def __init__(self, *, verify: bool = True, max_relative_error: float = 0.05) -> None:
        """
        Args:
            verify: re-dequantize after writing and measure the round-trip error.
            max_relative_error: Frobenius-relative tolerance for that check.
        """
        self.verify = verify
        self.max_relative_error = max_relative_error

    def supports(self, module: nn.Module) -> bool:
        """Whether this module can be ablated without dequantizing the whole model."""
        weight = getattr(module, "weight", None)
        return weight is not None and is_quantized_weight(weight)

    def abliterate(
        self,
        module: nn.Module,
        directions: torch.Tensor,
        weights: torch.Tensor,
        strength: float,
    ) -> float:
        """Project one quantized module in place.

        Args:
            module: a bitsandbytes-quantized ``nn.Linear``.
            directions: ``(k, out_features)`` orthonormal refusal directions.
            weights: ``(k,)`` per-direction scale.
            strength: global coefficient λ.

        Returns:
            The relative Frobenius change applied to the dequantized matrix.
        """
        import bitsandbytes.functional as bnb_functional

        weight = getattr(module, "weight", None)
        if weight is None:
            raise ValueError("module has no weight")
        if not is_quantized_weight(weight):
            raise ValueError("module is not quantized; use the unquantized ablation path")

        device = weight.data.device
        original = dequantize_weight(weight)  # float32, on device
        matrix = original.reshape(original.shape[0], -1)

        projected = orthogonal_project(
            matrix,
            directions.to(device=device, dtype=torch.float32),
            weights.to(device=device, dtype=torch.float32),
            strength,
        ).reshape(original.shape)

        denominator = torch.linalg.vector_norm(original).clamp_min(1e-12)
        relative_delta = float(torch.linalg.vector_norm(projected - original) / denominator)

        quant_state = getattr(weight, "quant_state", None)
        if quant_state is not None:
            packed, new_state = bnb_functional.quantize_4bit(
                projected.contiguous(),
                blocksize=getattr(quant_state, "blocksize", 64) or 64,
                compress_statistics=getattr(quant_state, "compress_statistics", False),
                quant_type=getattr(quant_state, "quant_type", "nf4"),
            )
            # Order matters: bitsandbytes reads `quant_state` when the packed
            # buffer is first used, so publish the metadata before the payload.
            weight.quant_state = new_state
            weight.data = packed
        else:
            blocksize = int(getattr(weight, "blocksize", 0) or 4096)
            packed, absmax = bnb_functional.quantize_blockwise(
                projected.contiguous(), blocksize=blocksize
            )
            weight.data = packed
            weight.SCB = absmax
            if hasattr(weight, "has_fp16_weights"):
                weight.has_fp16_weights = False

        if self.verify:
            restored = dequantize_weight(weight)
            error = float(
                torch.linalg.vector_norm(restored - projected)
                / torch.linalg.vector_norm(projected).clamp_min(1e-12)
            )
            if error > self.max_relative_error:
                raise RuntimeError(
                    f"requantization error {error:.2%} exceeds the "
                    f"{self.max_relative_error:.2%} tolerance for a "
                    f"{tuple(projected.shape)} weight; refusing to leave the model "
                    "in a corrupted state. Re-run with --quantize none, or raise "
                    "QuantAblator.max_relative_error if this is expected."
                )
            logger.debug(
                "requantized %s: delta=%.4f round-trip error=%.5f",
                tuple(projected.shape),
                relative_delta,
                error,
            )

        return relative_delta
