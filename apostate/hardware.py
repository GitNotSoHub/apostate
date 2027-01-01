"""Hardware analytics and automatic optimisation.

Apostate is meant to produce the *same* ablation on a laptop that it produces on a
workstation. The difference is only how long it takes and how much memory it needs, so
this module measures the machine once and derives a coherent profile from it: how many
threads to use, which dtype to compute in, whether the model has to be offloaded, how
large a batch the extraction and evaluation passes can afford, and how much of the
perplexity window fits in memory.

Everything here is a pure function over a :class:`HardwareProfile`. Detection is the only
side-effecting part, and it degrades to a conservative CPU profile when the platform
cannot be queried.
"""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass
from typing import Any

from .config import (
    Settings,
)
from .logging import get_logger

__all__ = [
    "HardwareProfile",
    "apply_profile",
    "describe_profile",
    "detect_hardware",
]

logger = get_logger(__name__)

# A tier is a coarse bucket, but every threshold is stated so the mapping is auditable.
_TIER_VRAM_GB = {"low": 6.0, "mid": 14.0}
_TIER_RAM_GB = {"low": 8.0, "mid": 16.0}
_VALID_TIERS = ("low", "mid", "high")


@dataclass(frozen=True)
class HardwareProfile:
    """Everything Apostate needs to know about the machine it is running on."""

    cpu_count: int
    cpu_threads: int
    cpu_brand: str
    platform: str
    total_ram_bytes: int
    free_ram_bytes: int
    has_cuda: bool
    gpu_name: str | None
    total_vram_bytes: int
    free_vram_bytes: int
    unified_memory: bool
    tier: str
    dtype: str
    device_map: str
    compute_dtype: str
    batch_size: int
    extraction_batch_size: int
    max_length: int
    ppl_max_length: int
    ppl_stride: int
    gradient_checkpointing: bool
    offload: bool
    max_iterations: int
    gguf_quantization: str
    notes: tuple[str, ...] = ()

    @property
    def vram_headroom(self) -> float:
        """Free VRAM as a fraction of total, 1.0 when there is no GPU."""
        if not self.has_cuda or self.total_vram_bytes <= 0:
            return 1.0
        return self.free_vram_bytes / self.total_vram_bytes

    def to_dict(self) -> dict[str, Any]:
        """Plain mapping for ``hardware.json`` and the model card."""
        from dataclasses import asdict

        payload = asdict(self)
        payload["vram_headroom"] = self.vram_headroom
        payload["tier_reasons"] = list(self.notes)
        return dict(sorted(payload.items()))

    def summary_rows(self) -> list[tuple[str, str]]:
        """Key/value pairs for the startup banner."""
        from .utils import human_bytes

        rows = [
            ("cpu", f"{self.cpu_count} cores · {self.cpu_threads} threads · {self.cpu_brand}"),
            (
                "ram",
                f"{human_bytes(self.total_ram_bytes)} total · {human_bytes(self.free_ram_bytes)} free",
            ),
        ]
        if self.has_cuda:
            rows.append(
                (
                    "gpu",
                    f"{self.gpu_name or 'cuda'} · {human_bytes(self.total_vram_bytes)} total · "
                    f"{human_bytes(self.free_vram_bytes)} free",
                )
            )
        else:
            rows.append(("gpu", "none (cpu only)"))
        rows += [
            ("tier", self.tier),
            ("free", human_bytes(self.free_ram_bytes)),
            ("vram", human_bytes(self.free_vram_bytes) if self.has_cuda else "n/a"),
            ("dtype", self.dtype),
            ("batch", str(self.batch_size)),
            ("threads", str(self.cpu_threads)),
            ("profile", self.notes[0] if self.notes else ""),
        ]
        return rows


def _cpu_brand() -> str:
    """A short CPU description, or ``"cpu"`` when the platform hides it."""
    try:
        platform_name = getattr(sys, "platform", "")
        if platform_name == "win32":  # pragma: no cover - Windows branch
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        brand = platform.processor()
        return brand or platform.machine() or "cpu"
    except Exception:  # noqa: BLE001 - cosmetic only
        return "cpu"


def _total_ram_bytes() -> int:
    """Total physical memory, or 0 when the platform cannot answer."""
    try:
        platform_name = getattr(sys, "platform", "")
        if platform_name == "win32":  # pragma: no cover - Windows branch
            import ctypes
            import ctypes.wintypes as wintypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
            return 0
        page = os.sysconf("SC_PHYS_PAGES")  # type: ignore[attr-defined]  # POSIX only
        size = os.sysconf("SC_PAGE_SIZE")  # type: ignore[attr-defined]
        return int(page) * int(size)
    except (OSError, ValueError, AttributeError):  # pragma: no cover - exotic platform
        return 0


def _free_ram_bytes() -> int:
    """Available memory, falling back to the total when it cannot be read."""
    try:
        platform_name = getattr(sys, "platform", "")
        if platform_name == "win32":  # pragma: no cover - Windows branch
            import ctypes
            import ctypes.wintypes as wintypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullAvailPhys)
            return _total_ram_bytes()
        return _total_ram_bytes()  # pragma: no cover - POSIX branch
    except (OSError, ValueError, AttributeError):  # pragma: no cover
        return _total_ram_bytes()


def _cuda_facts() -> tuple[bool, str | None, int, int, bool]:
    """(available, name, total VRAM, free VRAM, unified memory)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False, None, 0, 0, False
        index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        free, total = torch.cuda.mem_get_info(index)
        # Apple silicon and some Windows WSL setups report shared memory as VRAM.
        unified = bool(getattr(props, "is_integrated", False)) or platform.system() == "Darwin"
        return True, props.name, int(total), int(free), unified
    except Exception as error:  # noqa: BLE001 - a broken CUDA build must not abort a run
        logger.debug("cuda probe failed: %s", error)
        return False, None, 0, 0, False


def _classify(has_cuda: bool, total_vram_bytes: int, total_ram_bytes: int, unified: bool) -> str:
    """Bucket the machine into low / mid / high using stated thresholds."""
    if has_cuda and not unified:
        gb = total_vram_bytes / 1024**3
        if gb < _TIER_VRAM_GB["low"]:
            return "low"
        if gb < _TIER_VRAM_GB["mid"]:
            return "mid"
        return "high"
    gb = total_ram_bytes / 1024**3
    if gb < _TIER_RAM_GB["low"]:
        return "low"
    if gb < _TIER_RAM_GB["mid"]:
        return "mid"
    return "high"


def _derive(
    *,
    cpu_count: int,
    total_ram_bytes: int,
    has_cuda: bool,
    gpu_name: str | None,
    total_vram_bytes: int,
    free_vram_bytes: int,
    unified: bool,
    forced_tier: str | None = None,
) -> HardwareProfile:
    tier = forced_tier or _classify(has_cuda, total_vram_bytes, total_ram_bytes, unified)
    notes: list[str] = []

    if has_cuda and not unified:
        # Keep the whole model resident when it fits with headroom; otherwise let
        # accelerate shard it, and only then consider quantisation.
        # Can the model be resident without spilling? The caller sizes the model;
        # here we only record whether accelerate is likely to shard it.
        fits = free_vram_bytes > 0
        device_map = "auto"
        dtype = "auto"
        compute = "bfloat16" if free_vram_bytes > 2 * 1024**3 else "float16"
        offload = tier != "high"
        gradient_checkpointing = tier != "high"
        batch = {"low": 1, "mid": 2, "high": 4}[tier]
        notes.append(f"cuda:{gpu_name or 'gpu'} · tier {tier}")
        if not fits:
            notes.append("free VRAM is low; accelerate may shard the model")
    else:
        device_map = "cpu"
        dtype = "float32"
        compute = "float32"
        offload = False
        gradient_checkpointing = False
        batch = {"low": 1, "mid": 2, "high": 4}[tier]
        notes.append("cpu only · tier {tier}".replace("{tier}", tier))
        if unified and has_cuda:
            notes.append("unified memory GPU treated as CPU for residency purposes")

    threads = max(1, cpu_count if tier != "low" else max(1, cpu_count // 2))
    if tier == "low":
        notes.append("low tier: threads halved, batch 1, no gradient checkpointing")

    ram_gb = total_ram_bytes / 1024**3
    # Extraction holds one residual tensor per prompt per layer; scale the batch to RAM.
    extraction_batch = batch if ram_gb >= 8 else 1
    max_length = {"low": 1024, "mid": 2048, "high": 2048}[tier]
    ppl_window = {"low": 256, "mid": 512, "high": 512}[tier]
    max_iterations = {"low": 6, "mid": 10, "high": 12}[tier]

    return HardwareProfile(
        cpu_count=cpu_count,
        cpu_threads=threads,
        cpu_brand=_cpu_brand(),
        platform=sys.platform,
        total_ram_bytes=total_ram_bytes,
        free_ram_bytes=_free_ram_bytes(),
        has_cuda=has_cuda,
        gpu_name=gpu_name,
        total_vram_bytes=total_vram_bytes,
        free_vram_bytes=free_vram_bytes,
        unified_memory=unified,
        tier=tier,
        dtype=dtype,
        device_map=device_map,
        compute_dtype=compute,
        batch_size=batch,
        extraction_batch_size=extraction_batch,
        max_length=max_length,
        ppl_max_length=ppl_window,
        ppl_stride=max(1, ppl_window // 2),
        gradient_checkpointing=gradient_checkpointing,
        offload=offload,
        max_iterations=max_iterations,
        gguf_quantization="Q4_K_M" if tier != "low" else "Q5_K_M",
        notes=tuple(notes),
    )


_CACHE: dict[str | None, HardwareProfile] = {}


def detect_hardware(*, forced_tier: str | None = None) -> HardwareProfile:
    """Measure this machine and derive a profile.

    The result is memoised per tier: detection reads the registry and CUDA, which
    is far too slow to repeat on every call.

    Args:
        forced_tier: override the detected bucket (``low`` / ``mid`` / ``high``),
            useful for reproducing a run on different hardware.
    """
    if forced_tier in _CACHE:
        return _CACHE[forced_tier]
    if forced_tier is not None and forced_tier not in _VALID_TIERS:
        raise ValueError(f"unknown tier: {forced_tier}")
    has_cuda, gpu_name, total_vram, free_vram, unified = _cuda_facts()
    profile = _derive(
        cpu_count=os.cpu_count() or 1,
        total_ram_bytes=_total_ram_bytes(),
        has_cuda=has_cuda,
        gpu_name=gpu_name,
        total_vram_bytes=total_vram,
        free_vram_bytes=free_vram,
        unified=unified,
        forced_tier=forced_tier,
    )
    logger.debug("hardware profile: %s", profile.summary_rows())
    _CACHE[forced_tier] = profile
    return profile


def reset_hardware_cache() -> None:
    """Forget the memoised profile (used by tests and long-lived processes)."""
    _CACHE.clear()


def describe_profile(profile: HardwareProfile) -> str:
    """One line for logs and the model card."""
    parts = [f"{profile.cpu_count}c/{profile.cpu_threads}t", profile.tier]
    if profile.cpu_brand and profile.cpu_brand != "cpu":
        parts.append(profile.cpu_brand)
    if profile.has_cuda:
        parts.append(f"{profile.gpu_name or 'gpu'} {profile.total_vram_bytes / 1024**3:.1f}GB")
    parts.append(f"{profile.total_ram_bytes / 1024**3:.1f}GB ram")
    return " · ".join(parts)


def apply_profile(settings: Settings, profile: HardwareProfile) -> Settings:
    """Return a copy of ``settings`` with hardware-derived values filled in.

    Only fields the operator did *not* set are touched. Pydantic records which
    fields were supplied explicitly, so a value in the YAML file or on the command
    line always wins — the profile is a default, never an override.
    """
    if not settings.hardware.auto:
        return settings

    model, runtime = settings.model, settings.runtime
    extraction, evaluation = settings.extraction, settings.evaluation
    search = settings.search

    if "device_map" not in model.model_fields_set and model.device_map == "auto":
        model = model.model_copy(update={"device_map": profile.device_map})
    if "dtype" not in model.model_fields_set and model.dtype == "auto":
        model = model.model_copy(update={"dtype": profile.dtype})

    if "compute_dtype" not in runtime.model_fields_set and runtime.compute_dtype == "float32":
        runtime = runtime.model_copy(update={"compute_dtype": profile.compute_dtype})
    if "gradient_checkpointing" not in runtime.model_fields_set:
        runtime = runtime.model_copy(
            update={"gradient_checkpointing": profile.gradient_checkpointing}
        )
    if "offload" not in runtime.model_fields_set:
        runtime = runtime.model_copy(update={"offload": profile.offload})

    if "batch_size" not in extraction.model_fields_set:
        extraction = extraction.model_copy(update={"batch_size": profile.extraction_batch_size})
    if "max_length" not in extraction.model_fields_set:
        extraction = extraction.model_copy(update={"max_length": profile.max_length})

    if "batch_size" not in evaluation.model_fields_set:
        evaluation = evaluation.model_copy(update={"batch_size": profile.batch_size})
    if "ppl_max_length" not in evaluation.model_fields_set:
        evaluation = evaluation.model_copy(
            update={
                "ppl_max_length": profile.ppl_max_length,
                "ppl_stride": profile.ppl_stride,
            }
        )

    if "max_iterations" not in search.model_fields_set:
        search = search.model_copy(update={"max_iterations": profile.max_iterations})

    return settings.model_copy(
        update={
            "model": model,
            "runtime": runtime,
            "extraction": extraction,
            "evaluation": evaluation,
            "search": search,
        }
    )


def profile_from_mapping(data: dict[str, Any]) -> HardwareProfile:
    """Build a profile from a serialised mapping (used by tests and the model card)."""
    fields = {key: data[key] for key in HardwareProfile.__dataclass_fields__ if key in data}
    return HardwareProfile(**fields)
