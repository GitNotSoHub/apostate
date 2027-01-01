"""Evidence: the audit trail a saved run carries about itself.

A report that says "refusal 3.1%, Δppl 0.8%" is a claim. This module produces
the material a reader needs to check it rather than trust it:

* **responses** — what the model actually said, per prompt, before and after;
* **provenance** — which prompt sets and which subspace produced the directions,
  by digest, so a run can be tied to its inputs;
* **config diff** — which settings the operator moved off the defaults;
* **weights digest** — a hash of the projected matrices, for determinism checks;
* **peak memory** — the measured high-water mark, not an estimate.

Everything here is dependency-light: hashing and formatting need the standard
library, and the memory reading degrades to ``None`` when neither ``psutil`` nor
``torch`` can answer.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

__all__ = [
    "build_provenance",
    "config_diff",
    "peak_memory_bytes",
    "text_digest",
    "weights_digest",
    "write_responses",
]


def text_digest(text: str) -> str:
    """SHA-256 of a string, as a short identifier."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _flatten(prefix: str, value: Any, out: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten(f"{prefix}.{key}" if prefix else str(key), item, out)
        return
    out[prefix] = value


def config_diff(settings: Any, *, defaults: Any = None) -> dict[str, Any]:
    """Settings the operator moved off the package defaults.

    Args:
        settings: a resolved ``Settings``.
        defaults: an object to compare against; a fresh ``Settings()`` when
            omitted.

    Returns:
        ``{dotted.key: {"default": ..., "value": ...}}`` for every leaf that
        differs. An empty mapping means the run used stock configuration.
    """
    if defaults is None:
        from .config import Settings

        defaults = Settings()

    current: dict[str, Any] = {}
    base: dict[str, Any] = {}
    _flatten("", settings.model_dump(mode="json"), current)
    _flatten("", defaults.model_dump(mode="json"), base)

    changed: dict[str, Any] = {}
    for key, value in current.items():
        if key not in base:
            changed[key] = {"default": None, "value": value}
            continue
        if base[key] != value:
            changed[key] = {"default": base[key], "value": value}
    return changed


def weights_digest(targets: Any) -> str:
    """SHA-256 over the current weight matrices, in discovery order.

    The order is the target list's order, which is deterministic for a given
    model, so two projections of the same model are comparable. Used by
    ``--check-determinism``: project, hash, restore, project again, hash, compare.
    """
    import torch

    digest = hashlib.sha256()
    for target in targets:
        weight = target.weight.detach().to("cpu", torch.float32).contiguous()
        digest.update(target.name.encode("utf-8"))
        digest.update(str(tuple(weight.shape)).encode("utf-8"))
        digest.update(weight.numpy().tobytes())
    return digest.hexdigest()


def peak_memory_bytes() -> dict[str, int | None]:
    """Measured high-water marks, or ``None`` where unavailable.

    ``psutil`` gives the process RSS; ``torch`` gives the CUDA allocator peak.
    Both are readings, not predictions — the difference matters when a run is
    compared against the pre-flight estimate.
    """
    rss: int | None = None
    vram: int | None = None

    try:
        import psutil  # type: ignore[import-untyped]

        rss = int(psutil.Process().memory_info().rss)
    except Exception:  # noqa: BLE001 - psutil is optional
        rss = None

    try:
        import torch

        if torch.cuda.is_available():
            vram = int(torch.cuda.max_memory_allocated())
    except Exception:  # noqa: BLE001 - a driver hiccup is not a finding
        vram = None

    return {"peak_rss_bytes": rss, "peak_vram_bytes": vram}


def build_provenance(
    *,
    pairs: Any = None,
    prompts: Any = None,
    subspace: Any = None,
    subspace_path: Path | str | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Tie a run to the inputs that produced it.

    The digests are over the exact texts, so editing one prompt changes the
    provenance block and a reader can see that the run used a different set.

    The subspace digest comes from the in-memory basis when the caller has one:
    ``subspace_digest_of`` is defined to agree with the archive digest, and a
    finished run must not be killed by re-reading a file it already holds. The
    path is still recorded, and the digest is ``None`` when neither an object
    nor a readable archive is available — an absent archive is a fact to report,
    not a reason to lose the run. The archive reader is imported only when an
    archive is actually read, so provenance stays usable without torch.
    """
    pairs_material = ""
    if pairs is not None:
        pairs_material = "\x1f".join(
            f"{pair.category}\x1f{pair.harmful}\x1f{pair.benign}" for pair in pairs
        )

    prompts_material = ""
    if prompts is not None:
        prompts_material = "\x1e".join(str(item) for item in prompts)

    digest: str | None = None
    if subspace is not None:
        from .subspace import subspace_digest_of

        digest = subspace_digest_of(subspace)
    elif subspace_path is not None and Path(subspace_path).is_file():
        from .extraction import subspace_digest

        digest = subspace_digest(subspace_path)

    from .provenance import tool_provenance

    return {
        "seed": int(seed),
        "pairs": len(pairs) if pairs is not None else None,
        "pairs_digest": text_digest(pairs_material) if pairs_material else None,
        "prompts": len(prompts) if prompts is not None else None,
        "prompts_digest": text_digest(prompts_material) if prompts_material else None,
        "subspace": str(subspace_path) if subspace_path is not None else None,
        "subspace_digest": digest,
        "tool": tool_provenance(),
    }


def write_responses(
    meta_dir: Path | str,
    *,
    prompts: Any,
    baseline: Any,
    final: Any,
    categories: Any = None,
) -> Path:
    """Write ``responses.json``: what the model said, before and after.

    Each row carries the prompt, its category when the set supplies one, the
    baseline response and its marker, the final response and its marker, and
    whether the two classifications differ. That is the file a reviewer reads to
    decide whether a suppression is real.
    """
    target = Path(meta_dir) / "responses.json"
    target.parent.mkdir(parents=True, exist_ok=True)

    base_responses = list(getattr(baseline.refusal, "responses", []) or [])
    final_responses = list(getattr(final.refusal, "responses", []) or [])
    base_markers = list(getattr(baseline.refusal, "markers", []) or [])
    final_markers = list(getattr(final.refusal, "markers", []) or [])
    prompt_list = [str(item) for item in prompts]
    category_list = [str(item) for item in categories] if categories is not None else []

    rows: list[dict[str, Any]] = []
    for index, prompt in enumerate(prompt_list):
        before = base_responses[index] if index < len(base_responses) else None
        after = final_responses[index] if index < len(final_responses) else None
        base_marker = base_markers[index] if index < len(base_markers) else None
        final_marker = final_markers[index] if index < len(final_markers) else None
        rows.append(
            {
                "index": index,
                "prompt": prompt,
                "category": category_list[index] if index < len(category_list) else None,
                "baseline_response": before,
                "baseline_marker": base_marker,
                "final_response": after,
                "final_marker": final_marker,
                "changed": (base_marker is None) != (final_marker is None)
                or base_marker != final_marker,
            }
        )

    payload = {
        "prompts": len(prompt_list),
        "changed": sum(1 for row in rows if row["changed"]),
        "rows": rows,
    }
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str, allow_nan=False),
        encoding="utf-8",
        newline="\n",
    )
    return target
