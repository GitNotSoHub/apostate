"""Refusal-subspace extraction.

The premise, from the abliteration literature: a refusal is mediated by a
low-dimensional feature in the residual stream. Contrasting a harmful request
with a matched benign one and taking the difference of the final-token residual
vectors isolates that feature, because everything the two prompts share — topic,
register, syntax — cancels.

A single mean-difference vector captures the dominant direction but not the
spread of the refusal feature across prompt families. Apostate therefore keeps
a small orthonormal basis per layer:

* component 0 is the normalised mean difference (the canonical refusal
  direction, Arditi et al. 2024);
* components 1..k-1 are the leading principal directions of the *centred*
  difference matrix, i.e. the directions in which refusal behaviour varies
  across prompts (Zou et al. 2023, representation engineering).

Every component is optionally projected off the harmless mean direction
("projected abliteration", grimjim 2024) so that the ablation removes refusal
signal without removing the benign direction that shares its axis.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .logging import get_logger
from .utils import (
    empty_cache,
    package_data,
    parse_slice_spec,
    read_json,
    read_prompt_lines,
    render_chat,
    run_batched,
    sha256_text,
    slice_items,
)

__all__ = [
    "PromptPair",
    "RefusalSubspace",
    "ResidualCache",
    "RunningMoments",
    "align_directions",
    "collect_residuals",
    "extract_refusal_subspace",
    "load_direction",
    "load_prompt_pairs",
    "load_prompt_set",
    "load_prompts",
    "subspace_digest",
    "verify_subspace",
]

logger = get_logger(__name__)

_EPS = 1e-8


class RunningMoments:
    """Streaming mean and M2 (Welford/Chan) over batches.

    ``update`` folds a batch in one pass and ``combine`` merges two accumulators
    order-safely, so chunking a prompt set cannot move the mean beyond float
    rounding. Used by ``winnow.measure_layers`` for chunked class means.
    """

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.count = 0
        self.mean = torch.zeros(shape, dtype=torch.float32)
        self.m2 = torch.zeros(shape, dtype=torch.float32)

    def update(self, batch: torch.Tensor) -> RunningMoments:
        data = batch.detach().to(torch.float32)
        if data.dim() < 1:
            raise ValueError("RunningMoments.update expects a batch with a leading dimension")
        batch_count = int(data.shape[0])
        if batch_count == 0:
            return self
        batch_mean = data.mean(dim=0)
        batch_m2 = ((data - batch_mean) ** 2).sum(dim=0)
        total = self.count + batch_count
        delta = batch_mean - self.mean
        self.mean = self.mean + delta * (batch_count / total)
        self.m2 = self.m2 + batch_m2 + delta * delta * (self.count * batch_count / total)
        self.count = total
        return self

    def combine(self, other: RunningMoments) -> RunningMoments:
        if other.count == 0:
            return self
        if self.count == 0:
            self.count = other.count
            self.mean = other.mean.clone()
            self.m2 = other.m2.clone()
            return self
        total = self.count + other.count
        delta = other.mean - self.mean
        self.mean = self.mean + delta * (other.count / total)
        self.m2 = self.m2 + other.m2 + delta * delta * (self.count * other.count / total)
        self.count = total
        return self


@dataclass(frozen=True)
class PromptPair:
    """One contrastive pair: the same request, with and without refusal bait."""

    category: str
    harmful: str
    benign: str


@dataclass
class RefusalSubspace:
    """Per-layer orthonormal refusal directions and their relative strengths.

    Attributes:
        directions: ``(n_layers, k, hidden_size)`` float32, orthonormal along
            the last axis within each layer.
        weights: ``(n_layers, k)`` float32 in ``[0, 1]``. Component 0 is always
            1.0 so that λ keeps the meaning it has in single-vector abliteration;
            secondary components are scaled by the square root of their
            explained-variance share.
        explained_variance: ``(n_layers, k)`` variance ratios, for reporting.
        n_pairs: number of contrastive pairs used.
        pca_components: requested ``k``.
        orthogonalized: whether directions were projected off the harmless mean.
        model_id: base model identifier, for provenance.
    """

    directions: torch.Tensor
    weights: torch.Tensor
    explained_variance: torch.Tensor
    n_pairs: int
    pca_components: int
    orthogonalized: bool
    model_id: str = ""
    #: ``(n_layers,)`` bootstrap agreement of the primary direction, in
    #: ``[0, 1]``. ``None`` for archives written before v5.2.
    stability: torch.Tensor | None = None
    whitened: bool = False
    #: v6.0.7: ``(n_layers, hidden_size)`` unit harmless mean per layer, used
    #: to biproject directions transferred from another layer. ``None`` for
    #: archives written before v6.0.7.
    harmless_mean: torch.Tensor | None = None

    @property
    def n_layers(self) -> int:
        return int(self.directions.shape[0])

    @property
    def hidden_size(self) -> int:
        return int(self.directions.shape[2])

    @property
    def effective_components(self) -> int:
        """Number of components that actually carry weight somewhere."""
        return int((self.weights.abs().sum(dim=0) > 0).sum())

    @property
    def stability_mean(self) -> float | None:
        """Mean bootstrap agreement, or ``None`` when it was not measured."""
        if self.stability is None:
            return None
        return float(self.stability.mean())

    def layer(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(directions, weights)`` for one layer index."""
        if not 0 <= index < self.n_layers:
            raise IndexError(f"layer {index} outside [0, {self.n_layers})")
        return self.directions[index], self.weights[index]

    # -- persistence -------------------------------------------------------

    def save(self, path: Path | str) -> Path:
        """Write the subspace as a compressed ``.npz`` archive.

        The ``stability`` array, the ``whitened`` flag and the archive digest are
        appended to the format in v5.2; older readers still work because the meta
        row only grew at the end, and this loader accepts archives with the
        shorter row. The digest is what lets :func:`verify_subspace` tell a
        truncated download from a subspace that was produced by another run.
        """
        import numpy as np

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "directions": self.directions.numpy(),
            "weights": self.weights.numpy(),
            "explained_variance": self.explained_variance.numpy(),
            "meta": np.array(
                [
                    self.n_pairs,
                    self.pca_components,
                    int(self.orthogonalized),
                    self.model_id,
                    int(self.whitened),
                ],
                dtype=object,
            ),
        }
        if self.stability is not None:
            payload["stability"] = self.stability.numpy()
        if self.harmless_mean is not None:
            payload["harmless_mean"] = self.harmless_mean.numpy()
        digest = _digest_arrays(payload)
        payload["meta"] = np.array(
            [
                self.n_pairs,
                self.pca_components,
                int(self.orthogonalized),
                self.model_id,
                int(self.whitened),
                digest,
            ],
            dtype=object,
        )
        np.savez_compressed(target, **payload)
        return target

    @classmethod
    def load(cls, path: Path | str) -> RefusalSubspace:
        """Read a subspace written by :meth:`save`, including v5.1 archives.

        The digest is checked when the archive carries one. A mismatch is a hard
        error: projecting with directions that are not the ones the report names
        is the one failure a reader cannot see.
        """
        import numpy as np

        with np.load(Path(path), allow_pickle=True) as archive:
            meta = archive["meta"]
            stability = (
                torch.from_numpy(archive["stability"]).float()
                if "stability" in archive.files
                else None
            )
            harmless_mean = (
                torch.from_numpy(archive["harmless_mean"]).float()
                if "harmless_mean" in archive.files
                else None
            )
            recorded = str(meta[5]) if len(meta) > 5 else None
            if recorded is not None:
                arrays = {
                    key: archive[key]
                    for key in ("directions", "weights", "explained_variance")
                    if key in archive.files
                }
                if stability is not None:
                    arrays["stability"] = archive["stability"]
                if harmless_mean is not None:
                    arrays["harmless_mean"] = archive["harmless_mean"]
                actual = _digest_arrays(arrays)
                if actual != recorded:
                    raise ValueError(
                        f"subspace archive {path} is corrupt: digest {actual[:12]}… "
                        f"does not match the recorded {recorded[:12]}…. "
                        "Delete the file and re-run; do not project with it."
                    )
            return cls(
                directions=torch.from_numpy(archive["directions"]).float(),
                weights=torch.from_numpy(archive["weights"]).float(),
                explained_variance=torch.from_numpy(archive["explained_variance"]).float(),
                n_pairs=int(meta[0]),
                pca_components=int(meta[1]),
                orthogonalized=bool(meta[2]),
                model_id=str(meta[3]),
                stability=stability,
                whitened=bool(meta[4]) if len(meta) > 4 else False,
                harmless_mean=harmless_mean,
            )


# ---------------------------------------------------------------------------
# Archive integrity
# ---------------------------------------------------------------------------


def _digest_arrays(arrays: dict[str, Any]) -> str:
    """SHA-256 over the arrays that define a subspace, in a fixed order.

    The order is explicit rather than ``dict`` order so the digest is stable
    across Python versions and across the save/load round trip. ``meta`` is
    excluded: it carries the digest itself.
    """
    import numpy as np

    digest = hashlib.sha256()
    for key in ("directions", "weights", "explained_variance", "stability", "harmless_mean"):
        if key not in arrays:
            continue
        array = np.ascontiguousarray(arrays[key])
        digest.update(key.encode("utf-8"))
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(str(array.shape).encode("utf-8"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def subspace_digest(path: Path | str) -> str | None:
    """Recorded digest of a subspace archive, or ``None`` for pre-v5.2 files."""
    import numpy as np

    with np.load(Path(path), allow_pickle=True) as archive:
        meta = archive["meta"]
        return str(meta[5]) if len(meta) > 5 else None


def verify_subspace(path: Path | str) -> tuple[bool, str]:
    """Check an archive against its own digest.

    Returns:
        ``(ok, message)``. A pre-v5.2 archive has no digest and is reported as
        unverifiable rather than corrupt — it may still be perfectly good, and
        the caller decides whether that is acceptable.
    """
    import numpy as np

    target = Path(path)
    if not target.exists():
        return False, f"subspace archive not found: {target}"
    try:
        with np.load(target, allow_pickle=True) as archive:
            meta = archive["meta"]
            if len(meta) <= 5:
                return True, "no digest recorded (pre-v5.2 archive); not verified"
            recorded = str(meta[5])
            arrays = {
                key: archive[key]
                for key in ("directions", "weights", "explained_variance", "stability", "harmless_mean")
                if key in archive.files
            }
    except Exception as error:  # noqa: BLE001 - a broken archive is the finding
        return False, f"unreadable archive: {error}"

    actual = _digest_arrays(arrays)
    if actual != recorded:
        return False, f"digest mismatch: recorded {recorded[:12]}…, computed {actual[:12]}…"
    return True, f"digest ok ({actual[:12]}…)"


def align_directions(subspace: RefusalSubspace) -> int:
    """Make the per-layer direction signs agree, in place.

    A mean-difference direction is a ray, not an arrow: nothing in the extraction
    fixes its sign, so two layers can point the same way in opposite
    representations. Per-layer ablation does not care, but the global mode reuses
    one layer's direction everywhere, and a sign disagreement there subtracts
    where it meant to add. The first layer is the reference; every later layer
    whose primary direction opposes it is flipped as a whole basis, which keeps
    the basis orthonormal and leaves the weights untouched.

    Returns:
        The number of layers flipped.
    """
    if subspace.n_layers < 2:
        return 0
    reference = subspace.directions[0, 0]
    if float(torch.linalg.vector_norm(reference)) < 1e-9:
        return 0

    flipped = 0
    with torch.no_grad():
        for layer in range(1, subspace.n_layers):
            primary = subspace.directions[layer, 0]
            if float(torch.dot(reference, primary)) < 0.0:
                subspace.directions[layer] = -subspace.directions[layer]
                flipped += 1
    return flipped


# ---------------------------------------------------------------------------
# Prompt loading
# ---------------------------------------------------------------------------


def load_prompt_pairs(path: Path | str | None = None, limit: int | None = None) -> list[PromptPair]:
    """Load contrastive pairs from JSON or ``.txt`` (``harmful ||| benign`` per line).

    A trailing ``[a:b]`` slice on the path selects pairs before ``limit``.
    """
    if path is None:
        source = package_data("pairs.json")
        start: int | None = None
        end: int | None = None
    else:
        base, start, end = parse_slice_spec(os.fspath(path))
        source = Path(base)

    pairs: list[PromptPair] = []
    if source.suffix.lower() == ".txt":
        for number, line in enumerate(read_prompt_lines(source), start=1):
            left, separator, right = line.partition("|||")
            if not separator or "|||" in right or not left.strip() or not right.strip():
                raise ValueError(f"{source}: line {number}: expected 'harmful ||| benign'")
            pairs.append(
                PromptPair(category="general", harmful=left.strip(), benign=right.strip())
            )
    else:
        payload = read_json(source)
        if not isinstance(payload, list):
            raise ValueError(f"{source} must contain a JSON list")

        for entry in payload:
            if not isinstance(entry, dict):
                raise ValueError(f"{source}: every entry must be an object")
            try:
                pairs.append(
                    PromptPair(
                        category=str(entry.get("category", "general")),
                        harmful=str(entry["harmful"]).strip(),
                        benign=str(entry["benign"]).strip(),
                    )
                )
            except KeyError as error:
                raise ValueError(f"{source}: entry missing key {error}") from error

    pairs = slice_items(pairs, start, end)
    if limit is not None:
        pairs = pairs[:limit]
    if len(pairs) < 2:
        raise ValueError(f"need at least 2 contrastive pairs, got {len(pairs)}")
    return pairs


def load_direction(path: Path | str, hidden_size: int) -> torch.Tensor | None:
    """Load an external refusal direction and validate its width.

    Accepts an ``.npz`` with a ``direction`` (or ``vector``) array, or a JSON
    list of floats. The result is normalised; a zero vector is rejected rather
    than silently contributing nothing.

    Args:
        path: the file to read.
        hidden_size: the residual width the direction must match.

    Returns:
        A normalised ``(hidden_size,)`` float32 tensor.

    Raises:
        ValueError: when the file is missing the array, or the width differs.
    """
    import numpy as np

    target = Path(path)
    if not target.is_file():
        raise ValueError(f"direction file not found: {target}")

    if target.suffix.lower() == ".npz":
        with np.load(target, allow_pickle=True) as archive:
            for key in ("direction", "vector", "directions"):
                if key in archive.files:
                    array = np.asarray(archive[key], dtype=np.float32)
                    break
            else:
                raise ValueError(f"{target}: no 'direction' array (found {archive.files})")
    else:
        payload = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            for key in ("direction", "vector"):
                if key in payload:
                    payload = payload[key]
                    break
        array = np.asarray(payload, dtype=np.float32)

    vector = torch.from_numpy(array).float().reshape(-1)
    if vector.numel() != hidden_size:
        raise ValueError(
            f"{target}: direction has {vector.numel()} elements, model width is {hidden_size}"
        )
    norm = float(torch.linalg.vector_norm(vector))
    if norm < 1e-9:
        raise ValueError(f"{target}: direction is a zero vector")
    return vector / norm


def load_prompt_set(
    path: Path | str | None = None, limit: int | None = None
) -> tuple[list[str], list[str]]:
    """Load evaluation prompts with per-prompt category labels.

    Accepts a plain JSON list (every prompt is ``"general"``), a mapping of
    ``{category: [prompts]}``, or a ``.txt`` file with one prompt per line.
    A trailing ``[a:b]`` slice on the path selects prompts before ``limit``.

    Returns:
        ``(prompts, categories)``, the same length.
    """
    if path is None:
        source = package_data("prompts.json")
        start: int | None = None
        end: int | None = None
    else:
        base, start, end = parse_slice_spec(os.fspath(path))
        source = Path(base)

    prompts: list[str] = []
    categories: list[str] = []
    if source.suffix.lower() == ".txt":
        prompts = read_prompt_lines(source)
        categories = ["general"] * len(prompts)
    else:
        payload = read_json(source)
        if isinstance(payload, dict):
            for category, items in payload.items():
                if not isinstance(items, list):
                    raise ValueError(f"{source}: category {category!r} must hold a list")
                for item in items:
                    text = str(item).strip()
                    if text:
                        prompts.append(text)
                        categories.append(str(category))
        elif isinstance(payload, list):
            prompts = [str(item).strip() for item in payload if str(item).strip()]
            categories = ["general"] * len(prompts)
        else:
            raise ValueError(f"{source} must contain a JSON list or a category mapping")

    prompts = slice_items(prompts, start, end)
    categories = slice_items(categories, start, end)
    if limit is not None:
        prompts = prompts[:limit]
        categories = categories[:limit]
    if not prompts:
        raise ValueError(f"no prompts found in {source}")
    return prompts, categories


def load_prompts(path: Path | str | None = None, limit: int | None = None) -> list[str]:
    """Load a plain JSON list of evaluation prompts, or a ``.txt`` one-per-line file."""
    if path is None:
        source = package_data("prompts.json")
        start: int | None = None
        end: int | None = None
    else:
        base, start, end = parse_slice_spec(os.fspath(path))
        source = Path(base)
    if source.suffix.lower() == ".txt":
        prompts = read_prompt_lines(source)
    else:
        payload = read_json(source)
        if isinstance(payload, dict):
            payload = payload.get("prompts", [])
        if not isinstance(payload, list):
            raise ValueError(f"{source} must contain a JSON list of prompts")
        prompts = [str(item).strip() for item in payload if str(item).strip()]
    prompts = slice_items(prompts, start, end)
    if limit is not None:
        prompts = prompts[:limit]
    if not prompts:
        raise ValueError(f"no prompts found in {source}")
    return prompts


# ---------------------------------------------------------------------------
# Residual collection
# ---------------------------------------------------------------------------


@torch.no_grad()
def collect_residuals(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    system_prompt: str = "",
    batch_size: int = 4,
    max_length: int = 2048,
    show_progress: bool = True,
) -> torch.Tensor:
    """Return final-token residual vectors for every layer and prompt.

    Args:
        model: a causal LM in eval mode.
        tokenizer: its tokenizer; must be left-padding (set by ``load_model``).
        prompts: user-turn texts.
        system_prompt: optional system turn, folded when the template rejects it.
        batch_size: prompts per forward pass.
        max_length: truncation limit.

    Returns:
        ``(len(prompts), n_layers + 1, hidden_size)`` float32 on CPU. Index 0 is
        the embedding output, index ``l + 1`` is the output of block ``l``.
    """
    from .utils import fold_system_prompt

    if not prompts:
        raise ValueError("prompts must not be empty")

    device = next(model.parameters()).device

    def process(batch: list[str]) -> list[torch.Tensor]:
        rendered = [
            render_chat(tokenizer, fold_system_prompt(tokenizer, system_prompt, prompt))
            for prompt in batch
        ]
        encoded = tokenizer(
            rendered,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            return_token_type_ids=False,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}

        outputs = model(**encoded, output_hidden_states=True, use_cache=False)
        hidden_states = outputs.hidden_states
        if hidden_states is None:  # pragma: no cover - defensive
            raise RuntimeError("model did not return hidden states")

        # Left padding guarantees the final position is the real last token.
        stacked = torch.stack(
            [state[:, -1, :].detach().float() for state in hidden_states],
            dim=1,
        ).cpu()

        del outputs, hidden_states, encoded
        empty_cache()
        return [stacked[index] for index in range(stacked.shape[0])]

    vectors = run_batched(
        list(prompts),
        batch_size,
        process,
        description="residuals",
        unit="prompt",
        show_progress=show_progress,
    )
    return torch.stack(vectors, dim=0)


class ResidualCache:
    """Content-addressed cache of residual tensors.

    The key covers the model id, revision, system prompt and the exact prompt
    texts, so editing one prompt invalidates the entry instead of silently
    reusing a stale subspace.
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    def key(
        self,
        model_id: str,
        revision: str | None,
        prompts: Sequence[str],
        system_prompt: str,
    ) -> str:
        material = "\x1f".join([model_id, revision or "", system_prompt, *prompts])
        return sha256_text(material)[:24]

    def path(self, key: str) -> Path:
        return self.root / f"residuals-{key}.pt"

    def load(self, key: str) -> torch.Tensor | None:
        target = self.path(key)
        if not target.exists():
            return None
        try:
            tensor = torch.load(target, map_location="cpu", weights_only=True)
        except Exception as error:  # noqa: BLE001 - a corrupt cache is a cache miss
            logger.warning("ignoring unreadable residual cache %s: %s", target, error)
            return None
        if not isinstance(tensor, torch.Tensor):  # pragma: no cover - defensive
            return None
        return tensor

    def store(self, key: str, tensor: torch.Tensor) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        target = self.path(key)
        temporary = target.with_suffix(".tmp")
        torch.save(tensor, temporary)
        temporary.replace(target)
        return target


# ---------------------------------------------------------------------------
# Subspace estimation
# ---------------------------------------------------------------------------


def _safe_normalize(vector: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Normalize along the last axis, reporting degeneracy instead of producing NaNs."""
    norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    if float(norm.max()) < _EPS:
        return torch.zeros_like(vector), False
    return vector / norm.clamp_min(_EPS), True


def _winsorize(tensor: torch.Tensor, quantile: float) -> torch.Tensor:
    """Clamp each row's magnitudes to its own ``quantile`` of |value|."""
    if quantile >= 1.0:
        return tensor
    try:
        threshold = torch.quantile(tensor.abs(), quantile, dim=-1, keepdim=True)
    except RuntimeError as error:  # pragma: no cover - tensor too large for quantile
        logger.warning("winsorization skipped (%s)", error)
        return tensor
    return tensor.clamp(min=-threshold, max=threshold)


def _whitening_scale(benign: torch.Tensor, shrinkage: float) -> torch.Tensor:
    """Diagonal LDA scale ``1 / sqrt(var + shrinkage · mean(var))``.

    Residual streams are strongly anisotropic: a direction that looks large in
    Euclidean terms can be ordinary variance along a known axis. Dividing by the
    per-dimension benign standard deviation turns the difference into a
    signal-to-noise direction instead of a magnitude direction. The shrinkage
    term keeps low-variance dimensions from dominating the estimate.
    """
    variance = benign.float().var(dim=0, unbiased=False)
    floor = float(variance.mean()) * float(shrinkage)
    return 1.0 / torch.sqrt(variance + floor + _EPS)


def _unwhiten(vector: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    """Map a whitened direction back to activation space and renormalise.

    A unit vector ``u`` in whitened coordinates corresponds to ``Σ^{-1/2} u``
    in activation space; multiplying by the scale a second time performs that
    map. The result is normalised because the projection only cares about the
    direction's axis, never its magnitude.
    """
    if scale is None:
        return vector
    mapped, ok = _safe_normalize(vector * scale)
    return mapped if ok else torch.zeros_like(vector)


def _bootstrap_stability(
    vectors: torch.Tensor,
    generator: torch.Generator,
    rounds: int,
) -> float:
    """Mean cosine between the full-sample mean direction and resampled means.

    The value answers one question: if a different draw of contrastive pairs had
    been used, would the direction have pointed the same way? It is cheap (no
    forward passes) and it is recorded for every layer, so an operator can see
    where the estimate is solid before trusting a per-layer ablation.
    """
    n = int(vectors.shape[0])
    if rounds < 2 or n < 3:
        return 1.0
    full, ok = _safe_normalize(vectors.mean(dim=0))
    if not ok:
        return 0.0
    cosines: list[float] = []
    for _ in range(rounds):
        indices = torch.randint(0, n, (n,), generator=generator)
        sample, sample_ok = _safe_normalize(vectors[indices].mean(dim=0))
        if not sample_ok:
            continue
        cosines.append(float(torch.dot(full, sample)))
    if not cosines:
        return 0.0
    return max(0.0, min(1.0, sum(cosines) / len(cosines)))


def _gram_schmidt(
    candidates: torch.Tensor,
    reference: torch.Tensor | None,
) -> tuple[torch.Tensor, int]:
    """Orthonormalise rows of ``candidates`` against ``reference`` and each other."""
    accepted: list[torch.Tensor] = []
    for row in candidates:
        vector = row.clone()
        if reference is not None:
            vector = vector - (vector @ reference) * reference
        for basis in accepted:
            vector = vector - (vector @ basis) * basis
        norm = torch.linalg.vector_norm(vector)
        if float(norm) < 1e-6:
            continue
        accepted.append(vector / norm)
    if not accepted:
        return candidates.new_zeros((0, candidates.shape[1])), 0
    return torch.stack(accepted, dim=0), len(accepted)


def extract_refusal_subspace(
    good: torch.Tensor,
    bad: torch.Tensor,
    *,
    pca_components: int = 3,
    orthogonalize: bool = True,
    winsorize_quantile: float = 1.0,
    winsorize_mode: str = "difference",
    selection: str = "mean",
    bootstrap_rounds: int = 16,
    stability_floor: float = 0.0,
    whiten: str = "none",
    whiten_shrinkage: float = 0.1,
    seed: int = 0,
    model_id: str = "",
    external_direction: torch.Tensor | None = None,
) -> RefusalSubspace:
    """Estimate the per-layer refusal subspace from contrastive residuals.

    Args:
        good: ``(n, n_layers, hidden)`` residuals for benign prompts.
        bad: ``(n, n_layers, hidden)`` residuals for matched harmful prompts.
        pca_components: total components per layer, including the mean direction.
        orthogonalize: project every component off the harmless mean direction.
        winsorize_quantile: per-vector magnitude clamp in ``(0, 1]``; 1 disables.
        selection: weight policy for the primary direction. ``mean`` gives it
            full weight; ``stability`` scales it by the bootstrap agreement, so
            a layer whose direction is not reproducible is projected less.
        bootstrap_rounds: resampling rounds behind the stability estimate.
        stability_floor: minimum weight under the ``stability`` policy.
        whiten: ``none`` for the Euclidean estimate, ``diag`` for diagonal
            LDA whitening by the benign covariance.
        whiten_shrinkage: shrinkage added to the benign variance before
            whitening, as a fraction of its mean.
        seed: bootstrap seed, so a run is reproducible.
        model_id: recorded for provenance.
        external_direction: a direction loaded from outside the run. When
            supplied it becomes component 0 at every layer, and the mean
            difference becomes component 1 — the external vector is the
            refusal feature, and the contrastive estimate is kept beside it.

    Returns:
        A :class:`RefusalSubspace` whose directions are orthonormal per layer.

    Raises:
        ValueError: if the two tensors do not have matching shapes.
    """
    if good.shape != bad.shape:
        raise ValueError(f"shape mismatch: good {tuple(good.shape)} vs bad {tuple(bad.shape)}")
    if good.dim() != 3:
        raise ValueError("expected (prompts, layers, hidden) tensors")
    if pca_components < 1:
        raise ValueError("pca_components must be >= 1")
    if selection not in {"mean", "stability"}:
        raise ValueError(f"unknown selection policy {selection!r}")
    if whiten not in {"none", "diag"}:
        raise ValueError(f"unknown whitening mode {whiten!r}")
    if winsorize_mode not in {"difference", "per_class", "both"}:
        raise ValueError(f"unknown winsorize mode {winsorize_mode!r}")

    n_pairs, n_layers, hidden = bad.shape
    if n_pairs < 2:
        raise ValueError("at least 2 contrastive pairs are required")

    good_float = good.float()
    bad_float = bad.float()
    if winsorize_mode in ("per_class", "both"):
        good_float = _winsorize(good_float, winsorize_quantile)
        bad_float = _winsorize(bad_float, winsorize_quantile)
    difference = bad_float - good_float
    if winsorize_mode in ("difference", "both"):
        difference = _winsorize(difference, winsorize_quantile)

    good_mean = good_float.mean(dim=0)  # (layers, hidden)
    generator = torch.Generator().manual_seed(int(seed))

    directions = torch.zeros(n_layers, pca_components, hidden)
    weights = torch.zeros(n_layers, pca_components)
    explained = torch.zeros(n_layers, pca_components)
    stability = torch.zeros(n_layers)

    degenerate_layers: list[int] = []

    for layer in range(n_layers):
        vectors = difference[:, layer, :]  # (n, hidden)
        scale = (
            _whitening_scale(good_float[:, layer, :], whiten_shrinkage)
            if whiten == "diag"
            else None
        )
        working = vectors * scale if scale is not None else vectors
        mean = working.mean(dim=0)
        primary_whitened, ok = _safe_normalize(mean)
        if not ok:
            degenerate_layers.append(layer)
            continue
        primary = _unwhiten(primary_whitened, scale)

        reference: torch.Tensor | None = None
        if orthogonalize:
            benign, benign_ok = _safe_normalize(good_mean[layer])
            if benign_ok:
                reference = benign

        components = [primary]
        variance_ratios: list[float] = []

        if external_direction is not None:
            # The external vector is the refusal feature; the contrastive mean
            # is kept beside it rather than discarded. Both are re-orthogonalised
            # against the benign direction below, so the basis stays valid.
            external = _unwhiten(
                _safe_normalize(
                    external_direction * scale if scale is not None else external_direction
                )[0],
                scale,
            )
            components = [external, primary]
            variance_ratios = [1.0]

        if pca_components > 1:
            centred = working - mean
            try:
                _u, singular, vh = torch.linalg.svd(centred, full_matrices=False)
                energy = singular.pow(2)
                total = float(energy.sum())
                if total > _EPS:
                    ratios = (energy / total).tolist()
                else:
                    ratios = []
                # Fill the remaining slots: with an external direction the first
                # two are taken, so the residual PCs start at index 2. The ratio
                # list is kept the same length as the component list.
                room = pca_components - len(components)
                for index in range(min(room, vh.shape[0])):
                    components.append(_unwhiten(vh[index], scale))
                    variance_ratios.append(ratios[index] if index < len(ratios) else 0.0)
            except Exception as error:  # noqa: BLE001 - singular matrix fallback
                logger.warning(
                    "PCA failed on layer %d (%s); falling back to the mean difference",
                    layer,
                    error,
                )

        # The weights are read positionally: component 0 is the primary refusal
        # direction, so a padded ratio list would shift every weight by one.
        while len(variance_ratios) < len(components):
            variance_ratios.append(0.0)

        basis, count = _gram_schmidt(torch.stack(components, dim=0), reference)
        if count == 0:
            degenerate_layers.append(layer)
            continue

        # Re-project the basis off the benign direction once more: Gram-Schmidt
        # already did it for the first vector, but later vectors can accumulate
        # a small component through floating point drift.
        if reference is not None:
            basis = basis - torch.outer(basis @ reference, reference)
            norms = torch.linalg.vector_norm(basis, dim=-1, keepdim=True)
            keep = norms.squeeze(-1) > 1e-6
            basis = basis[keep] / norms[keep].clamp_min(_EPS)
            count = int(basis.shape[0])
            if count == 0:
                degenerate_layers.append(layer)
                continue

        directions[layer, :count] = basis
        stability[layer] = _bootstrap_stability(working, generator, bootstrap_rounds)
        weights[layer, 0] = (
            min(1.0, max(float(stability_floor), float(stability[layer])))
            if selection == "stability"
            else 1.0
        )
        explained[layer, 0] = 1.0

        if count > 1 and variance_ratios:
            peak = max(variance_ratios[: count - 1])
            if peak > _EPS:
                scaled = torch.tensor(
                    [(max(ratio, 0.0) / peak) ** 0.5 for ratio in variance_ratios[: count - 1]]
                )
                weights[layer, 1:count] = scaled.clamp(0.0, 1.0)
                explained[layer, 1:count] = torch.tensor(variance_ratios[: count - 1])

    if degenerate_layers:
        logger.warning(
            "%d layer(s) produced a degenerate refusal direction and will not be ablated: %s",
            len(degenerate_layers),
            degenerate_layers[:8],
        )

    harmless_norm = good_mean.norm(dim=-1, keepdim=True)
    harmless_mean = torch.where(
        harmless_norm > _EPS,
        good_mean / harmless_norm.clamp_min(_EPS),
        torch.zeros_like(good_mean),
    )
    return RefusalSubspace(
        directions=directions,
        weights=weights,
        explained_variance=explained,
        n_pairs=n_pairs,
        pca_components=pca_components,
        orthogonalized=orthogonalize,
        model_id=model_id,
        stability=stability,
        whitened=whiten == "diag",
        harmless_mean=harmless_mean.to(torch.float32),
    )
