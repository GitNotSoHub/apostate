"""The refusal subspace as a first-class, editable object.

Until now the subspace was an intermediate: produced by extraction, consumed by
the projection, and inspected only through a digest. v5.3.0 makes it something
an operator can hold, read, and change:

* **inspect** — per-layer stability, component weights and effective rank;
* **merge** — the union of two subspaces' directions per layer, re-orthogonalised,
  so a refusal feature found in one model can be added to another's basis;
* **truncate** — drop the tail components beyond a rank budget;
* **schedule** — per-layer coefficients, so one layer can be ablated hard while
  its neighbour is barely touched.

Everything here operates on :class:`apostate.extraction.RefusalSubspace` and
leaves the archive format unchanged, so a subspace edited here loads anywhere
Apostate loads.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from .extraction import RefusalSubspace

if TYPE_CHECKING:  # pragma: no cover - import cycle guard
    from .journal import BasisJournal

__all__ = [
    "apply_schedule",
    "export_basis",
    "import_basis",
    "load_subspace",
    "merge_subspaces",
    "renormalize_subspace",
    "restore_subspace",
    "save_subspace",
    "schedule_rows",
    "sign_basis",
    "snapshot_subspace",
    "subspace_diff",
    "subspace_digest_of",
    "subspace_report",
    "subspace_similarity",
    "summarise_subspace",
    "truncate_subspace",
    "validate_subspace",
    "verify_signature",
]


def load_subspace(path: Path | str) -> RefusalSubspace:
    """Load a subspace archive, verifying its digest."""
    return RefusalSubspace.load(path)


def save_subspace(
    subspace: RefusalSubspace,
    path: Path | str,
    *,
    force: bool = False,
    journal: BasisJournal | None = None,
    operation: str = "edit",
    parameters: dict[str, Any] | None = None,
) -> Path:
    """Write a subspace archive with a fresh digest.

    A malformed basis is refused by default: a file that does not validate is
    not a basis an operator should be able to save and later load. ``force``
    writes it anyway, for the repair path that re-orthonormalises first.

    When a ``journal`` is supplied, the save is bound: the entry records the
    operation and the digest of what was written, so the archive and its
    history cannot drift apart.

    Raises:
        ValueError: when the basis is malformed and ``force`` is false.
    """
    problems = validate_subspace(subspace)
    if problems and not force:
        raise ValueError(
            f"refusing to save a malformed basis ({len(problems)} problem(s)); "
            f"first: {problems[0]}. Re-orthonormalise, or pass force=True."
        )
    target = subspace.save(path)
    if journal is not None:
        from .journal import bind

        bind(
            journal,
            operation,
            before=subspace,
            after=subspace,
            parameters=parameters,
        )
    return target


def subspace_digest_of(subspace: RefusalSubspace) -> str:
    """Content digest of an in-memory basis.

    The archive digest covers the file; this covers the basis, so a journal can
    record the state after an edit without writing the archive first. The two
    agree for the same content: the archive stores these arrays unchanged.
    """
    import hashlib

    digest = hashlib.sha256()
    for name, tensor in (
        ("directions", subspace.directions),
        ("weights", subspace.weights),
        ("explained_variance", subspace.explained_variance),
    ):
        array = tensor.detach().to("cpu", torch.float32).contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(array.shape)).encode("utf-8"))
        digest.update(array.numpy().tobytes())
    if subspace.stability is not None:
        array = subspace.stability.detach().to("cpu", torch.float32).contiguous()
        digest.update(b"stability")
        digest.update(str(tuple(array.shape)).encode("utf-8"))
        digest.update(array.numpy().tobytes())
    harmless_mean = getattr(subspace, "harmless_mean", None)
    if harmless_mean is not None:
        array = harmless_mean.detach().to("cpu", torch.float32).contiguous()
        digest.update(b"harmless_mean")
        digest.update(str(tuple(array.shape)).encode("utf-8"))
        digest.update(array.numpy().tobytes())
    return digest.hexdigest()


def export_basis(subspace: RefusalSubspace, path: Path | str) -> Path:
    """Write the basis as JSON: directions, weights and per-layer metadata.

    The archive is the canonical form; JSON is the portable one. A reader
    outside Apostate can load the arrays without numpy, and the file carries
    the digest so the export can be checked against the archive it came from.

    Returns:
        The path written.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "apostate-basis",
        "version": 1,
        "model_id": subspace.model_id,
        "n_layers": subspace.n_layers,
        "hidden_size": subspace.hidden_size,
        "pca_components": subspace.pca_components,
        "n_pairs": subspace.n_pairs,
        "orthogonalized": subspace.orthogonalized,
        "whitened": subspace.whitened,
        "digest": subspace_digest_of(subspace),
        "directions": subspace.directions.detach().to("cpu", torch.float32).tolist(),
        "weights": subspace.weights.detach().to("cpu", torch.float32).tolist(),
        "explained_variance": subspace.explained_variance.detach()
        .to("cpu", torch.float32)
        .tolist(),
        "stability": (
            subspace.stability.detach().to("cpu", torch.float32).tolist()
            if subspace.stability is not None
            else None
        ),
    }
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return target


def import_basis(path: Path | str) -> RefusalSubspace:
    """Read a basis written by :func:`export_basis`.

    The digest is recomputed and compared: a JSON file that has been edited by
    hand is refused rather than loaded as if it were the basis it claims to be.

    Raises:
        ValueError: on a foreign format, a shape mismatch, or a digest mismatch.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"no basis file at {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("format") != "apostate-basis":
        raise ValueError(f"{source}: not an apostate-basis file")

    def _tensor(key: str) -> torch.Tensor:
        return torch.tensor(payload[key], dtype=torch.float32)

    subspace = RefusalSubspace(
        directions=_tensor("directions"),
        weights=_tensor("weights"),
        explained_variance=_tensor("explained_variance"),
        n_pairs=int(payload["n_pairs"]),
        pca_components=int(payload["pca_components"]),
        orthogonalized=bool(payload["orthogonalized"]),
        model_id=str(payload.get("model_id", "")),
        stability=(
            torch.tensor(payload["stability"], dtype=torch.float32)
            if payload.get("stability") is not None
            else None
        ),
        whitened=bool(payload.get("whitened", False)),
    )
    recorded = payload.get("digest")
    actual = subspace_digest_of(subspace)
    if recorded is not None and actual != recorded:
        raise ValueError(
            f"{source}: digest mismatch (recorded {recorded[:12]}…, computed {actual[:12]}…)"
        )
    return subspace


def sign_basis(
    path: Path | str, key_path: Path | str, *, algorithm: str = "sha256"
) -> dict[str, Any]:
    """Sign a basis file with HMAC-SHA256 and write the signature beside it.

    A basis is a claim about a model. Signing binds the file to a holder: a
    recipient with the key checks the signature, then the digest, and knows both
    the content and the source.

    Args:
        path: the basis file (``.json`` or ``.npz``).
        key_path: file holding the shared secret.
        algorithm: hash name passed to ``hmac.new``.

    Returns:
        ``{"file", "digest", "signature", "algorithm"}``.

    Raises:
        FileNotFoundError: when the basis or the key is missing.
    """
    import hashlib
    import hmac

    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"no basis file at {target}")
    key_file = Path(key_path)
    if not key_file.is_file():
        raise FileNotFoundError(f"no signing key at {key_file}")

    body = target.read_bytes()
    digest = hashlib.sha256(body).hexdigest()
    signature = hmac.new(
        key_file.read_bytes().strip(), digest.encode("utf-8"), algorithm
    ).hexdigest()
    payload = {
        "file": target.name,
        "digest": digest,
        "signature": signature,
        "algorithm": algorithm,
    }
    signature_path = target.with_suffix(target.suffix + ".sig")
    signature_path.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return payload


def verify_signature(path: Path | str, key_path: Path | str) -> dict[str, Any]:
    """Check a basis file against its ``.sig`` and its content digest.

    Args:
        path: the basis file.
        key_path: the shared secret.

    Returns:
        ``{"ok", "reason", "expected", "actual"}``.

    Raises:
        FileNotFoundError: when the basis, the signature or the key is missing.
    """
    import hashlib
    import hmac

    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"no basis file at {target}")
    signature_path = target.with_suffix(target.suffix + ".sig")
    if not signature_path.is_file():
        raise FileNotFoundError(f"no signature at {signature_path}")
    key_file = Path(key_path)
    if not key_file.is_file():
        raise FileNotFoundError(f"no signing key at {key_file}")

    payload = json.loads(signature_path.read_text(encoding="utf-8"))
    algorithm = str(payload.get("algorithm", "sha256"))
    actual_digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if actual_digest != payload.get("digest"):
        return {
            "ok": False,
            "reason": "content digest does not match the signed digest",
            "expected": payload.get("digest"),
            "actual": actual_digest,
        }

    expected = str(payload.get("signature", ""))
    computed = hmac.new(
        key_file.read_bytes().strip(), actual_digest.encode("utf-8"), algorithm
    ).hexdigest()
    return {
        "ok": hmac.compare_digest(computed, expected),
        "reason": "signature valid"
        if hmac.compare_digest(computed, expected)
        else "signature mismatch",
        "expected": expected,
        "actual": computed,
    }


def summarise_subspace(subspace: RefusalSubspace) -> dict[str, Any]:
    """Per-layer and aggregate facts about a subspace."""
    per_layer: list[dict[str, Any]] = []
    for layer in range(subspace.n_layers):
        directions, weights = subspace.layer(layer)
        norms = torch.linalg.vector_norm(directions, dim=-1)
        per_layer.append(
            {
                "layer": layer,
                "components": int(subspace.pca_components),
                "carrying": int((weights.abs() > 0).sum()),
                "stability": (
                    float(subspace.stability[layer]) if subspace.stability is not None else None
                ),
                "mean_direction_norm": float(norms.mean()) if norms.numel() else 0.0,
                # The weight the projection actually reads at this layer, after
                # any schedule. A layer can carry a direction and still be
                # damped to zero by its coefficient.
                "effective_weights": [float(value) for value in weights],
            }
        )
    return {
        "model_id": subspace.model_id,
        "n_layers": subspace.n_layers,
        "hidden_size": subspace.hidden_size,
        "pca_components": subspace.pca_components,
        "n_pairs": subspace.n_pairs,
        "orthogonalized": subspace.orthogonalized,
        "whitened": subspace.whitened,
        "effective_components": subspace.effective_components,
        "stability_mean": subspace.stability_mean,
        "per_layer": per_layer,
    }


def merge_subspaces(
    base: RefusalSubspace,
    extra: RefusalSubspace,
    *,
    rank: int | None = None,
) -> RefusalSubspace:
    """Union two subspaces' directions per layer, re-orthogonalised.

    The base's directions come first, so the merge preserves the base's primary
    refusal direction and appends only what the extra subspace adds. When the
    combined basis exceeds ``rank``, the tail is dropped.

    Raises:
        ValueError: when the two subspaces do not share a width.
    """
    if base.hidden_size != extra.hidden_size:
        raise ValueError(f"width mismatch: base {base.hidden_size}, extra {extra.hidden_size}")
    layers = min(base.n_layers, extra.n_layers)
    keep = rank if rank is not None else base.pca_components
    if keep < 1:
        raise ValueError("rank must be >= 1")

    directions = torch.zeros(layers, keep, base.hidden_size)
    weights = torch.zeros(layers, keep)
    explained = torch.zeros(layers, keep)
    lost: list[int] = []

    for layer in range(layers):
        candidates = [
            vector
            for vector in base.directions[layer]
            if float(torch.linalg.vector_norm(vector)) > 1e-9
        ]
        candidates += [
            vector
            for vector in extra.directions[layer]
            if float(torch.linalg.vector_norm(vector)) > 1e-9
        ]

        accepted: list[torch.Tensor] = []
        for row in candidates:
            vector = row.clone()
            for basis in accepted:
                vector = vector - (vector @ basis) * basis
            norm = float(torch.linalg.vector_norm(vector))
            if norm < 1e-6:
                continue
            accepted.append(vector / norm)
            if len(accepted) >= keep:
                break

        # A rank budget that cannot hold the base's primary direction would
        # silently drop the refusal feature and keep only what the extra added.
        # That is the one merge that looks successful and is not.
        if (
            base.weights[layer].abs().max() > 0
            and accepted
            and float(torch.dot(accepted[0], base.directions[layer, 0])) < 1 - 1e-3
        ):
            lost.append(layer)

        for index, vector in enumerate(accepted):
            directions[layer, index] = vector
            # The base's own weight is preserved; an appended direction is
            # scaled by the extra's weight at the same position, or 1.0.
            if index < base.weights.shape[1]:
                weights[layer, index] = float(base.weights[layer, index])
            elif index - base.weights.shape[1] < extra.weights.shape[1]:
                weights[layer, index] = float(extra.weights[layer, index - base.weights.shape[1]])
            else:
                weights[layer, index] = 1.0
            explained[layer, index] = 1.0 / (index + 1)

    if lost:
        raise ValueError(
            f"rank {keep} drops the base's primary direction at layer(s) "
            f"{lost[:8]}; raise the rank or merge with the base first"
        )

    return RefusalSubspace(
        directions=directions,
        weights=weights,
        explained_variance=explained,
        n_pairs=max(base.n_pairs, extra.n_pairs),
        pca_components=keep,
        orthogonalized=base.orthogonalized or extra.orthogonalized,
        model_id=f"{base.model_id}+{extra.model_id}",
        stability=(
            torch.maximum(base.stability[:layers], extra.stability[:layers])
            if base.stability is not None and extra.stability is not None
            else None
        ),
        whitened=base.whitened or extra.whitened,
    )


def validate_subspace(subspace: RefusalSubspace, *, atol: float = 1e-4) -> list[str]:
    """Report every way a subspace is malformed.

    An edited basis can be wrong in ways a digest cannot see: the directions
    stop being orthonormal, a weight leaves ``[0, 1]``, or a layer ends up with
    no direction at all. Each is returned as a line a reader can act on, rather
    than raising on the first one.

    Args:
        subspace: the basis to check.
        atol: tolerance for the orthonormality test.

    Returns:
        A list of problems; empty means the basis is well-formed.
    """
    problems: list[str] = []
    if subspace.n_layers < 1:
        return ["no layers"]
    if subspace.hidden_size < 1:
        problems.append("empty hidden size")
    if subspace.directions.shape[:2] != (subspace.n_layers, subspace.pca_components):
        problems.append(
            f"directions shape {tuple(subspace.directions.shape)} does not match "
            f"({subspace.n_layers}, {subspace.pca_components}, hidden)"
        )
    if subspace.weights.shape != (subspace.n_layers, subspace.pca_components):
        problems.append(
            f"weights shape {tuple(subspace.weights.shape)} does not match "
            f"({subspace.n_layers}, {subspace.pca_components})"
        )

    for layer in range(subspace.n_layers):
        basis = subspace.directions[layer]
        norms = torch.linalg.vector_norm(basis, dim=-1)
        for index in range(basis.shape[0]):
            norm = float(norms[index])
            if norm < 1e-6:
                continue
            if abs(norm - 1.0) > atol:
                problems.append(f"layer {layer} component {index} has norm {norm:.4f}")
        if basis.shape[0]:
            # Empty slots are skipped before the orthonormality test: a zero row
            # would make the Gram diagonal 1 and read as non-orthonormal.
            keep = [index for index in range(basis.shape[0]) if float(norms[index]) >= 1e-6]
            if len(keep) > 1:
                kept = basis[keep]
                gram = kept @ kept.T
                identity = torch.eye(kept.shape[0], dtype=gram.dtype)
                if float((gram - identity).abs().max()) > atol:
                    problems.append(f"layer {layer} directions are not orthonormal")
        if float(subspace.weights[layer].abs().max()) > 1.0 + atol:
            problems.append(f"layer {layer} has a weight above 1.0")
        if float(subspace.weights[layer].min()) < -atol:
            problems.append(f"layer {layer} has a negative weight")
        if float(norms.max()) < 1e-6:
            problems.append(f"layer {layer} has no direction")
    return problems


def renormalize_subspace(subspace: RefusalSubspace) -> RefusalSubspace:
    """Re-orthonormalise every layer, dropping empty slots.

    An external edit can leave a basis that is nearly orthonormal but not
    quite; this restores it without changing the span. The primary direction
    is kept first, so the refusal feature stays component 0.
    """
    directions = torch.zeros_like(subspace.directions)
    weights = torch.zeros_like(subspace.weights)
    explained = torch.zeros_like(subspace.explained_variance)

    for layer in range(subspace.n_layers):
        accepted: list[torch.Tensor] = []
        source_weights: list[float] = []
        source_explained: list[float] = []
        for index, row in enumerate(subspace.directions[layer]):
            if float(torch.linalg.vector_norm(row)) < 1e-6:
                continue
            vector = row.clone()
            for basis in accepted:
                vector = vector - (vector @ basis) * basis
            norm = float(torch.linalg.vector_norm(vector))
            if norm < 1e-6:
                continue
            accepted.append(vector / norm)
            source_weights.append(float(subspace.weights[layer, index]))
            source_explained.append(float(subspace.explained_variance[layer, index]))
            if len(accepted) >= subspace.pca_components:
                break
        for index, vector in enumerate(accepted):
            directions[layer, index] = vector
            weights[layer, index] = source_weights[index]
            explained[layer, index] = source_explained[index]

    return RefusalSubspace(
        directions=directions,
        weights=weights,
        explained_variance=explained,
        n_pairs=subspace.n_pairs,
        pca_components=subspace.pca_components,
        orthogonalized=subspace.orthogonalized,
        model_id=subspace.model_id,
        stability=subspace.stability.clone() if subspace.stability is not None else None,
        whitened=subspace.whitened,
        harmless_mean=subspace.harmless_mean,
    )


def subspace_similarity(a: RefusalSubspace, b: RefusalSubspace) -> dict[str, Any]:
    """Cosine agreement of the primary directions, per layer and overall.

    Two bases with the same primary direction are the same refusal feature,
    however differently they were produced. The measure is reported when a
    merge combines subspaces from different models, so the operator sees
    whether the merge adds a feature or restates one.
    """
    layers = min(a.n_layers, b.n_layers)
    per_layer: list[dict[str, Any]] = []
    cosines: list[float] = []
    for layer in range(layers):
        left = a.directions[layer, 0]
        right = b.directions[layer, 0]
        denominator = float(torch.linalg.vector_norm(left)) * float(torch.linalg.vector_norm(right))
        cosine = float(torch.dot(left, right)) / denominator if denominator > 1e-9 else 0.0
        cosines.append(cosine)
        per_layer.append({"layer": layer, "cosine": cosine})
    mean = sum(cosines) / len(cosines) if cosines else 0.0
    return {"mean_cosine": mean, "per_layer": per_layer, "layers": layers}


def subspace_diff(a: RefusalSubspace, b: RefusalSubspace) -> dict[str, Any]:
    """What changed between two bases, per layer.

    An edit is only meaningful if its effect is visible. For each layer the
    diff names the components that were added, the ones that were dropped, the
    cosine rotation of the shared ones, and the weight movement.

    Args:
        a: the earlier basis.
        b: the later basis.

    Returns:
        Counts at the top (``added``, ``removed``, ``rotated``, ``mean_cosine``,
        ``weight_delta``) and a per-layer row below.
    """
    layers = min(a.n_layers, b.n_layers)
    per_layer: list[dict[str, Any]] = []
    added = 0
    removed = 0
    rotated = 0
    cosines: list[float] = []
    weight_deltas: list[float] = []

    for layer in range(layers):
        left = a.directions[layer]
        right = b.directions[layer]
        left_norms = torch.linalg.vector_norm(left, dim=-1)
        right_norms = torch.linalg.vector_norm(right, dim=-1)

        # A component is shared when it has a near-parallel partner in the other
        # basis; everything else is added or removed.
        gram = right @ left.T
        shared_right: set[int] = set()
        shared_left: set[int] = set()
        layer_rotations: list[float] = []
        for index in range(right.shape[0]):
            if float(right_norms[index]) < 1e-6:
                continue
            best = int(gram[index].argmax())
            if float(gram[index, best]) > 1 - 1e-3 and float(left_norms[best]) > 1e-6:
                shared_right.add(index)
                shared_left.add(best)
                layer_rotations.append(float(gram[index, best]))

        layer_added = int(right.shape[0] - len(shared_right))
        layer_removed = int(left.shape[0] - len(shared_left))
        added += layer_added
        removed += layer_removed
        rotated += len(layer_rotations)
        cosines.extend(layer_rotations)

        # The two bases may carry different component counts; pad the shorter
        # weight row with zeros so the movement is measured over the union.
        width = max(a.weights.shape[1], b.weights.shape[1])
        left_row = torch.zeros(width)
        right_row = torch.zeros(width)
        left_row[: a.weights.shape[1]] = a.weights[layer]
        right_row[: b.weights.shape[1]] = b.weights[layer]
        weight_delta = float((right_row - left_row).abs().sum())
        weight_deltas.append(weight_delta)
        per_layer.append(
            {
                "layer": layer,
                "added": layer_added,
                "removed": layer_removed,
                "shared": len(layer_rotations),
                "mean_cosine": (
                    sum(layer_rotations) / len(layer_rotations) if layer_rotations else None
                ),
                "weight_delta": weight_delta,
            }
        )

    return {
        "layers": layers,
        "added": added,
        "removed": removed,
        "rotated": rotated,
        "mean_cosine": sum(cosines) / len(cosines) if cosines else None,
        "weight_delta": sum(weight_deltas),
        "per_layer": per_layer,
    }


def subspace_report(subspace: RefusalSubspace) -> dict[str, Any]:
    """Validation as counts, for a report or a JSON reader.

    ``validate_subspace`` returns lines; this returns the same finding as
    ``{"ok", "problems", "counts"}`` so a caller can branch on a number.
    """
    problems = validate_subspace(subspace)
    return {
        "ok": not problems,
        "problems": problems,
        "counts": {
            "layers": subspace.n_layers,
            "components": subspace.pca_components,
            "effective": subspace.effective_components,
        },
    }


def snapshot_subspace(subspace: RefusalSubspace, directory: Path | str) -> Path:
    """Write the basis to ``directory`` as ``before.npz``.

    An edit is reversible only if the pre-edit basis survives it. The snapshot
    is a normal archive, so it loads anywhere Apostate loads.
    """
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    return subspace.save(target / "before.npz")


def restore_subspace(directory: Path | str) -> RefusalSubspace:
    """Load the ``before.npz`` written by :func:`snapshot_subspace`."""
    source = Path(directory) / "before.npz"
    if not source.is_file():
        raise FileNotFoundError(f"no subspace snapshot in {directory}")
    return RefusalSubspace.load(source)


def truncate_subspace(subspace: RefusalSubspace, rank: int) -> RefusalSubspace:
    """Drop the tail components beyond ``rank``.

    The primary direction is always kept; a rank of zero is rejected.
    """
    if rank < 1:
        raise ValueError("rank must be >= 1")
    keep = min(rank, subspace.pca_components)
    if keep == subspace.pca_components:
        return subspace
    return RefusalSubspace(
        directions=subspace.directions[:, :keep, :].clone(),
        weights=subspace.weights[:, :keep].clone(),
        explained_variance=subspace.explained_variance[:, :keep].clone(),
        n_pairs=subspace.n_pairs,
        pca_components=keep,
        orthogonalized=subspace.orthogonalized,
        model_id=subspace.model_id,
        stability=subspace.stability.clone() if subspace.stability is not None else None,
        whitened=subspace.whitened,
        harmless_mean=subspace.harmless_mean,
    )


def schedule_rows(
    schedule: dict[int, float],
    *,
    n_rows: int,
    n_blocks: int,
) -> dict[int, float]:
    """Translate a block-indexed schedule to subspace row indices.

    A subspace carries one row per residual write, embedding included, so block
    ``L`` is row ``L + 1``. ``--schedule`` and the probe fold-back speak block
    layers; :func:`apply_schedule` speaks rows. This function is the one place
    the two are reconciled, so no caller has to remember the offset and the
    probe round-trip cannot land on the layer before the one it measured.

    Args:
        schedule: block layer → coefficient.
        n_rows: rows in the target subspace.
        n_blocks: transformer blocks in the model.

    Returns:
        A row-indexed schedule.

    Raises:
        ValueError: on a non-finite or negative coefficient, or a block outside
            the model.
    """
    offset = 1 if n_rows > n_blocks else 0
    rows: dict[int, float] = {}
    for layer, coefficient in schedule.items():
        block = int(layer)
        if not 0 <= block < n_blocks:
            raise ValueError(f"schedule layer {block} is outside the model (0-{n_blocks - 1})")
        value = float(coefficient)
        if not math.isfinite(value):
            raise ValueError(f"schedule layer {block} has a non-finite coefficient")
        if value < 0.0:
            raise ValueError(f"schedule layer {block} has a negative coefficient")
        rows[block + offset] = value
    return rows


def apply_schedule(
    subspace: RefusalSubspace,
    schedule: dict[int, float],
) -> RefusalSubspace:
    """Scale each layer's component weights by a per-layer coefficient.

    A layer absent from the schedule is left untouched. The directions are
    unchanged — only the weight the projection reads moves, so the schedule is
    a pure re-weighting of an existing basis.

    Raises:
        ValueError: on a negative coefficient or a layer outside the model.
    """
    if not schedule:
        return subspace
    weights = subspace.weights.clone()
    for layer, coefficient in schedule.items():
        if not 0 <= layer < weights.shape[0]:
            raise ValueError(
                f"schedule layer {layer} is outside the model (0-{weights.shape[0] - 1})"
            )
        if coefficient < 0:
            raise ValueError(f"schedule layer {layer} has a negative coefficient")
        weights[layer] = weights[layer] * float(coefficient)
    return RefusalSubspace(
        directions=subspace.directions.clone(),
        weights=weights,
        explained_variance=subspace.explained_variance.clone(),
        n_pairs=subspace.n_pairs,
        pca_components=subspace.pca_components,
        orthogonalized=subspace.orthogonalized,
        model_id=subspace.model_id,
        stability=subspace.stability.clone() if subspace.stability is not None else None,
        whitened=subspace.whitened,
        harmless_mean=subspace.harmless_mean,
    )


def read_schedule(path: Path | str) -> dict[int, float]:
    """Read a per-layer schedule from JSON (``{"12": 1.2}``) or YAML."""
    target = Path(path)
    text = target.read_text(encoding="utf-8")
    if target.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        raw = yaml.safe_load(text) or {}
    else:
        raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError(f"{target}: schedule must be a mapping of layer to coefficient")
    schedule: dict[int, float] = {}
    for key, value in raw.items():
        try:
            layer = int(key)
        except (TypeError, ValueError):
            raise ValueError(f"{target}: schedule key {key!r} is not a layer index") from None
        try:
            coefficient = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"{target}: schedule layer {layer} has a non-numeric coefficient"
            ) from None
        if not math.isfinite(coefficient):
            raise ValueError(f"{target}: schedule layer {layer} is not finite")
        if coefficient < 0.0:
            raise ValueError(f"{target}: schedule layer {layer} is negative")
        schedule[layer] = coefficient
    return schedule
