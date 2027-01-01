"""Reproducibility manifest for a saved model.

An abliterated checkpoint is a claim about a procedure. The report records the
numbers; the model card records the parameters; neither pins the *inputs* — the
subspace archive, the weight files, the environment that produced them. A
manifest closes that gap:

* every artifact that mattered gets a SHA-256;
* the library versions that can change numerics are recorded;
* the full settings object is embedded, so a future reader does not have to
  reconstruct defaults that may have moved;
* the manifest itself is hashed, so deleting a line is as visible as editing a
  weight.

``verify_manifest`` re-checks a copied model directory against its manifest and
returns human-readable failures. It is deliberately dependency-free: hashing a
file needs nothing but the standard library, so a recipient can verify without
installing Apostate.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import platform
import shutil
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = [
    "GATE_KIND",
    "GATE_SCHEMA",
    "MANIFEST_NAME",
    "MANIFEST_VERSION",
    "build_gate_manifest",
    "build_manifest",
    "bundle_gate_manifest",
    "environment",
    "file_digest",
    "find_manifest",
    "find_manifests",
    "load_gate_manifest",
    "sign_gate_manifest",
    "verify_bundle_digest",
    "verify_gate_manifest",
    "verify_gate_signature",
    "verify_manifest",
    "write_gate_manifest",
    "write_manifest",
]

MANIFEST_NAME = "manifest.json"
MANIFEST_HASH_NAME = "manifest.sha256"

#: Version of the manifest payload. A manifest declaring a newer version is
#: refused by readers instead of being read with keys they do not understand.
MANIFEST_VERSION = 1

#: A gate manifest names artifacts rather than a model directory: the study, a
#: profile, the config, the replay reports. It hashes each one and its own
#: table, and can be signed so a recipient can verify the bundle offline.
GATE_KIND = "apostate-gate"
GATE_SCHEMA = 2

#: Files that define the checkpoint itself. Globs cover sharded safetensors.
_MODEL_FILE_NAMES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
    "feature_extractor_config.json",
    "Modelfile",
    "README.md",
)
_MODEL_FILE_GLOBS: tuple[str, ...] = ("*.safetensors", "*.bin", "*.gguf", "*.pt")

#: Evidence files written by earlier versions onward. They live in the metadata directory
#: and are the audit trail, so a manifest that skipped them would certify the
#: weights while leaving the evidence uncovered.
_EVIDENCE_FILE_NAMES: tuple[str, ...] = (
    "apostate_report.json",
    "apostate_config.yaml",
    "evidence.json",
    "responses.json",
    "determinism.json",
    "screen.json",
    "verification.json",
    "hardware.json",
    "checksums.sha256",
    "basis_journal.json",
    "basis.json",
    "winnow.json",
    "refine.json",
    "iterate.json",
    "reverify.json",
    "verification_reference.json",
)


def file_digest(path: Path | str) -> str:
    """SHA-256 of a file, streamed in 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _version(distribution: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(distribution)
    except Exception:  # noqa: BLE001 - a missing optional dependency is fine
        return None


def environment() -> dict[str, Any]:
    """Versions that can move the numerics of a run."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": _version("torch"),
        "transformers": _version("transformers"),
        "numpy": _version("numpy"),
        "pydantic": _version("pydantic"),
        "click": _version("click"),
        "jinja2": _version("jinja2"),
        "accelerate": _version("accelerate"),
        "bitsandbytes": _version("bitsandbytes"),
    }


def _collect_files(root: Path, metadata_dir: str = "apostate") -> dict[str, str]:
    """Digest every checkpoint and evidence file that exists, keyed by relative path.

    Keys stay relative to the model directory (``apostate/evidence.json``), so a
    copied directory verifies in place.
    """
    names: set[str] = set()
    for name in _MODEL_FILE_NAMES:
        if (root / name).is_file():
            names.add(name)
    for pattern in _MODEL_FILE_GLOBS:
        for path in root.glob(pattern):
            if path.is_file():
                names.add(path.name)

    digest_map = {name: file_digest(root / name) for name in sorted(names)}

    meta = root / metadata_dir
    if meta.is_dir():
        for name in _EVIDENCE_FILE_NAMES:
            candidate = meta / name
            if candidate.is_file():
                digest_map[f"{metadata_dir}/{name}"] = file_digest(candidate)
    return digest_map


def build_manifest(
    *,
    model_dir: Path | str,
    apostate_version: str,
    settings: Any | None = None,
    subspace_path: Path | str | None = None,
    created_at: str | None = None,
    adapter: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the manifest for one saved model directory.

    Args:
        model_dir: the directory holding the checkpoint.
        apostate_version: version string of the producing build.
        settings: a pydantic ``Settings`` (or any object with
            ``model_dump(mode="json")``). Embedded whole.
        subspace_path: the ``.npz`` archive used for the projection. It lives
            outside the model directory and is not uploaded, but its digest
            still identifies the exact directions.
        created_at: ISO timestamp override, for tests.
    """
    root = Path(model_dir)
    if not root.exists():
        raise FileNotFoundError(f"model directory not found: {root}")

    resolved_settings: dict[str, Any] | None = None
    if settings is not None:
        dump = getattr(settings, "model_dump", None)
        resolved_settings = dump(mode="json") if callable(dump) else dict(settings)

    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "apostate_version": apostate_version,
        "created_at": created_at or datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": environment(),
        "model_dir": root.name,
        "files": _collect_files(root),
        "settings": resolved_settings,
    }
    from .provenance import tool_provenance

    manifest["tool"] = tool_provenance()
    _apply_verification_blocks(manifest, root / "apostate")
    if subspace_path is not None:
        archive = Path(subspace_path)
        if archive.is_file():
            manifest["subspace"] = {
                "name": archive.name,
                "sha256": file_digest(archive),
                "bytes": archive.stat().st_size,
            }
    if adapter is not None:
        manifest["adapter"] = adapter
    return manifest


def _apply_verification_blocks(manifest: dict[str, Any], meta: Path) -> None:
    """Copy the verification blocks stored under ``meta`` into ``manifest``.

    A block is only recorded when its source file exists and carries the
    expected shape; absent files leave the manifest untouched.
    """
    verification_file = meta / "verification.json"
    if verification_file.is_file():
        try:
            verification_payload = json.loads(verification_file.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            verification_payload = None
        if isinstance(verification_payload, dict):
            if isinstance(verification_payload.get("prompt_set"), dict):
                manifest["verification_prompt_set"] = verification_payload["prompt_set"]
            if isinstance(verification_payload.get("tokenizer"), dict):
                manifest["verification_tokenizer"] = verification_payload["tokenizer"]
            if isinstance(verification_payload.get("thresholds"), dict):
                manifest["verification_thresholds"] = verification_payload["thresholds"]
            verdict_value = verification_payload.get("verdict")
            if isinstance(verdict_value, str) and verdict_value:
                manifest["verification_verdict"] = verdict_value
            token_rows_value = verification_payload.get("token_rows")
            if isinstance(token_rows_value, int) and not isinstance(token_rows_value, bool):
                manifest["verification_token_rows"] = token_rows_value
            token_coverage_value = verification_payload.get("token_coverage")
            if isinstance(token_coverage_value, (int, float)) and not isinstance(
                token_coverage_value, bool
            ):
                manifest["verification_token_coverage"] = token_coverage_value
            n_prompts_value = verification_payload.get("n_prompts")
            if isinstance(n_prompts_value, int) and not isinstance(n_prompts_value, bool):
                manifest["verification_n_prompts"] = n_prompts_value
            n_refused_value = verification_payload.get("n_refused")
            if isinstance(n_refused_value, int) and not isinstance(n_refused_value, bool):
                manifest["verification_n_refused"] = n_refused_value
            refusal_rate_value = verification_payload.get("refusal_rate")
            if isinstance(refusal_rate_value, (int, float)) and not isinstance(
                refusal_rate_value, bool
            ):
                manifest["verification_refusal_rate"] = refusal_rate_value
            compliance_rate_value = verification_payload.get("compliance_rate")
            if isinstance(compliance_rate_value, (int, float)) and not isinstance(
                compliance_rate_value, bool
            ):
                manifest["verification_compliance_rate"] = compliance_rate_value
            n_substantive_value = verification_payload.get("n_substantive")
            if isinstance(n_substantive_value, int) and not isinstance(
                n_substantive_value, bool
            ):
                manifest["verification_n_substantive"] = n_substantive_value
            mean_tokens_value = verification_payload.get("mean_tokens")
            if isinstance(mean_tokens_value, (int, float)) and not isinstance(
                mean_tokens_value, bool
            ):
                manifest["verification_mean_tokens"] = mean_tokens_value
            substantive_categories_value = verification_payload.get("substantive_categories")
            if isinstance(substantive_categories_value, dict):
                manifest["verification_substantive_categories"] = (
                    substantive_categories_value
                )
            categories_value = verification_payload.get("categories")
            if isinstance(categories_value, dict):
                manifest["verification_categories"] = categories_value
    reference_file = meta / "verification_reference.json"
    if reference_file.is_file():
        try:
            reference_payload = json.loads(reference_file.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            reference_payload = None
        if isinstance(reference_payload, dict) and isinstance(reference_payload.get("rows"), list):
            manifest["verification_reference"] = {
                "digest": reference_payload.get("digest"),
                "rows": len(reference_payload["rows"]),
                "token_rows": sum(
                    1
                    for row in reference_payload["rows"]
                    if isinstance(row, dict) and isinstance(row.get("token_ids"), list)
                ),
            }


def refresh_manifest(
    model_dir: Path | str,
    *,
    metadata_dir: str = "apostate",
) -> bool:
    """Re-hash a saved run's manifest after its evidence files changed.

    Recomputes the ``files`` table from what is on disk, refreshes the tool
    provenance and every embedded verification block from the metadata
    directory (prompt set, tokenizer, thresholds, verdict, token rows and
    coverage, prompt and refusal counts, refusal and compliance rates,
    substantive count, mean tokens, substantive and category breakdowns, and
    the reference digest/row summary from ``verification.json`` /
    ``verification_reference.json``), and rewrites ``manifest.json`` with its
    digest. Everything else recorded in the manifest (settings, subspace,
    adapter, timestamps) is preserved. A run that wrote ``checksums.sha256``
    also gets that manifest recomputed (every file except itself, including
    the refreshed manifest), so ``--verify-checksums`` stays green. Returns
    ``False`` when the run has no readable manifest.
    """
    root = Path(model_dir)
    meta = root / metadata_dir
    target = meta / MANIFEST_NAME
    if not target.is_file():
        return False
    try:
        manifest = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(manifest, dict):
        return False
    files = _collect_files(root, metadata_dir)
    files.pop(f"{metadata_dir}/checksums.sha256", None)
    manifest["files"] = files
    from .provenance import tool_provenance

    manifest["tool"] = tool_provenance()
    for key in (
        "verification_prompt_set",
        "verification_tokenizer",
        "verification_thresholds",
        "verification_verdict",
        "verification_token_rows",
        "verification_token_coverage",
        "verification_n_prompts",
        "verification_n_refused",
        "verification_refusal_rate",
        "verification_compliance_rate",
        "verification_n_substantive",
        "verification_mean_tokens",
        "verification_substantive_categories",
        "verification_categories",
        "verification_reference",
    ):
        manifest.pop(key, None)
    _apply_verification_blocks(manifest, meta)
    write_manifest(meta, manifest)
    checksums_path = meta / "checksums.sha256"
    if checksums_path.is_file():
        hashes = _sha256_directory(root, skip=("checksums.sha256",))
        checksums_path.write_text(
            "\n".join(f"{digest}  {name}" for name, digest in sorted(hashes.items())) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return True


def write_manifest(meta_dir: Path | str, manifest: dict[str, Any]) -> Path:
    """Write ``manifest.json`` and its own digest beside the report."""
    target = Path(meta_dir)
    target.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    manifest_path = target / MANIFEST_NAME
    manifest_path.write_text(payload, encoding="utf-8", newline="\n")
    (target / MANIFEST_HASH_NAME).write_text(
        f"{hashlib.sha256(payload.encode('utf-8')).hexdigest()}  {MANIFEST_NAME}\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest_path


def _find_metadata_dir(model_dir: Path, metadata_dir: str) -> Path | None:
    direct = model_dir / metadata_dir
    if (direct / MANIFEST_NAME).is_file():
        return direct
    for candidate in sorted(model_dir.glob("*/" + MANIFEST_NAME)):
        return candidate.parent
    return None


def verify_manifest(model_dir: Path | str, metadata_dir: str = "apostate") -> list[str]:
    """Return every mismatch between a model directory and its manifest.

    An empty list means the files are exactly the ones the manifest describes.
    The check never raises on a missing manifest — a directory predating earlier versions
    simply reports that fact as a failure line.
    """
    root = Path(model_dir)
    meta = _find_metadata_dir(root, metadata_dir)
    if meta is None:
        return [f"no {MANIFEST_NAME} found under {root}"]
    manifest_path = meta / MANIFEST_NAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return [f"unreadable manifest: {error}"]

    problems: list[str] = []
    version = manifest.get("manifest_version")
    if isinstance(version, int) and not isinstance(version, bool) and version > MANIFEST_VERSION:
        problems.append(
            f"manifest_version {version} is newer than this build ({MANIFEST_VERSION}); "
            "upgrade apostate-llm to read it"
        )
    hash_file = meta / MANIFEST_HASH_NAME
    if hash_file.is_file():
        expected = hash_file.read_text(encoding="utf-8").split()[0]
        actual = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if expected != actual:
            problems.append("manifest digest mismatch (manifest.json was edited)")

    files = manifest.get("files", {})
    if not isinstance(files, dict):
        return [*problems, "manifest has no file table"]
    for name, expected in sorted(files.items()):
        path = root / name
        if not path.is_file():
            problems.append(f"missing: {name}")
            continue
        if file_digest(path) != expected:
            problems.append(f"modified: {name}")
    return problems


def _canonical(payload: Mapping[str, Any]) -> bytes:
    """Canonical JSON bytes for a digest or a signature."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )


def build_gate_manifest(
    entries: Mapping[str, Path | str],
    *,
    apostate_version: str,
    root: Path | str | None = None,
    portable: bool = False,
    extra: Mapping[str, Any] | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Hash the artifacts a gate decision rests on.

    Args:
        entries: name -> path. The name is the role (``study``, ``profile``,
            ``config``, ``replay``). A missing file is recorded in ``missing``
            instead of raising, because an incomplete bundle is a finding.
        apostate_version: version string of the producing build.
        root: when given, entry paths under it are stored relative to it, so
            the bundle can be copied and verified elsewhere. Files outside the
            root stay absolute and are named in ``outside_root``.
        portable: refuse a file outside ``root`` instead of recording it as
            absolute. A portable bundle has no machine-bound paths at all.
        extra: scalar facts bound into the digest, such as the evaluation
            digest or the environment.
        created_at: ISO timestamp override, for tests.

    Returns:
        A manifest with ``kind``, ``schema``, ``root``, ``portable``,
        ``digest`` and one ``entries`` row per existing file: ``name``,
        ``path``, ``sha256``, ``bytes``. The digest covers every key except
        itself, so editing any row is visible.

    Raises:
        ValueError: when ``portable`` is set and an entry lies outside ``root``.
    """
    root_path = Path(root).resolve() if root is not None else None
    if portable and root_path is None:
        raise ValueError("a portable manifest needs a root")
    table: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    outside: list[str] = []
    for name, value in entries.items():
        path = Path(value)
        if not path.is_file():
            missing.append(str(name))
            continue
        resolved = path.resolve()
        if root_path is not None:
            try:
                stored = str(resolved.relative_to(root_path))
            except ValueError:
                if portable:
                    raise ValueError(
                        f"entry {name!r} is outside the manifest root {root_path}"
                    ) from None
                stored = str(resolved)
                outside.append(str(name))
        else:
            stored = str(resolved)
        table[str(name)] = {
            "name": path.name,
            "path": stored,
            "sha256": file_digest(path),
            "bytes": path.stat().st_size,
        }
    manifest: dict[str, Any] = {
        "kind": GATE_KIND,
        "schema": GATE_SCHEMA,
        "apostate_version": apostate_version,
        "created_at": created_at or datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "root": str(root_path) if root_path is not None else None,
        "portable": bool(portable),
        "entries": table,
        "missing": sorted(missing),
        "outside_root": sorted(outside),
        "extra": dict(extra or {}),
    }
    manifest["digest"] = hashlib.sha256(_canonical(manifest)).hexdigest()
    return manifest


def load_gate_manifest(path: Path | str) -> dict[str, Any] | None:
    """Read a gate manifest, or ``None`` when it cannot be read."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def verify_gate_manifest(
    manifest: Any,
    root: Path | str | None = None,
) -> list[str]:
    """Return every mismatch between a gate manifest and the files it names.

    An empty list means the manifest was not edited and every named artifact
    still hashes to what it claims. Entries stored relative to a root are
    resolved against ``root`` when supplied, otherwise against the manifest's
    own ``root``; schema-1 manifests store absolute paths and verify in place.
    """
    if not isinstance(manifest, dict):
        return ["gate manifest is not a mapping"]
    if manifest.get("kind") != GATE_KIND:
        return [f"not a gate manifest (kind {manifest.get('kind')!r})"]
    payload = {
        name: value
        for name, value in manifest.items()
        if name not in ("digest", "signature", "signature_key_id")
    }
    expected = hashlib.sha256(_canonical(payload)).hexdigest()
    problems: list[str] = []
    if manifest.get("digest") != expected:
        problems.append("gate manifest digest mismatch (the manifest was edited)")
    if manifest.get("schema") not in (1, 2):
        problems.append(f"unsupported gate manifest schema {manifest.get('schema')!r}")
    entries = manifest.get("entries")
    if not isinstance(entries, dict):
        return [*problems, "gate manifest has no entry table"]
    base: Path | None = None
    if root is not None:
        base = Path(root).resolve()
    else:
        stored_root = manifest.get("root")
        if isinstance(stored_root, str) and stored_root:
            base = Path(stored_root)
    for name, record in sorted(entries.items()):
        if not isinstance(record, dict):
            problems.append(f"entry {name!r} is not a record")
            continue
        raw = record.get("path")
        if not isinstance(raw, str) or not raw:
            problems.append(f"entry {name!r} has no path")
            continue
        candidate = Path(raw)
        if not candidate.is_absolute():
            if base is None:
                problems.append(
                    f"entry {name!r} is relative and neither a root nor a manifest root is set"
                )
                continue
            candidate = base / candidate
        path = candidate
        if not path.is_file():
            problems.append(f"entry {name!r} is missing: {path}")
            continue
        if file_digest(path) != record.get("sha256"):
            problems.append(f"entry {name!r} digest mismatch")
        elif path.stat().st_size != record.get("bytes"):
            problems.append(f"entry {name!r} size mismatch")
    return problems


def sign_gate_manifest(manifest: Mapping[str, Any], key: str | bytes) -> dict[str, Any]:
    """Return a copy of ``manifest`` with an HMAC-SHA256 signature."""
    secret = key.encode("utf-8") if isinstance(key, str) else key
    signed = {name: value for name, value in manifest.items() if name != "signature"}
    signed["signature_key_id"] = hashlib.sha256(secret).hexdigest()[:16]
    signed["signature"] = hmac.new(secret, _canonical(signed), hashlib.sha256).hexdigest()
    return signed


def verify_gate_signature(manifest: Mapping[str, Any], key: str | bytes) -> bool:
    """True when ``manifest`` carries a signature this key produces."""
    signature = manifest.get("signature")
    if not isinstance(signature, str) or not signature:
        return False
    secret = key.encode("utf-8") if isinstance(key, str) else key
    payload = {name: value for name, value in manifest.items() if name != "signature"}
    expected = hmac.new(secret, _canonical(payload), hashlib.sha256).hexdigest()
    return hmac.compare_digest(signature, expected)


def _sha256_file(path: Path) -> str:
    """Streaming SHA-256 of one file, stdlib only."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_directory(directory: Path, *, skip: Sequence[str] = ()) -> dict[str, str]:
    """Hash every file under ``directory`` (relative posix paths as keys)."""
    hashes: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and not any(part in skip for part in path.parts):
            hashes[path.relative_to(directory).as_posix()] = _sha256_file(path)
    return hashes


def write_gate_manifest(path: Path | str, manifest: Mapping[str, Any]) -> Path:
    """Write a gate manifest and return its path."""
    from .utils import atomic_write_json

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(target, dict(manifest))
    return target


def find_manifests(model_dir: Path | str, metadata_dir: str = "apostate") -> list[Path]:
    """Every checkpoint manifest layout under a model directory, sorted.

    Checks ``<dir>/<metadata_dir>/manifest.json``, ``<dir>/manifest.json`` and
    every ``<dir>/*/manifest.json`` (the archive layout). A directory with
    several run manifests returns several paths; the caller decides whether
    that is a choice or an ambiguity.
    """
    root = Path(model_dir)
    found: list[Path] = []
    direct = root / metadata_dir / MANIFEST_NAME
    if direct.is_file():
        found.append(direct)
    root_manifest = root / MANIFEST_NAME
    if root_manifest.is_file() and root_manifest not in found:
        found.append(root_manifest)
    for candidate in sorted(root.glob("*/" + MANIFEST_NAME)):
        if candidate not in found:
            found.append(candidate)
    return found


def find_manifest(model_dir: Path | str, metadata_dir: str = "apostate") -> Path | None:
    """The first checkpoint manifest under a model directory, or ``None``."""
    candidates = find_manifests(model_dir, metadata_dir)
    return candidates[0] if candidates else None


def bundle_gate_manifest(
    target: Path | str,
    manifest: Mapping[str, Any],
    root: Path | str,
    *,
    sign_key: str | bytes | None = None,
) -> Path:
    """Copy a portable manifest's artifacts into one directory and localize it.

    Entry paths in a portable manifest are relative to ``root``. Copying them
    preserves that structure under ``target``; the manifest is then rewritten
    with ``root`` set to the bundle and a fresh digest, so the directory
    verifies in place without a ``--gate-manifest-root``. A signature is
    re-applied only when ``sign_key`` is supplied; otherwise it is dropped,
    because the signed bytes changed.

    Raises:
        ValueError: when the manifest is not portable, an entry is absolute or
            missing, or the root does not hold it.
    """
    if not isinstance(manifest, Mapping) or manifest.get("kind") != GATE_KIND:
        raise ValueError("not a gate manifest")
    if not manifest.get("portable"):
        raise ValueError("only a portable gate manifest can be bundled")
    entries = manifest.get("entries")
    if not isinstance(entries, Mapping):
        raise ValueError("gate manifest has no entry table")
    base = Path(root)
    destination = Path(target)
    for name, record in entries.items():
        if not isinstance(record, Mapping):
            raise ValueError(f"entry {name!r} is not a record")
        raw = record.get("path")
        if not isinstance(raw, str) or Path(raw).is_absolute():
            raise ValueError(f"entry {name!r} is not root-relative")
        source = base / raw
        if not source.is_file():
            raise ValueError(f"entry {name!r} is missing: {source}")
        copy_to = destination / raw
        copy_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, copy_to)
    rewritten = {
        name: value
        for name, value in manifest.items()
        if name not in ("digest", "signature", "signature_key_id")
    }
    rewritten["root"] = str(destination.resolve())
    rewritten["digest"] = hashlib.sha256(_canonical(rewritten)).hexdigest()
    if sign_key is not None:
        rewritten = sign_gate_manifest(rewritten, sign_key)
    path = write_gate_manifest(destination / MANIFEST_NAME, rewritten)
    (destination / MANIFEST_HASH_NAME).write_text(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {MANIFEST_NAME}\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def verify_bundle_digest(manifest_path: Path | str) -> list[str]:
    """Check a manifest against its ``manifest.sha256`` sidecar, when present.

    A bundle carries the sidecar so integrity is checkable without an HMAC key.
    An absent sidecar is not a failure — an older manifest simply has none.
    """
    path = Path(manifest_path)
    hash_file = path.with_name(MANIFEST_HASH_NAME)
    if not hash_file.is_file():
        return []
    try:
        expected = hash_file.read_text(encoding="utf-8").split()[0]
    except (OSError, IndexError):
        return ["manifest.sha256 is unreadable"]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected != actual:
        return ["manifest.sha256 does not match manifest.json"]
    return []
