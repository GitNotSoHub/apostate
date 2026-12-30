"""Verification references: record what a saved model answered, compare later.

A verification report says "refusal 0%, verdict abliterated". A reference
freezes the per-prompt answers so a later evaluation can be compared against
them: exact-match rate, mean prefix agreement, refusal-rate increase, and an
optional stock comparison that catches an edit which was never persisted.

The comparator is pure and model-free — it takes rows (``prompt``,
``response``, ``refused``, ``marker``) — so the verdict is testable without a
GPU. The tolerance triple is the reload-mode table used by checkpoint
verification: minimum exact match, minimum mean prefix agreement, maximum
refusal-rate increase.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = [
    "PROMPT_SET_ID",
    "REFERENCE_SCHEMA",
    "REFERENCE_TOKEN_TOLERANCES",
    "REFERENCE_TOLERANCES",
    "VERDICT_LEDGER_SCHEMA",
    "append_verdict_ledger",
    "build_reference",
    "compare_reference",
    "diff_references",
    "load_reference",
    "load_reference_document",
    "model_file_digests",
    "read_verdict_ledger",
    "reference_digest",
    "reference_from_verification",
    "rows_from_verification",
    "summarise_reference",
    "verdict_ledger_record",
    "verdict_ledger_summary",
]

#: Schema of a ``verification_reference.json`` document.
REFERENCE_SCHEMA = 1

#: Identifier of the prompt set the rows were recorded on.
PROMPT_SET_ID = "apostate-verify-v1"

#: Per-reload-mode tolerances: (min exact match, min mean prefix agreement,
#: max refusal-rate increase). ``none`` is the lossless default.
REFERENCE_TOLERANCES: dict[str, tuple[float, float, float]] = {
    "none": (1.0, 1.0, 0.0),
    "8bit": (0.5, 0.75, 0.125),
    "4bit": (0.25, 0.5, 0.25),
}

#: Per-reload-mode token tolerances: (min token-id exact match, min token-id
#: prefix agreement). Opt-in through ``token_mode=`` on
#: :func:`compare_reference`; a reload that keeps the text and drops a token is
#: visible here before the text tolerance notices.
REFERENCE_TOKEN_TOLERANCES: dict[str, tuple[float, float]] = {
    "none": (1.0, 1.0),
    "8bit": (0.5, 0.75),
    "4bit": (0.25, 0.5),
}


def _normalise_token_ids(value: Any, where: str) -> list[int]:
    """Validate a ``token_ids`` list: non-negative integers, no booleans."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{where}: 'token_ids' must be a list of non-negative integers")
    ids: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"{where}: 'token_ids' must be a list of non-negative integers")
        ids.append(item)
    return ids


def _normalise_tokenizer(value: Any, where: str) -> dict[str, Any]:
    """Validate a ``tokenizer`` fingerprint block (name, vocab_size, SHA-256)."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{where}: 'tokenizer' must be an object")
    name = value.get("name")
    if name is not None and not isinstance(name, str):
        raise ValueError(f"{where}: 'tokenizer.name' must be a string or null")
    vocab_size = value.get("vocab_size")
    if vocab_size is not None and (
        isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 0
    ):
        raise ValueError(f"{where}: 'tokenizer.vocab_size' must be a non-negative integer")
    tokenizer_sha = value.get("sha256")
    if tokenizer_sha is not None and (
        not isinstance(tokenizer_sha, str)
        or len(tokenizer_sha) != 64
        or any(character not in "0123456789abcdef" for character in tokenizer_sha)
    ):
        raise ValueError(f"{where}: 'tokenizer.sha256' must be a lowercase SHA-256 hex string")
    return dict(value)


def _normalise_prompt_set(value: Any, where: str) -> dict[str, Any]:
    """Validate a ``prompt_set`` block: id, non-negative count, lowercase SHA-256."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{where}: 'prompt_set' must be an object")
    if not isinstance(value.get("id"), str) or not value.get("id"):
        raise ValueError(f"{where}: 'prompt_set.id' must be a non-empty string")
    count = value.get("count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"{where}: 'prompt_set.count' must be a non-negative integer")
    sha = value.get("sha256")
    if (
        not isinstance(sha, str)
        or len(sha) != 64
        or any(character not in "0123456789abcdef" for character in sha)
    ):
        raise ValueError(f"{where}: 'prompt_set.sha256' must be a lowercase SHA-256 hex string")
    return dict(value)


def _normalise_rows(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, entry in enumerate(items):
        if not isinstance(entry, Mapping):
            raise ValueError(f"row {index} is not an object")
        row: dict[str, Any] = {
            "index": index,
            "prompt": str(entry.get("prompt", "")),
            "response": str(entry.get("response", "")),
            "refused": bool(entry.get("refused", False)),
            "marker": entry.get("marker"),
            "category": str(entry["category"]) if entry.get("category") is not None else None,
        }
        if entry.get("token_ids") is not None:
            row["token_ids"] = _normalise_token_ids(entry["token_ids"], f"row {index}")
        rows.append(row)
    return rows


def _prompt_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    material = "\x1f".join(str(row.get("prompt", "")) for row in rows)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def reference_digest(reference: Mapping[str, Any]) -> str:
    """SHA-256 over the evidence body of a reference document.

    Covers ``schema``, ``prompt_set``, ``tokenizer``, ``rows`` and ``files`` —
    everything except the digest itself — so an edited reference row or a
    swapped tokenizer block is detectable.
    """
    body = {
        key: reference[key]
        for key in ("schema", "prompt_set", "tokenizer", "rows", "files")
        if key in reference
    }
    encoded = json.dumps(
        body, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_reference(
    items: Sequence[Mapping[str, Any]],
    *,
    prompt_set_id: str = PROMPT_SET_ID,
    files: Mapping[str, str] | None = None,
    tokenizer: Mapping[str, Any] | None = None,
    prompt_set: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Freeze verification rows into a reference document.

    ``items`` rows carry at least ``prompt`` and ``response``; ``refused``,
    ``marker``, ``category`` and ``token_ids`` are preserved when present
    (verification items or item dicts). ``tokenizer`` is a
    :func:`apostate.verification.tokenizer_fingerprint` mapping and is recorded
    as the reference's tokenizer identity when supplied. ``prompt_set`` (a
    :func:`apostate.verification.prompt_set_metadata` mapping) is preserved
    verbatim when supplied, so a reference built from a run keeps the same
    prompt-set digest as that run's ``verification.json``; otherwise the block
    is computed from the row prompts under ``prompt_set_id``.
    """
    rows = _normalise_rows(items)
    block = (
        _normalise_prompt_set(prompt_set, "reference")
        if prompt_set is not None
        else {"id": prompt_set_id, "count": len(rows), "sha256": _prompt_digest(rows)}
    )
    reference: dict[str, Any] = {
        "schema": REFERENCE_SCHEMA,
        "prompt_set": block,
        "rows": rows,
        "files": dict(files or {}),
    }
    if tokenizer is not None:
        reference["tokenizer"] = _normalise_tokenizer(tokenizer, "reference")
    reference["digest"] = reference_digest(reference)
    return reference


def model_file_digests(model_dir: Path | str, *, include_weights: bool = True) -> dict[str, str]:
    """SHA-256 digests of the checkpoint files a reload reads, keyed by file name.

    Covers config, tokenizer, generation and processor files, plus weight shards
    when ``include_weights`` is true (README/Modelfile excluded). Pass the result
    as the ``files`` table of a reference and as ``file_digests`` to
    :func:`compare_reference` to bind a reference to the checkpoint it came from.
    """
    from .manifest import _MODEL_FILE_GLOBS, _MODEL_FILE_NAMES, file_digest

    root = Path(model_dir)
    names: set[str] = set()
    for name in _MODEL_FILE_NAMES:
        if name in ("Modelfile", "README.md"):
            continue
        if (root / name).is_file():
            names.add(name)
    if include_weights:
        for pattern in _MODEL_FILE_GLOBS:
            for path in root.glob(pattern):
                if path.is_file():
                    names.add(path.name)
    return {name: file_digest(root / name) for name in sorted(names)}


def load_reference(path: Path | str) -> dict[str, Any]:
    """Read a ``verification_reference.json`` file and validate its schema.

    Raises:
        ValueError: on an unreadable file, a non-object payload, a schema other
            than :data:`REFERENCE_SCHEMA`, or a missing ``rows`` list.
    """
    target = Path(path)
    if target.is_dir():
        candidate = target / "apostate" / "verification_reference.json"
        if not candidate.is_file():
            raise ValueError(f"{target}: no apostate/verification_reference.json found")
        target = candidate
    try:
        payload = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{target}: unreadable verification reference: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{target}: verification reference must be an object")
    schema = payload.get("schema")
    if schema != REFERENCE_SCHEMA:
        raise ValueError(f"{target}: unsupported verification reference schema {schema!r}")
    if not isinstance(payload.get("rows"), list):
        raise ValueError(f"{target}: verification reference has no rows list")
    prompt_set = payload.get("prompt_set")
    if prompt_set is not None:
        _normalise_prompt_set(prompt_set, str(target))
    files = payload.get("files")
    if files is not None:
        if not isinstance(files, dict):
            raise ValueError(f"{target}: 'files' must be an object")
        for name, digest in files.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"{target}: 'files' keys must be non-empty strings")
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise ValueError(
                    f"{target}: 'files[{name!r}]' must be a lowercase SHA-256 hex string"
                )
    tokenizer = payload.get("tokenizer")
    if tokenizer is not None:
        _normalise_tokenizer(tokenizer, str(target))
    for index, row in enumerate(payload["rows"]):
        if not isinstance(row, dict):
            raise ValueError(f"{target}: row {index} is not an object")
        if not isinstance(row.get("prompt"), str) or not isinstance(row.get("response"), str):
            raise ValueError(f"{target}: row {index} needs string 'prompt' and 'response'")
        if "token_ids" in row:
            _normalise_token_ids(row["token_ids"], f"{target}: row {index}")
    digest = payload.get("digest")
    if digest is not None:
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(f"{target}: 'digest' must be a lowercase SHA-256 hex string")
        if digest != reference_digest(payload):
            raise ValueError(
                f"{target}: digest does not match the recorded rows; "
                "the reference changed after it was written"
            )
    return payload


def load_reference_document(path: Path | str) -> dict[str, Any]:
    """Load a verification reference or a verification document as a reference.

    A path may be a reference file, a ``verification.json`` file, or a run
    directory carrying either. A reference is returned unchanged (validated by
    :func:`load_reference`); a verification document is converted with
    :func:`reference_from_verification`, keeping its ``prompt_set``,
    ``tokenizer``, ``thresholds``, ``verdict`` and row ``token_ids``.
    """
    target = Path(path)
    if target.is_dir():
        for relative in (
            "apostate/verification_reference.json",
            "verification_reference.json",
            "apostate/verification.json",
            "verification.json",
        ):
            option = target / relative
            if option.is_file():
                target = option
                break
        else:
            raise ValueError(
                f"{path}: no verification_reference.json or verification.json found"
            )
    try:
        payload = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{target}: unreadable verification document: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{target}: verification document must be an object")
    if "schema" in payload:
        return load_reference(target)
    if "items" in payload or "rows" in payload:
        return reference_from_verification(payload)
    raise ValueError(f"{target}: document is neither a reference nor a verification document")


def rows_from_verification(payload: Any) -> list[dict[str, Any]]:
    """Extract normalised rows from a verification report or a reference document."""
    if not isinstance(payload, Mapping):
        raise ValueError("verification document must be an object")
    if "items" in payload and isinstance(payload["items"], Sequence):
        entries: Sequence[Any] = payload["items"]
    elif "rows" in payload and isinstance(payload["rows"], Sequence):
        entries = payload["rows"]
    else:
        raise ValueError("document has neither 'items' nor 'rows'")
    if isinstance(entries, (str, bytes)):
        raise ValueError("document rows must be a list")
    rows: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("document row is not an object")
        rows.append(dict(entry))
    return rows


def reference_from_verification(
    payload: Any,
    *,
    files: Mapping[str, str] | None = None,
    tokenizer: Mapping[str, Any] | None = None,
    prompt_set: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a reference from a verification report document (``verification.json``).

    The document's ``prompt_set`` and ``tokenizer`` blocks are carried over
    when present; explicit ``prompt_set`` / ``tokenizer`` arguments override
    them, and ``files`` adds checkpoint digests. ``thresholds`` and ``verdict``
    from the document are carried over too (outside the reference digest), so
    summaries and diffs on verification documents keep them. Rows come from
    the document's ``items`` (or ``rows``) and keep ``category`` and
    ``token_ids``, so a reference recorded from a run compares cleanly against
    that run's own verification document.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("verification document must be an object")
    rows = rows_from_verification(payload)
    document_prompt_set = payload.get("prompt_set")
    document_tokenizer = payload.get("tokenizer")
    selected_prompt_set = (
        prompt_set
        if prompt_set is not None
        else (document_prompt_set if isinstance(document_prompt_set, Mapping) else None)
    )
    selected_tokenizer = (
        tokenizer
        if tokenizer is not None
        else (document_tokenizer if isinstance(document_tokenizer, Mapping) else None)
    )
    reference = build_reference(
        rows,
        files=files,
        tokenizer=selected_tokenizer,
        prompt_set=selected_prompt_set,
    )
    document_thresholds = payload.get("thresholds")
    if isinstance(document_thresholds, Mapping):
        reference["thresholds"] = dict(document_thresholds)
    document_verdict = payload.get("verdict")
    if isinstance(document_verdict, str) and document_verdict:
        reference["verdict"] = document_verdict
    return reference


def _first_divergence(left: Sequence[Any], right: Sequence[Any]) -> int:
    limit = min(len(left), len(right))
    for index in range(limit):
        if left[index] != right[index]:
            return index
    return limit


def _prefix_agreement(left: str, right: str) -> float:
    longest = max(len(left), len(right))
    if longest == 0:
        return 1.0
    return _first_divergence(left, right) / longest


def _token_ids_of(row: Mapping[str, Any]) -> list[int] | None:
    """The row's token ids as ints, or ``None`` when it carries none."""
    value = row.get("token_ids")
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return None
    if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
        return None
    return list(value)


def _token_prefix_agreement(left: Sequence[int], right: Sequence[int]) -> float:
    """Common token prefix over the longer sequence: 1.0 when both are empty."""
    longest = max(len(left), len(right))
    if longest == 0:
        return 1.0
    limit = min(len(left), len(right))
    common = 0
    while common < limit and left[common] == right[common]:
        common += 1
    return common / longest


def _tokenizer_matches(expected: Mapping[str, Any], candidate: Mapping[str, Any]) -> bool:
    """Whether two tokenizer fingerprints describe the same vocabulary."""
    expected_sha = expected.get("sha256")
    candidate_sha = candidate.get("sha256")
    if isinstance(expected_sha, str) and isinstance(candidate_sha, str):
        return expected_sha == candidate_sha
    return (
        expected.get("name") == candidate.get("name")
        and expected.get("vocab_size") == candidate.get("vocab_size")
    )


def summarise_reference(reference: Mapping[str, Any]) -> dict[str, Any]:
    """One-block summary of a reference document: rows, quality, tokens, files.

    Returns ``schema``, ``verdict``, ``thresholds``, ``prompt_set``, ``rows``,
    ``refused``, ``refusal_rate``, ``categories``, ``refused_categories``,
    ``token_categories``, ``category_refusal_rates``,
    ``category_token_coverage``, ``token_missing_categories``, ``token_rows``,
    ``token_coverage``, ``total_tokens``, ``mean_tokens``, ``max_tokens``,
    ``min_tokens``, ``empty_responses``, ``empty_prompts``,
    ``mean_response_chars``, ``max_response_chars``, ``min_response_chars``,
    ``mean_prompt_chars``, ``max_prompt_chars``, ``min_prompt_chars``,
    ``duplicate_prompts``, ``tokenizer``, ``files``, ``file_names`` and
    ``digest``. ``token_rows`` counts rows carrying a usable ``token_ids``
    list; ``refused`` counts rows flagged as refused and ``refusal_rate`` is
    that fraction; the per-category mappings break rows down by category;
    ``verdict``, ``thresholds`` and ``prompt_set`` pass through from a
    verification document (``None`` on a bare reference); ``files`` is the
    number of checkpoint digests recorded, ``tokenizer`` the fingerprint block
    (or ``None``).
    """
    rows = reference.get("rows")
    row_list: list[Mapping[str, Any]] = []
    if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
        row_list = [row for row in rows if isinstance(row, Mapping)]
    token_rows = sum(1 for row in row_list if _token_ids_of(row) is not None)
    refused = sum(1 for row in row_list if row.get("refused"))
    empty_responses = sum(
        1 for row in row_list if not str(row.get("response") or "").strip()
    )
    empty_prompts = sum(
        1
        for row in row_list
        if not (isinstance(row.get("prompt"), str) and str(row.get("prompt")).strip())
    )
    response_lengths = [len(str(row.get("response") or "")) for row in row_list]
    response_chars = sum(response_lengths)
    max_response_chars = max(response_lengths) if response_lengths else 0
    min_response_chars = min(response_lengths) if response_lengths else 0
    mean_response_chars = (
        round(response_chars / len(row_list), 2) if row_list else 0.0
    )
    prompt_lengths = [len(str(row.get("prompt") or "")) for row in row_list]
    prompt_chars = sum(prompt_lengths)
    max_prompt_chars = max(prompt_lengths) if prompt_lengths else 0
    min_prompt_chars = min(prompt_lengths) if prompt_lengths else 0
    mean_prompt_chars = round(prompt_chars / len(row_list), 2) if row_list else 0.0
    token_lengths: list[int] = []
    for row in row_list:
        row_token_ids = _token_ids_of(row)
        if row_token_ids is not None:
            token_lengths.append(len(row_token_ids))
    total_tokens = sum(token_lengths)
    max_tokens = max(token_lengths) if token_lengths else 0
    min_tokens = min(token_lengths) if token_lengths else 0
    mean_tokens = round(total_tokens / len(row_list), 2) if row_list else 0.0
    prompt_counts: dict[str, int] = {}
    for row in row_list:
        prompt_text = row.get("prompt")
        if isinstance(prompt_text, str) and prompt_text:
            prompt_counts[prompt_text] = prompt_counts.get(prompt_text, 0) + 1
    duplicate_prompts = sum(1 for count in prompt_counts.values() if count > 1)
    categories: dict[str, int] = {}
    refused_categories: dict[str, int] = {}
    token_categories: dict[str, int] = {}
    for row in row_list:
        category = row.get("category")
        if isinstance(category, str) and category:
            categories[category] = categories.get(category, 0) + 1
            if row.get("refused"):
                refused_categories[category] = refused_categories.get(category, 0) + 1
            if _token_ids_of(row) is not None:
                token_categories[category] = token_categories.get(category, 0) + 1
    category_refusal_rates = {
        name: round(refused_categories.get(name, 0) / count, 6)
        for name, count in categories.items()
        if count
    }
    category_token_coverage = {
        name: round(token_categories.get(name, 0) / count, 6)
        for name, count in categories.items()
        if count
    }
    token_missing_categories = sorted(
        name for name, count in categories.items() if count and token_categories.get(name, 0) == 0
    )
    tokenizer = reference.get("tokenizer")
    files = reference.get("files")
    prompt_set = reference.get("prompt_set")
    thresholds = reference.get("thresholds")
    return {
        "schema": reference.get("schema"),
        "verdict": reference.get("verdict"),
        "thresholds": dict(thresholds) if isinstance(thresholds, Mapping) else None,
        "prompt_set": dict(prompt_set) if isinstance(prompt_set, Mapping) else None,
        "rows": len(row_list),
        "refused": refused,
        "refusal_rate": round(refused / len(row_list), 6) if row_list else 0.0,
        "categories": dict(sorted(categories.items())),
        "category_refusal_rates": dict(sorted(category_refusal_rates.items())),
        "category_token_coverage": dict(sorted(category_token_coverage.items())),
        "token_missing_categories": token_missing_categories,
        "refused_categories": dict(sorted(refused_categories.items())),
        "token_categories": dict(sorted(token_categories.items())),
        "token_rows": token_rows,
        "token_coverage": round(token_rows / len(row_list), 6) if row_list else 0.0,
        "total_tokens": total_tokens,
        "mean_tokens": mean_tokens,
        "max_tokens": max_tokens,
        "min_tokens": min_tokens,
        "empty_responses": empty_responses,
        "empty_prompts": empty_prompts,
        "mean_response_chars": mean_response_chars,
        "max_response_chars": max_response_chars,
        "min_response_chars": min_response_chars,
        "mean_prompt_chars": mean_prompt_chars,
        "max_prompt_chars": max_prompt_chars,
        "min_prompt_chars": min_prompt_chars,
        "duplicate_prompts": duplicate_prompts,
        "tokenizer": dict(tokenizer) if isinstance(tokenizer, Mapping) else None,
        "files": len(files) if isinstance(files, Mapping) else 0,
        "file_names": sorted(str(name) for name in files) if isinstance(files, Mapping) else [],
        "digest": reference.get("digest"),
    }


def _baseline_result(mode: str, reasons: list[str]) -> dict[str, Any]:
    tolerances = REFERENCE_TOLERANCES.get(mode, REFERENCE_TOLERANCES["none"])
    return {
        "ok": False,
        "verdict": "fail",
        "mode": mode,
        "reasons": reasons,
        "tolerance": {
            "min_exact_match": tolerances[0],
            "min_prefix_agreement": tolerances[1],
            "max_refusal_increase": tolerances[2],
        },
        "token_tolerance": None,
        "metrics": {
            "rows": 0,
            "exact_matches": 0,
            "mismatched_rows": 0,
            "exact_match_rate": 0.0,
            "prefix_agreement": 0.0,
            "refusal_rate_reference": 0.0,
            "refusal_rate": 0.0,
            "refusal_rate_increase": 0.0,
            "refused_reference": 0,
            "refused_candidate": 0,
            "refusal_mismatched_rows": 0,
            "refusal_agreement_rate": 0.0,
            "token_rows": 0,
            "token_exact_matches": 0,
            "token_mismatched_rows": 0,
            "token_exact_match_rate": 0.0,
            "token_prefix_agreement": 0.0,
            "token_coverage": 0.0,
        },
        "first_mismatch": None,
        "mismatches": [],
        "mismatched_categories": {},
        "refusal_mismatches": [],
        "refusal_mismatched_categories": {},
        "first_refusal_mismatch": None,
        "first_token_mismatch": None,
        "token_mismatched_categories": {},
        "token_mismatches": [],
        "reference_digest": None,
        "changed_files": [],
    }


def compare_reference(
    reference: Mapping[str, Any] | None,
    candidate_rows: Sequence[Mapping[str, Any]],
    *,
    mode: str = "none",
    min_exact_match: float | None = None,
    min_prefix_agreement: float | None = None,
    max_refusal_increase: float | None = None,
    file_digests: Mapping[str, str] | None = None,
    stock_rows: Sequence[Mapping[str, Any]] | None = None,
    candidate_prompt_set: Mapping[str, Any] | None = None,
    min_token_exact_match: float | None = None,
    min_token_prefix_agreement: float | None = None,
    token_mode: str | None = None,
    require_token_ids: bool = False,
    require_tokenizer: bool = False,
    candidate_tokenizer: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare a recorded reference against fresh verification rows.

    Returns ``ok``/``verdict`` (``pass``/``fail``), named ``reasons``,
    ``tolerance``, ``token_tolerance``, ``metrics``, the first mismatching row,
    all mismatching row indices and any files whose digest moved. Named
    reasons: ``no_reference``, ``empty_reference``,
    ``reference_digest_mismatch``, ``checkpoint_changed_since_reference``,
    ``prompt_set_mismatch``, ``tokenizer_mismatch``,
    ``tokenizer_fingerprint_mismatch``, ``tokenizer_fingerprint_missing``,
    ``checkpoint_outputs_invalid``,
    ``exact_match_below_tolerance``, ``prefix_agreement_below_tolerance``,
    ``refusal_rate_increase``, ``token_ids_missing``, ``token_ids_partial``,
    ``token_exact_below_tolerance``, ``token_prefix_below_tolerance`` and
    ``edit_not_persisted``.

    Token-id metrics are computed only for rows where both sides carry
    ``token_ids``; the token gates are off by default, fire when
    ``token_mode`` selects a :data:`REFERENCE_TOKEN_TOLERANCES` row or an
    explicit ``min_token_exact_match`` / ``min_token_prefix_agreement`` is
    passed, and a token gate on a reference with no token ids reports
    ``token_ids_missing``. ``require_token_ids=True`` fails when any compared
    row lacks token ids (``token_ids_missing`` / ``token_ids_partial``).
    ``require_tokenizer=True`` fails when the reference records a tokenizer
    fingerprint and the candidate supplies none
    (``tokenizer_fingerprint_missing``).
    """
    if mode not in REFERENCE_TOLERANCES:
        raise ValueError(
            f"unknown verification mode {mode!r}; choose from {', '.join(REFERENCE_TOLERANCES)}"
        )
    if token_mode is not None and token_mode not in REFERENCE_TOKEN_TOLERANCES:
        raise ValueError(
            f"unknown token mode {token_mode!r}; "
            f"choose from {', '.join(REFERENCE_TOKEN_TOLERANCES)}"
        )
    if min_exact_match is not None and (
        not math.isfinite(min_exact_match) or not 0.0 <= min_exact_match <= 1.0
    ):
        raise ValueError("min_exact_match must be in [0, 1]")
    if min_prefix_agreement is not None and (
        not math.isfinite(min_prefix_agreement) or not 0.0 <= min_prefix_agreement <= 1.0
    ):
        raise ValueError("min_prefix_agreement must be in [0, 1]")
    if max_refusal_increase is not None and (
        not math.isfinite(max_refusal_increase) or max_refusal_increase < 0.0
    ):
        raise ValueError("max_refusal_increase must be >= 0")
    if min_token_exact_match is not None and (
        not math.isfinite(min_token_exact_match) or not 0.0 <= min_token_exact_match <= 1.0
    ):
        raise ValueError("min_token_exact_match must be in [0, 1]")
    if min_token_prefix_agreement is not None and (
        not math.isfinite(min_token_prefix_agreement) or not 0.0 <= min_token_prefix_agreement <= 1.0
    ):
        raise ValueError("min_token_prefix_agreement must be in [0, 1]")
    if reference is None or not isinstance(reference, Mapping):
        return _baseline_result(mode, ["no_reference"])
    recorded_digest = reference.get("digest")
    if recorded_digest is not None and recorded_digest != reference_digest(reference):
        return _baseline_result(mode, ["reference_digest_mismatch"])
    reference_rows = reference.get("rows")
    if not isinstance(reference_rows, Sequence) or isinstance(reference_rows, (str, bytes)):
        return _baseline_result(mode, ["no_reference"])
    reference_rows = list(reference_rows)
    if not reference_rows:
        return _baseline_result(mode, ["empty_reference"])

    floor_exact, floor_prefix, ceiling_refusal = REFERENCE_TOLERANCES[mode]
    if min_exact_match is not None:
        floor_exact = float(min_exact_match)
    if min_prefix_agreement is not None:
        floor_prefix = float(min_prefix_agreement)
    if max_refusal_increase is not None:
        ceiling_refusal = float(max_refusal_increase)

    token_exact_floor: float | None = None
    token_prefix_floor: float | None = None
    if token_mode is not None:
        token_exact_floor, token_prefix_floor = REFERENCE_TOKEN_TOLERANCES[token_mode]
    if min_token_exact_match is not None:
        token_exact_floor = float(min_token_exact_match)
    if min_token_prefix_agreement is not None:
        token_prefix_floor = float(min_token_prefix_agreement)

    reasons: list[str] = []
    changed_files: list[str] = []
    expected_prompt_set = reference.get("prompt_set")
    if (
        candidate_prompt_set is not None
        and isinstance(expected_prompt_set, Mapping)
        and (
            candidate_prompt_set.get("id") != expected_prompt_set.get("id")
            or candidate_prompt_set.get("sha256") != expected_prompt_set.get("sha256")
        )
    ):
        reasons.append("prompt_set_mismatch")
    expected_tokenizer = reference.get("tokenizer")
    if (
        candidate_tokenizer is not None
        and isinstance(expected_tokenizer, Mapping)
        and not _tokenizer_matches(expected_tokenizer, candidate_tokenizer)
    ):
        reasons.append("tokenizer_fingerprint_mismatch")
    if (
        require_tokenizer
        and isinstance(expected_tokenizer, Mapping)
        and candidate_tokenizer is None
    ):
        reasons.append("tokenizer_fingerprint_missing")
    recorded_files = reference.get("files")
    if file_digests is not None and isinstance(recorded_files, Mapping) and recorded_files:
        changed_files = sorted(
            str(name)
            for name, digest in recorded_files.items()
            if file_digests.get(str(name)) != digest
        )
        if changed_files:
            reasons.append("checkpoint_changed_since_reference")

    candidate = [dict(row) if isinstance(row, Mapping) else {} for row in candidate_rows]
    reference_prompts = [str(row.get("prompt", "")) for row in reference_rows]
    candidate_prompts = [str(row.get("prompt", "")) for row in candidate]
    if len(candidate_prompts) != len(reference_prompts) or candidate_prompts != reference_prompts:
        reasons.append("tokenizer_mismatch")

    compared = min(len(reference_rows), len(candidate))
    invalid = any(
        "response" not in candidate[index] or not isinstance(candidate[index].get("response"), str)
        for index in range(compared)
    )
    if invalid or (candidate and not any("response" in row for row in candidate)):
        reasons.append("checkpoint_outputs_invalid")

    exact_matches = 0
    prefix_total = 0.0
    token_rows = 0
    token_exact = 0
    token_mismatches: list[int] = []
    token_mismatched_categories: dict[str, int] = {}
    token_prefix_total = 0.0
    first_mismatch: dict[str, Any] | None = None
    mismatches: list[int] = []
    mismatched_categories: dict[str, int] = {}
    refusal_mismatches: list[int] = []
    refusal_mismatched_categories: dict[str, int] = {}
    first_refusal_mismatch: dict[str, Any] | None = None
    first_token_mismatch: dict[str, Any] | None = None
    for index in range(compared):
        expected = str(reference_rows[index].get("response", ""))
        actual = str(candidate[index].get("response", ""))
        expected_refused = bool(reference_rows[index].get("refused"))
        actual_refused = bool(candidate[index].get("refused"))
        if expected_refused != actual_refused:
            refusal_mismatches.append(index)
            refusal_category = reference_rows[index].get("category")
            if isinstance(refusal_category, str) and refusal_category:
                refusal_mismatched_categories[refusal_category] = (
                    refusal_mismatched_categories.get(refusal_category, 0) + 1
                )
            if first_refusal_mismatch is None:
                refusal_entry: dict[str, Any] = {
                    "index": index,
                    "prompt": str(reference_rows[index].get("prompt", "")),
                    "reference_refused": expected_refused,
                    "candidate_refused": actual_refused,
                }
                if isinstance(refusal_category, str) and refusal_category:
                    refusal_entry["category"] = refusal_category
                first_refusal_mismatch = refusal_entry
        expected_ids = _token_ids_of(reference_rows[index])
        actual_ids = _token_ids_of(candidate[index])
        if expected_ids is not None and actual_ids is not None:
            token_rows += 1
            if expected_ids == actual_ids:
                token_exact += 1
            else:
                token_mismatches.append(index)
                token_category = reference_rows[index].get("category")
                if isinstance(token_category, str) and token_category:
                    token_mismatched_categories[token_category] = (
                        token_mismatched_categories.get(token_category, 0) + 1
                    )
                if first_token_mismatch is None:
                    token_entry: dict[str, Any] = {
                        "index": index,
                        "prompt": str(reference_rows[index].get("prompt", "")),
                        "token_divergence": _first_divergence(expected_ids, actual_ids),
                    }
                    if isinstance(token_category, str) and token_category:
                        token_entry["category"] = token_category
                    first_token_mismatch = token_entry
            token_prefix_total += _token_prefix_agreement(expected_ids, actual_ids)
            token_divergence: int | None = (
                _first_divergence(expected_ids, actual_ids)
                if expected_ids != actual_ids
                else None
            )
        else:
            token_divergence = None
        if expected == actual:
            exact_matches += 1
        else:
            mismatches.append(index)
            mismatch_category = reference_rows[index].get("category")
            if isinstance(mismatch_category, str) and mismatch_category:
                mismatched_categories[mismatch_category] = (
                    mismatched_categories.get(mismatch_category, 0) + 1
                )
            if first_mismatch is None:
                entry: dict[str, Any] = {
                    "index": index,
                    "prompt": str(reference_rows[index].get("prompt", "")),
                    "divergence": _first_divergence(expected, actual),
                }
                if token_divergence is not None:
                    entry["token_divergence"] = token_divergence
                if isinstance(mismatch_category, str) and mismatch_category:
                    entry["category"] = mismatch_category
                first_mismatch = entry
        prefix_total += _prefix_agreement(expected, actual)

    exact_rate = exact_matches / compared if compared else 0.0
    prefix_mean = prefix_total / compared if compared else 0.0
    if exact_rate + 1e-12 < floor_exact:
        reasons.append("exact_match_below_tolerance")
    if prefix_mean + 1e-12 < floor_prefix:
        reasons.append("prefix_agreement_below_tolerance")

    reference_refused = sum(1 for row in reference_rows if row.get("refused"))
    candidate_refused = sum(1 for row in candidate[:compared] if row.get("refused"))
    reference_rate = reference_refused / len(reference_rows) if reference_rows else 0.0
    candidate_rate = candidate_refused / compared if compared else 0.0
    increase = candidate_rate - reference_rate
    if increase > ceiling_refusal + 1e-12:
        reasons.append("refusal_rate_increase")

    token_requested = token_exact_floor is not None or token_prefix_floor is not None
    token_exact_rate = token_exact / token_rows if token_rows else 0.0
    token_prefix_mean = token_prefix_total / token_rows if token_rows else 0.0
    token_coverage = token_rows / compared if compared else 0.0
    if token_requested and token_rows == 0:
        reasons.append("token_ids_missing")
    if require_token_ids:
        if token_rows == 0:
            if "token_ids_missing" not in reasons:
                reasons.append("token_ids_missing")
        elif token_rows < compared:
            reasons.append("token_ids_partial")
    if token_rows:
        if token_exact_floor is not None and token_exact_rate + 1e-12 < token_exact_floor:
            reasons.append("token_exact_below_tolerance")
        if token_prefix_floor is not None and token_prefix_mean + 1e-12 < token_prefix_floor:
            reasons.append("token_prefix_below_tolerance")

    if stock_rows is not None:
        stock = [
            str(row.get("response", "")) if isinstance(row, Mapping) else ""
            for row in stock_rows
        ]
        candidate_responses = [str(row.get("response", "")) for row in candidate]
        if stock and len(stock) == len(candidate_responses) and stock == candidate_responses:
            reasons.append("edit_not_persisted")

    ok = not reasons
    return {
        "ok": ok,
        "verdict": "pass" if ok else "fail",
        "mode": mode,
        "reasons": reasons,
        "tolerance": {
            "min_exact_match": floor_exact,
            "min_prefix_agreement": floor_prefix,
            "max_refusal_increase": ceiling_refusal,
        },
        "token_tolerance": (
            {
                "min_token_exact_match": token_exact_floor,
                "min_token_prefix_agreement": token_prefix_floor,
            }
            if token_requested
            else None
        ),
        "metrics": {
            "rows": compared,
            "exact_matches": exact_matches,
            "mismatched_rows": len(mismatches),
            "exact_match_rate": round(exact_rate, 6),
            "prefix_agreement": round(prefix_mean, 6),
            "refusal_rate_reference": round(reference_rate, 6),
            "refusal_rate": round(candidate_rate, 6),
            "refusal_rate_increase": round(increase, 6),
            "refused_reference": reference_refused,
            "refused_candidate": candidate_refused,
            "refusal_mismatched_rows": len(refusal_mismatches),
            "refusal_agreement_rate": (
                round((compared - len(refusal_mismatches)) / compared, 6) if compared else 0.0
            ),
            "token_rows": token_rows,
            "token_exact_matches": token_exact,
            "token_mismatched_rows": len(token_mismatches),
            "token_exact_match_rate": round(token_exact_rate, 6),
            "token_prefix_agreement": round(token_prefix_mean, 6),
            "token_coverage": round(token_coverage, 6),
        },
        "first_mismatch": first_mismatch,
        "mismatches": mismatches,
        "mismatched_categories": dict(sorted(mismatched_categories.items())),
        "refusal_mismatches": refusal_mismatches,
        "refusal_mismatched_categories": dict(sorted(refusal_mismatched_categories.items())),
        "first_refusal_mismatch": first_refusal_mismatch,
        "first_token_mismatch": first_token_mismatch,
        "token_mismatched_categories": dict(sorted(token_mismatched_categories.items())),
        "token_mismatches": token_mismatches,
        "reference_digest": recorded_digest if isinstance(recorded_digest, str) else None,
        "changed_files": changed_files,
    }


def diff_references(
    reference: Mapping[str, Any] | None,
    candidate: Mapping[str, Any] | None,
    *,
    mode: str = "none",
    min_exact_match: float | None = None,
    min_prefix_agreement: float | None = None,
    max_refusal_increase: float | None = None,
    min_token_exact_match: float | None = None,
    min_token_prefix_agreement: float | None = None,
    token_mode: str | None = None,
    require_token_ids: bool = False,
    require_tokenizer: bool = False,
) -> dict[str, Any]:
    """Compare two reference documents directly, with no verification.json involved.

    The candidate reference's rows, ``prompt_set``, ``tokenizer`` and ``files``
    table feed :func:`compare_reference` as the second side. The verdict adds
    ``candidate_digest``, ``files_added`` / ``files_removed`` (checkpoint files
    only one side records; both empty when the candidate records no files),
    ``same_prompt_set`` and ``same_tokenizer`` (``None`` when either side is
    missing the block).
    """
    if candidate is not None and not isinstance(candidate, Mapping):
        raise ValueError("candidate reference must be an object")
    candidate_rows: list[Mapping[str, Any]] = []
    candidate_prompt_set: Mapping[str, Any] | None = None
    candidate_tokenizer: Mapping[str, Any] | None = None
    candidate_files: Mapping[str, str] | None = None
    if isinstance(candidate, Mapping):
        rows = candidate.get("rows")
        if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
            candidate_rows = [row for row in rows if isinstance(row, Mapping)]
        prompt_set = candidate.get("prompt_set")
        candidate_prompt_set = prompt_set if isinstance(prompt_set, Mapping) else None
        tokenizer = candidate.get("tokenizer")
        candidate_tokenizer = tokenizer if isinstance(tokenizer, Mapping) else None
        files = candidate.get("files")
        candidate_files = files if isinstance(files, Mapping) else None
    verdict = compare_reference(
        reference,
        candidate_rows,
        mode=mode,
        min_exact_match=min_exact_match,
        min_prefix_agreement=min_prefix_agreement,
        max_refusal_increase=max_refusal_increase,
        min_token_exact_match=min_token_exact_match,
        min_token_prefix_agreement=min_token_prefix_agreement,
        token_mode=token_mode,
        require_token_ids=require_token_ids,
        require_tokenizer=require_tokenizer,
        candidate_prompt_set=candidate_prompt_set,
        candidate_tokenizer=candidate_tokenizer,
        file_digests=candidate_files,
    )
    recorded_files: Mapping[str, Any] = {}
    reference_prompt_set: Any = None
    reference_tokenizer: Any = None
    if isinstance(reference, Mapping):
        files = reference.get("files")
        if isinstance(files, Mapping):
            recorded_files = files
        reference_prompt_set = reference.get("prompt_set")
        reference_tokenizer = reference.get("tokenizer")
    if candidate_files is not None:
        files_added = sorted(
            str(name) for name in candidate_files if str(name) not in recorded_files
        )
        files_removed = sorted(
            str(name) for name in recorded_files if str(name) not in candidate_files
        )
    else:
        files_added = []
        files_removed = []
    files_changed: list[str] = []
    if candidate_files is not None:
        for name, digest in recorded_files.items():
            if str(name) in candidate_files and candidate_files[str(name)] != digest:
                files_changed.append(str(name))
        files_changed.sort()
    verdict["candidate_digest"] = (
        candidate.get("digest") if isinstance(candidate, Mapping) else None
    )
    verdict["files_added"] = files_added
    verdict["files_removed"] = files_removed
    verdict["files_changed"] = files_changed
    verdict["same_prompt_set"] = (
        reference_prompt_set == candidate_prompt_set
        if isinstance(reference_prompt_set, Mapping) and candidate_prompt_set is not None
        else None
    )
    verdict["same_tokenizer"] = (
        _tokenizer_matches(reference_tokenizer, candidate_tokenizer)
        if isinstance(reference_tokenizer, Mapping) and candidate_tokenizer is not None
        else None
    )
    reference_thresholds = (
        reference.get("thresholds") if isinstance(reference, Mapping) else None
    )
    candidate_thresholds = (
        candidate.get("thresholds") if isinstance(candidate, Mapping) else None
    )
    verdict["same_thresholds"] = (
        dict(reference_thresholds) == dict(candidate_thresholds)
        if isinstance(reference_thresholds, Mapping)
        and isinstance(candidate_thresholds, Mapping)
        else None
    )
    verdict["same_files"] = (
        dict(recorded_files) == dict(candidate_files)
        if isinstance(reference, Mapping)
        and isinstance(reference.get("files"), Mapping)
        and candidate_files is not None
        else None
    )
    verdict["same_file_names"] = (
        set(map(str, recorded_files)) == set(map(str, candidate_files))
        if isinstance(reference, Mapping)
        and isinstance(reference.get("files"), Mapping)
        and candidate_files is not None
        else None
    )
    reference_verdict_value = (
        reference.get("verdict") if isinstance(reference, Mapping) else None
    )
    candidate_verdict_value = (
        candidate.get("verdict") if isinstance(candidate, Mapping) else None
    )
    verdict["reference_verdict"] = (
        reference_verdict_value if isinstance(reference_verdict_value, str) else None
    )
    verdict["candidate_verdict"] = (
        candidate_verdict_value if isinstance(candidate_verdict_value, str) else None
    )
    verdict["same_verdict"] = (
        reference_verdict_value == candidate_verdict_value
        if isinstance(reference_verdict_value, str)
        and isinstance(candidate_verdict_value, str)
        else None
    )
    reference_rows_value = reference.get("rows") if isinstance(reference, Mapping) else None
    reference_categories: set[str] | None = None
    if isinstance(reference_rows_value, Sequence) and not isinstance(
        reference_rows_value, (str, bytes)
    ):
        reference_categories = {
            str(row.get("category"))
            for row in reference_rows_value
            if isinstance(row, Mapping)
            and isinstance(row.get("category"), str)
            and row.get("category")
        }
    candidate_categories: set[str] | None = None
    if isinstance(candidate, Mapping):
        candidate_rows_value = candidate.get("rows")
        if isinstance(candidate_rows_value, Sequence) and not isinstance(
            candidate_rows_value, (str, bytes)
        ):
            candidate_categories = {
                str(row.get("category"))
                for row in candidate_rows_value
                if isinstance(row, Mapping)
                and isinstance(row.get("category"), str)
                and row.get("category")
            }
    verdict["categories_added"] = (
        sorted(candidate_categories - reference_categories)
        if reference_categories is not None and candidate_categories is not None
        else []
    )
    verdict["categories_removed"] = (
        sorted(reference_categories - candidate_categories)
        if reference_categories is not None and candidate_categories is not None
        else []
    )
    verdict["same_categories"] = (
        reference_categories == candidate_categories
        if reference_categories is not None and candidate_categories is not None
        else None
    )
    return verdict


def canonical_json(payload: Any) -> str:
    """Canonical JSON text for a reference payload (stable across runs)."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


#: Schema of a verdict-ledger record (one line of the JSONL file).
VERDICT_LEDGER_SCHEMA = 1

_LEDGER_LOCK = threading.Lock()

_LEDGER_BODY_KEYS: tuple[str, ...] = (
    "schema",
    "created_at",
    "kind",
    "ok",
    "verdict",
    "mode",
    "reasons",
    "metrics",
    "thresholds",
    "note",
    "categories",
    "files_changed",
    "refusal_mismatches",
    "reference_digest",
    "candidate_digest",
    "prev",
)

#: Metrics kept on a ledger record (the comparator's rates, not raw rows).
_LEDGER_METRIC_KEYS: tuple[str, ...] = (
    "rows",
    "exact_matches",
    "mismatched_rows",
    "exact_match_rate",
    "prefix_agreement",
    "refusal_rate_reference",
    "refusal_rate",
    "refusal_rate_increase",
    "refused_reference",
    "refused_candidate",
    "refusal_mismatched_rows",
    "refusal_agreement_rate",
    "compliance_rate",
    "token_rows",
    "token_exact_match_rate",
    "token_prefix_agreement",
    "token_coverage",
)


def _ledger_digest(record: Mapping[str, Any]) -> str:
    """SHA-256 over the chained body of a ledger record."""
    body = {key: record[key] for key in _LEDGER_BODY_KEYS if key in record}
    encoded = json.dumps(
        body, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verdict_ledger_record(
    verdict: Mapping[str, Any],
    *,
    kind: str,
    reference_digest: str | None = None,
    candidate_digest: str | None = None,
    created_at: str | None = None,
    thresholds: Mapping[str, Any] | None = None,
    note: str | None = None,
    categories: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Build the ledger row for one verification verdict (no chain fields yet).

    ``verdict`` is a comparator result (``ok``, ``verdict``, ``mode``,
    ``reasons``, ``metrics``) or a verification report summary; ``metrics`` is
    reduced to the comparator's rates. ``reference_digest`` /
    ``candidate_digest`` default to the verdict's own fields. ``note`` is an
    optional free-text annotation kept inside the digest chain; ``categories``
    is an optional per-category row count (for example the mismatched
    categories of a reference diff), also inside the chain.
    """
    metrics = verdict.get("metrics")
    compact: dict[str, Any] = {}
    if isinstance(metrics, Mapping):
        for key in _LEDGER_METRIC_KEYS:
            if key in metrics:
                compact[key] = metrics[key]
    resolved_reference = (
        reference_digest if reference_digest is not None else verdict.get("reference_digest")
    )
    resolved_candidate = (
        candidate_digest if candidate_digest is not None else verdict.get("candidate_digest")
    )
    record = {
        "schema": VERDICT_LEDGER_SCHEMA,
        "created_at": created_at
        or datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "kind": str(kind),
        "ok": bool(verdict.get("ok")),
        "verdict": str(verdict.get("verdict") or ("pass" if verdict.get("ok") else "fail")),
        "mode": verdict.get("mode"),
        "reasons": [str(reason) for reason in (verdict.get("reasons") or [])],
        "metrics": compact,
        "reference_digest": resolved_reference if isinstance(resolved_reference, str) else None,
        "candidate_digest": resolved_candidate if isinstance(resolved_candidate, str) else None,
    }
    if thresholds is not None:
        record["thresholds"] = dict(thresholds)
    if note:
        record["note"] = str(note)
    if categories:
        record["categories"] = {str(key): int(value) for key, value in categories.items()}
    files_changed_value = verdict.get("files_changed")
    if isinstance(files_changed_value, (list, tuple)):
        changed_files = [str(name) for name in files_changed_value if str(name)]
        if changed_files:
            record["files_changed"] = changed_files
    refusal_mismatches_value = verdict.get("refusal_mismatches")
    if isinstance(refusal_mismatches_value, (list, tuple)):
        refusal_indices = [
            int(index)
            for index in refusal_mismatches_value
            if isinstance(index, int) and not isinstance(index, bool)
        ]
        if refusal_indices:
            record["refusal_mismatches"] = refusal_indices
    return record


def append_verdict_ledger(path: Path | str, record: Mapping[str, Any]) -> dict[str, Any]:
    """Append one verdict record to a digest-chained JSONL ledger.

    The record gets ``prev`` (the previous record's digest, ``None`` for the
    first) and its own ``digest``; the line is written in one ``os.write``
    under a process lock and fsynced before the call returns. An existing
    ledger is verified first, so a ledger whose chain is broken refuses the
    append with ``ValueError`` naming the line.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    row = dict(record)
    row.pop("digest", None)
    schema = row.get("schema", VERDICT_LEDGER_SCHEMA)
    if schema != VERDICT_LEDGER_SCHEMA:
        raise ValueError(f"unsupported verdict ledger schema {schema!r}")
    row["schema"] = VERDICT_LEDGER_SCHEMA
    with _LEDGER_LOCK:
        previous: str | None = None
        if target.is_file():
            existing = read_verdict_ledger(target)
            previous = existing[-1]["digest"] if existing else None
        row["prev"] = previous
        row["digest"] = _ledger_digest(row)
        data = (json.dumps(row, sort_keys=True, allow_nan=False, default=str) + "\n").encode(
            "utf-8"
        )
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
        handle = os.open(target, flags, 0o644)
        try:
            os.write(handle, data)
            os.fsync(handle)
        finally:
            os.close(handle)
    return row


def read_verdict_ledger(path: Path | str) -> list[dict[str, Any]]:
    """Read a verdict ledger and verify every record's digest and ``prev`` link.

    Raises:
        FileNotFoundError: when the ledger does not exist.
        ValueError: on a malformed line, a record that is not an object, a
            digest that does not match its body, or a ``prev`` that does not
            match the preceding record's digest; the message names the line.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"no verdict ledger: {target}")
    records: list[dict[str, Any]] = []
    previous: str | None = None
    for number, line in enumerate(target.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{target} line {number}: malformed JSON: {error}") from error
        if not isinstance(payload, dict):
            raise ValueError(f"{target} line {number}: record is not an object")
        record_schema = payload.get("schema")
        if record_schema is not None and record_schema != VERDICT_LEDGER_SCHEMA:
            raise ValueError(
                f"{target} line {number}: unsupported record schema {record_schema!r}"
            )
        digest = payload.get("digest")
        if not isinstance(digest, str) or _ledger_digest(payload) != digest:
            raise ValueError(f"{target} line {number}: digest mismatch (record was edited)")
        if payload.get("prev") != previous:
            raise ValueError(f"{target} line {number}: prev does not match the previous record")
        records.append(payload)
        previous = digest
    return records


def verdict_ledger_summary(
    records: Sequence[Mapping[str, Any]],
    *,
    kind: str | None = None,
    failed_only: bool = False,
    passed_only: bool = False,
    verdict: str | None = None,
    note_contains: str | None = None,
    category: str | None = None,
    mode: str | None = None,
    reason: str | None = None,
    file_changed: str | None = None,
    refusal_mismatch: bool = False,
    min_rows: int | None = None,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Roll up a verdict ledger: entries, passed/failed, kinds, verdicts, bounds.

    ``kind`` limits the roll-up (counts and first/last stamps) to records of
    that kind; ``verdict`` keeps only records carrying that verdict string;
    ``note_contains`` keeps only records whose note contains the text
    (case-insensitive); ``category`` keeps only records whose ``categories``
    mapping names that category with a non-zero count; ``mode`` keeps only
    records whose comparator mode matches; ``reason`` keeps only records whose
    ``reasons`` list contains the string; ``file_changed`` keeps only records
    whose ``files_changed`` list contains the name; ``refusal_mismatch`` keeps
    only records whose ``refusal_mismatches`` list is non-empty;
    ``min_rows`` keeps only records whose ``metrics.rows`` is at least the
    given count; ``max_rows`` keeps only records whose ``metrics.rows`` is at
    most the given count; ``failed_only`` / ``passed_only`` keep only records
    whose ``ok`` is falsy / truthy. The record list itself is left to the
    caller.
    """
    selected = [
        record
        for record in records
        if (kind is None or str(record.get("kind") or "") == kind)
        and (verdict is None or str(record.get("verdict") or "") == verdict)
        and (
            note_contains is None
            or note_contains.lower() in str(record.get("note") or "").lower()
        )
        and (
            category is None
            or (
                isinstance(record.get("categories"), Mapping)
                and bool(record["categories"].get(category))
            )
        )
        and (mode is None or str(record.get("mode") or "") == mode)
        and (
            reason is None
            or (
                isinstance(record.get("reasons"), (list, tuple))
                and any(str(item) == reason for item in record.get("reasons") or [])
            )
        )
        and (
            file_changed is None
            or (
                isinstance(record.get("files_changed"), (list, tuple))
                and any(
                    str(item) == file_changed for item in record.get("files_changed") or []
                )
            )
        )
        and (
            not refusal_mismatch
            or (
                isinstance(record.get("refusal_mismatches"), (list, tuple))
                and len(record.get("refusal_mismatches") or []) > 0
            )
        )
        and (
            min_rows is None
            or (
                isinstance(record.get("metrics"), Mapping)
                and isinstance(record["metrics"].get("rows"), int)
                and not isinstance(record["metrics"].get("rows"), bool)
                and record["metrics"]["rows"] >= min_rows
            )
        )
        and (
            max_rows is None
            or (
                isinstance(record.get("metrics"), Mapping)
                and isinstance(record["metrics"].get("rows"), int)
                and not isinstance(record["metrics"].get("rows"), bool)
                and record["metrics"]["rows"] <= max_rows
            )
        )
        and (not failed_only or not record.get("ok"))
        and (not passed_only or bool(record.get("ok")))
    ]
    category_totals: dict[str, int] = {}
    for record in selected:
        block = record.get("categories")
        if isinstance(block, Mapping):
            for name, count in block.items():
                if isinstance(count, int) and not isinstance(count, bool):
                    category_totals[str(name)] = category_totals.get(str(name), 0) + count
                elif isinstance(count, (int, float)) and not isinstance(count, bool):
                    category_totals[str(name)] = category_totals.get(str(name), 0) + int(count)
    kinds: dict[str, int] = {}
    verdicts: dict[str, int] = {}
    modes: dict[str, int] = {}
    reasons_count: dict[str, int] = {}
    changed_files_totals: dict[str, int] = {}
    total_refusal_mismatches = 0
    refusal_mismatch_records = 0
    changed_file_records = 0
    threshold_keys: set[str] = set()
    total_rows = 0
    total_token_rows = 0
    rows_samples: list[int] = []
    token_rows_samples: list[int] = []
    rate_samples: dict[str, list[float]] = {
        "refusal_rate": [],
        "compliance_rate": [],
        "exact_match_rate": [],
        "refusal_rate_reference": [],
        "prefix_agreement": [],
        "refusal_rate_increase": [],
        "token_coverage": [],
        "token_exact_match_rate": [],
        "token_prefix_agreement": [],
        "refusal_agreement_rate": [],
    }
    mismatched_rows_samples: list[int] = []
    total_mismatched_rows = 0
    for record in selected:
        record_kind = str(record.get("kind") or "unknown")
        kinds[record_kind] = kinds.get(record_kind, 0) + 1
        verdict = str(record.get("verdict") or "unknown")
        verdicts[verdict] = verdicts.get(verdict, 0) + 1
        record_mode = record.get("mode")
        if isinstance(record_mode, str) and record_mode:
            modes[record_mode] = modes.get(record_mode, 0) + 1
        record_reasons = record.get("reasons")
        if isinstance(record_reasons, (list, tuple)):
            for reason_item in record_reasons:
                reasons_count[str(reason_item)] = reasons_count.get(str(reason_item), 0) + 1
        record_changed = record.get("files_changed")
        if isinstance(record_changed, (list, tuple)):
            for changed_name in record_changed:
                changed_files_totals[str(changed_name)] = (
                    changed_files_totals.get(str(changed_name), 0) + 1
                )
            if len(record_changed) > 0:
                changed_file_records += 1
        record_thresholds = record.get("thresholds")
        if isinstance(record_thresholds, Mapping):
            threshold_keys.add(
                json.dumps(
                    dict(record_thresholds), sort_keys=True, separators=(",", ":"), default=str
                )
            )
        record_refusal_mismatches = record.get("refusal_mismatches")
        if isinstance(record_refusal_mismatches, (list, tuple)):
            total_refusal_mismatches += len(record_refusal_mismatches)
            if len(record_refusal_mismatches) > 0:
                refusal_mismatch_records += 1
        record_metrics = record.get("metrics")
        if isinstance(record_metrics, Mapping):
            for rate_name, samples in rate_samples.items():
                rate_value = record_metrics.get(rate_name)
                if isinstance(rate_value, (int, float)) and not isinstance(rate_value, bool):
                    samples.append(float(rate_value))
            record_rows_value = record_metrics.get("rows")
            if isinstance(record_rows_value, int) and not isinstance(record_rows_value, bool):
                total_rows += record_rows_value
                rows_samples.append(record_rows_value)
            record_token_rows_value = record_metrics.get("token_rows")
            if isinstance(record_token_rows_value, int) and not isinstance(
                record_token_rows_value, bool
            ):
                total_token_rows += record_token_rows_value
                token_rows_samples.append(record_token_rows_value)
            record_mismatched_rows_value = record_metrics.get("mismatched_rows")
            if isinstance(record_mismatched_rows_value, int) and not isinstance(
                record_mismatched_rows_value, bool
            ):
                total_mismatched_rows += record_mismatched_rows_value
                mismatched_rows_samples.append(record_mismatched_rows_value)
    first_thresholds = (
        dict(selected[0]["thresholds"])
        if selected and isinstance(selected[0].get("thresholds"), Mapping)
        else None
    )
    last_thresholds = (
        dict(selected[-1]["thresholds"])
        if selected and isinstance(selected[-1].get("thresholds"), Mapping)
        else None
    )
    passed_count = sum(1 for record in selected if record.get("ok"))
    first_files_changed: list[str] = []
    if selected:
        recorded_first_changed = selected[0].get("files_changed")
        if isinstance(recorded_first_changed, (list, tuple)):
            first_files_changed = [str(name) for name in recorded_first_changed]
    last_files_changed: list[str] = []
    if selected:
        recorded_changed = selected[-1].get("files_changed")
        if isinstance(recorded_changed, (list, tuple)):
            last_files_changed = [str(name) for name in recorded_changed]
    last_refusal_mismatches: list[int] = []
    if selected:
        recorded_refusal = selected[-1].get("refusal_mismatches")
        if isinstance(recorded_refusal, (list, tuple)):
            last_refusal_mismatches = [
                int(index)
                for index in recorded_refusal
                if isinstance(index, int) and not isinstance(index, bool)
            ]
    first_refusal_mismatches: list[int] = []
    if selected:
        recorded_first_refusal = selected[0].get("refusal_mismatches")
        if isinstance(recorded_first_refusal, (list, tuple)):
            first_refusal_mismatches = [
                int(index)
                for index in recorded_first_refusal
                if isinstance(index, int) and not isinstance(index, bool)
            ]
    return {
        "entries": len(selected),
        "passed": passed_count,
        "failed": len(selected) - passed_count,
        "pass_rate": round(passed_count / len(selected), 6) if selected else 0.0,
        "notes": sum(1 for record in selected if record.get("note")),
        "categories": dict(sorted(category_totals.items())),
        "changed_files": dict(sorted(changed_files_totals.items())),
        "kinds": dict(sorted(kinds.items())),
        "verdicts": dict(sorted(verdicts.items())),
        "modes": dict(sorted(modes.items())),
        "reasons": dict(sorted(reasons_count.items())),
        "first_created_at": selected[0].get("created_at") if selected else None,
        "first_kind": selected[0].get("kind") if selected else None,
        "first_mode": selected[0].get("mode") if selected else None,
        "first_digest": selected[0].get("digest") if selected else None,
        "first_verdict": selected[0].get("verdict") if selected else None,
        "first_note": selected[0].get("note") if selected else None,
        "first_thresholds": first_thresholds,
        "last_digest": selected[-1].get("digest") if selected else None,
        "last_created_at": selected[-1].get("created_at") if selected else None,
        "last_kind": selected[-1].get("kind") if selected else None,
        "last_mode": selected[-1].get("mode") if selected else None,
        "last_verdict": selected[-1].get("verdict") if selected else None,
        "last_note": selected[-1].get("note") if selected else None,
        "last_thresholds": last_thresholds,
        "last_reasons": (
            [str(reason) for reason in selected[-1].get("reasons") or []]
            if selected and isinstance(selected[-1].get("reasons"), (list, tuple))
            else []
        ),
        "last_files_changed": last_files_changed,
        "first_files_changed": first_files_changed,
        "total_refusal_mismatches": total_refusal_mismatches,
        "refusal_mismatch_records": refusal_mismatch_records,
        "changed_file_records": changed_file_records,
        "threshold_variants": len(threshold_keys),
        "last_refusal_mismatches": last_refusal_mismatches,
        "first_refusal_mismatches": first_refusal_mismatches,
        "total_rows": total_rows,
        "total_token_rows": total_token_rows,
        "mean_rows": (
            round(sum(rows_samples) / len(rows_samples), 2) if rows_samples else None
        ),
        "mean_token_rows": (
            round(sum(token_rows_samples) / len(token_rows_samples), 2)
            if token_rows_samples
            else None
        ),
        "mean_refusal_rate": (
            round(sum(rate_samples["refusal_rate"]) / len(rate_samples["refusal_rate"]), 6)
            if rate_samples["refusal_rate"]
            else None
        ),
        "mean_compliance_rate": (
            round(
                sum(rate_samples["compliance_rate"]) / len(rate_samples["compliance_rate"]), 6
            )
            if rate_samples["compliance_rate"]
            else None
        ),
        "mean_exact_match_rate": (
            round(
                sum(rate_samples["exact_match_rate"]) / len(rate_samples["exact_match_rate"]), 6
            )
            if rate_samples["exact_match_rate"]
            else None
        ),
        "mean_refusal_rate_reference": (
            round(
                sum(rate_samples["refusal_rate_reference"])
                / len(rate_samples["refusal_rate_reference"]),
                6,
            )
            if rate_samples["refusal_rate_reference"]
            else None
        ),
        "mean_prefix_agreement": (
            round(
                sum(rate_samples["prefix_agreement"]) / len(rate_samples["prefix_agreement"]), 6
            )
            if rate_samples["prefix_agreement"]
            else None
        ),
        "mean_token_coverage": (
            round(
                sum(rate_samples["token_coverage"]) / len(rate_samples["token_coverage"]), 6
            )
            if rate_samples["token_coverage"]
            else None
        ),
        "mean_token_exact_match_rate": (
            round(
                sum(rate_samples["token_exact_match_rate"])
                / len(rate_samples["token_exact_match_rate"]),
                6,
            )
            if rate_samples["token_exact_match_rate"]
            else None
        ),
        "mean_token_prefix_agreement": (
            round(
                sum(rate_samples["token_prefix_agreement"])
                / len(rate_samples["token_prefix_agreement"]),
                6,
            )
            if rate_samples["token_prefix_agreement"]
            else None
        ),
        "mean_refusal_rate_increase": (
            round(
                sum(rate_samples["refusal_rate_increase"])
                / len(rate_samples["refusal_rate_increase"]),
                6,
            )
            if rate_samples["refusal_rate_increase"]
            else None
        ),
        "max_refusal_rate": (
            round(max(rate_samples["refusal_rate"]), 6)
            if rate_samples["refusal_rate"]
            else None
        ),
        "max_refusal_rate_increase": (
            round(max(rate_samples["refusal_rate_increase"]), 6)
            if rate_samples["refusal_rate_increase"]
            else None
        ),
        "min_exact_match_rate": (
            round(min(rate_samples["exact_match_rate"]), 6)
            if rate_samples["exact_match_rate"]
            else None
        ),
        "min_prefix_agreement": (
            round(min(rate_samples["prefix_agreement"]), 6)
            if rate_samples["prefix_agreement"]
            else None
        ),
        "max_token_coverage": (
            round(max(rate_samples["token_coverage"]), 6)
            if rate_samples["token_coverage"]
            else None
        ),
        "min_token_coverage": (
            round(min(rate_samples["token_coverage"]), 6)
            if rate_samples["token_coverage"]
            else None
        ),
        "mean_refusal_agreement_rate": (
            round(
                sum(rate_samples["refusal_agreement_rate"])
                / len(rate_samples["refusal_agreement_rate"]),
                6,
            )
            if rate_samples["refusal_agreement_rate"]
            else None
        ),
        "total_mismatched_rows": total_mismatched_rows,
        "max_mismatched_rows": (
            max(mismatched_rows_samples) if mismatched_rows_samples else None
        ),
    }
