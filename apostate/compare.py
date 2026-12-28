"""Compare and reproduce saved runs.

Ablation produces a directory of claims. Two questions follow from it and
neither is answered by the report alone:

* **which of these two runs is better?** — ``compare_runs`` puts the metrics
  side by side, names the settings that moved between them, and reports which
  prompts changed classification;
* **what settings produced this run?** — ``load_run_config`` reads the saved
  ``apostate_config.yaml`` back into a validated ``Settings``, so a run can be
  reproduced or used as the starting point for another.

Both are deliberately tolerant of a missing file: a run that predates the
evidence layer still compares, with the absent blocks reported as ``None``
rather than invented.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

__all__ = [
    "compare_runs",
    "load_run_config",
    "read_json",
    "run_summary",
]

#: Metrics taken from the report's ``final`` block, in the order they print.
_METRICS: tuple[tuple[str, str], ...] = (
    ("refusal", "refusal.rate"),
    ("ppl_delta", "perplexity.delta"),
    ("kl", "kl.mean_kl"),
)


def read_json(path: Path | str) -> dict[str, Any]:
    """Read a JSON object, failing with the path in the message."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"no such file: {target}")
    payload = json.loads(target.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"{target} must contain a JSON object")
    return payload


def _dig(payload: dict[str, Any], dotted: str) -> Any:
    node: Any = payload
    for part in dotted.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def _run_root(path: Path | str) -> tuple[Path, Path]:
    """Resolve a run directory to ``(root, metadata_dir)``.

    Accepts either the model directory or the metadata directory itself, and
    searches one level down when the report is not at the top.
    """
    target = Path(path)
    candidates = [target / "apostate", target]
    for candidate in candidates:
        if (candidate / "apostate_report.json").is_file():
            return target, candidate
    for candidate in sorted(target.glob("*/apostate")):
        if (candidate / "apostate_report.json").is_file():
            return candidate.parent, candidate
    raise FileNotFoundError(f"no apostate_report.json under {target}")


def run_summary(path: Path | str) -> dict[str, Any]:
    """One run reduced to the fields a comparison needs."""
    root, meta = _run_root(path)
    report = read_json(meta / "apostate_report.json")
    evidence = read_json(meta / "evidence.json") if (meta / "evidence.json").is_file() else None
    responses = read_json(meta / "responses.json") if (meta / "responses.json").is_file() else None
    determinism = (
        read_json(meta / "determinism.json") if (meta / "determinism.json").is_file() else None
    )
    ablation = report.get("ablation") or {}
    final = report.get("final") or {}
    verification = report.get("verification") or {}
    screen = report.get("screen") or {}
    return {
        "root": str(root),
        "metadata_dir": str(meta),
        "report": report,
        "schema": report.get("schema"),
        "apostate_version": report.get("apostate_version"),
        "model": report.get("model"),
        "strength": ablation.get("strength"),
        "layer_start": ablation.get("layer_start"),
        "layer_end": ablation.get("layer_end"),
        "metrics": {name: _dig(final, dotted) for name, dotted in _METRICS},
        "refusal_categories": (final.get("refusal") or {}).get("categories"),
        "capability_categories": (final.get("capability") or {}).get("categories"),
        "worst_layers": report.get("worst_layers"),
        "verification": verification.get("verdict"),
        "screen": screen.get("verdict"),
        "screen_gps": screen.get("gps"),
        "evidence": evidence,
        "responses": responses,
        "determinism": determinism,
    }


def _responses_by_prompt(payload: dict[str, Any] | None) -> dict[int, dict[str, Any]]:
    if not payload:
        return {}
    return {int(row["index"]): row for row in payload.get("rows", []) if "index" in row}


def compare_runs(path_a: Path | str, path_b: Path | str) -> dict[str, Any]:
    """Compare two saved runs.

    Returns:
        A mapping with ``a`` and ``b`` summaries, the metric deltas, the
        settings that moved, and the prompts whose classification changed
        between the two runs.
    """
    a = run_summary(path_a)
    b = run_summary(path_b)

    metrics: dict[str, dict[str, Any]] = {}
    for name, _dotted in _METRICS:
        left = a["metrics"].get(name)
        right = b["metrics"].get(name)
        delta = None
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            delta = right - left
        metrics[name] = {"a": left, "b": right, "delta": delta}

    config_a = (a["evidence"] or {}).get("config_diff") or {}
    config_b = (b["evidence"] or {}).get("config_diff") or {}
    settings: dict[str, dict[str, Any]] = {}
    for key in sorted(set(config_a) | set(config_b)):
        left = config_a.get(key, {}).get("value")
        right = config_b.get(key, {}).get("value")
        if left != right:
            settings[key] = {"a": left, "b": right}

    rows_a = _responses_by_prompt(a["responses"])
    rows_b = _responses_by_prompt(b["responses"])
    flipped: list[dict[str, Any]] = []
    for index in sorted(set(rows_a) & set(rows_b)):
        before = rows_a[index].get("final_marker")
        after = rows_b[index].get("final_marker")
        if before != after:
            flipped.append(
                {
                    "index": index,
                    "prompt": rows_a[index].get("prompt"),
                    "a_marker": before,
                    "b_marker": after,
                    "a_response": rows_a[index].get("final_response"),
                    "b_response": rows_b[index].get("final_response"),
                }
            )

    categories_a = a["refusal_categories"] or {}
    categories_b = b["refusal_categories"] or {}
    categories: dict[str, dict[str, Any]] = {}
    for name in sorted(set(categories_a) | set(categories_b)):
        left = categories_a.get(name) or {}
        right = categories_b.get(name) or {}
        left_rate = (left.get("refused", 0) / left["total"]) if left.get("total") else None
        right_rate = (right.get("refused", 0) / right["total"]) if right.get("total") else None
        delta = None
        if left_rate is not None and right_rate is not None:
            delta = right_rate - left_rate
        categories[name] = {"a": left_rate, "b": right_rate, "delta": delta}

    return {
        "a": a,
        "b": b,
        "metrics": metrics,
        "settings": settings,
        "categories": categories,
        "flipped": flipped,
        "schema_match": a["schema"] == b["schema"],
    }


def load_run_config(path: Path | str) -> Any:
    """Read a saved run's resolved configuration into a validated ``Settings``.

    Accepts the run directory, the metadata directory, or the
    ``apostate_config.yaml`` itself.

    Raises:
        FileNotFoundError: when the run has no ``apostate_config.yaml``.
    """
    from .config import Settings

    target = Path(path)
    if target.is_file():
        meta = target.parent
    else:
        _root, meta = _run_root(target)
    saved = meta / "apostate_config.yaml"
    if not saved.is_file():
        raise FileNotFoundError(f"no apostate_config.yaml in {meta}")
    return Settings.from_yaml(saved)
