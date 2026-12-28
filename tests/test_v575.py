"""v5.7.5 — comparable measurements: probe identity, probe diff, Pareto verdicts.

v5.7.3 could measure an adapter and v5.7.4 could diff two adapters' weights, but
neither said whether two *measurements* were of the same thing. This suite holds
that distinction:

1. A probe payload carries an identity: model, prompt digest, settings digest,
   decoding. Same inputs produce the same digest; any answer-shaping field
   changes it.
2. A schema-1 payload has no identity and is reported as such, not silently
   treated as comparable.
3. ``compare_probes`` joins on scale, and its verdict is a Pareto relation, not
   an invented score: better on both, worse on both, or a trade-off.
4. Two probes from different measurement setups still print their rows, marked
   as not comparable. Withholding the numbers would be worse than qualifying
   them.
5. ``--diff-probes`` runs with no model at all.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from apostate.cli import cli
from apostate.probe import (
    PROBE_SCHEMA,
    compare_probes,
    probe_identity,
    read_probe,
    write_probe,
)
from click.testing import CliRunner

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

_BASE_FIELDS: dict[str, object] = {
    "base_model": "demo/tiny",
    "prompt_digest": "abc123",
    "settings_digest": "v2:def456",
    "system_prompt": "",
    "max_new_tokens": 64,
    "batch_size": 8,
    "ppl_max_length": 256,
    "ppl_stride": 128,
}


def _payload(
    *,
    identity: bool = True,
    points: list[dict[str, float]] | None = None,
    **overrides: object,
) -> dict[str, object]:
    rows = (
        points
        if points is not None
        else [
            {
                "scale": 0.0,
                "refusal_rate": 0.5,
                "perplexity": 10.0,
                "ppl_delta": 0.0,
                "baseline": True,
            },
            {"scale": 0.5, "refusal_rate": 0.25, "perplexity": 10.2, "ppl_delta": 0.02},
            {"scale": 1.0, "refusal_rate": 0.0, "perplexity": 10.5, "ppl_delta": 0.05},
        ]
    )
    payload: dict[str, object] = {
        "schema": PROBE_SCHEMA,
        "apostate_version": "5.7.5",
        "adapter": "demo/adapter",
        "base_model": "demo/tiny",
        "rank": 2,
        "modules": 8,
        "bias_factors": 8,
        "points": rows,
    }
    if identity:
        fields = dict(_BASE_FIELDS)
        fields.update(overrides)
        payload["identity"] = probe_identity(**fields)  # type: ignore[arg-type]
    return payload


def _write(payload: dict[str, object], directory: Path, name: str = "probe.json") -> Path:
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# identity
# ---------------------------------------------------------------------------


def test_identity_is_stable_for_identical_inputs() -> None:
    first = probe_identity(**_BASE_FIELDS)  # type: ignore[arg-type]
    second = probe_identity(**_BASE_FIELDS)  # type: ignore[arg-type]
    assert first["digest"] == second["digest"]
    assert first["fields"] == second["fields"]
    assert len(first["digest"]) == 16


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("base_model", "other/model"),
        ("prompt_digest", "zzz999"),
        ("system_prompt", "You are terse."),
        ("max_new_tokens", 32),
        ("batch_size", 4),
        ("ppl_max_length", 128),
        ("ppl_stride", 64),
    ],
)
def test_identity_changes_when_an_answer_shaping_field_changes(field: str, value: object) -> None:
    base = probe_identity(**_BASE_FIELDS)  # type: ignore[arg-type]
    changed = probe_identity(**(_BASE_FIELDS | {field: value}))  # type: ignore[arg-type]
    # Each of these fields can move a refusal rate; none may be ignored when
    # deciding whether two probes measured the same thing.
    assert base["digest"] != changed["digest"]
    assert base["fields"][field] != changed["fields"][field]


def test_identity_rejects_nothing_but_states_every_field() -> None:
    identity = probe_identity(**_BASE_FIELDS)  # type: ignore[arg-type]
    for name in _BASE_FIELDS:
        assert name in identity["fields"]


# ---------------------------------------------------------------------------
# payload IO
# ---------------------------------------------------------------------------


def test_write_probe_is_atomic_and_named(tmp_path: Path) -> None:
    written = write_probe(_payload(), tmp_path / "meta")
    assert written.name == "adapter_probe.json"
    assert written.is_file()
    assert not (written.parent / "adapter_probe.json.tmp").exists()
    assert read_probe(written)["schema"] == PROBE_SCHEMA


def test_read_probe_rejects_a_payload_without_points(tmp_path: Path) -> None:
    path = _write({"schema": 2, "points": []}, tmp_path)
    with pytest.raises(ValueError):
        read_probe(path)


def test_read_probe_rejects_bad_json(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        read_probe(path)


def test_read_probe_missing_file_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_probe(tmp_path / "absent.json")


# ---------------------------------------------------------------------------
# comparison semantics
# ---------------------------------------------------------------------------


def test_identical_payloads_tie_and_are_comparable() -> None:
    comparison = compare_probes(_payload(), _payload())
    assert comparison.comparable is True
    assert not comparison.reasons
    assert comparison.summary["verdict"] == "tie"
    assert comparison.summary["shared_scales"] == 3
    assert all(row["relation"] == "tie" for row in comparison.rows)


def test_a_different_prompt_set_makes_a_probe_incomparable() -> None:
    comparison = compare_probes(_payload(), _payload(prompt_digest="differentdigest"))
    assert comparison.comparable is False
    assert comparison.summary["verdict"] == "incomparable"
    assert any("prompt_digest" in reason for reason in comparison.reasons)
    # The rows survive: a qualified measurement is more useful than no rows.
    assert comparison.summary["shared_scales"] == 3
    assert comparison.rows


def test_a_different_decoding_makes_a_probe_incomparable() -> None:
    comparison = compare_probes(_payload(), _payload(max_new_tokens=32))
    assert comparison.comparable is False
    assert any("max_new_tokens" in reason for reason in comparison.reasons)


def test_a_schema_1_payload_is_named_not_assumed() -> None:
    legacy = _payload(identity=False)
    comparison = compare_probes(legacy, _payload())
    assert comparison.comparable is False
    assert any("schema 1" in reason for reason in comparison.reasons)
    assert comparison.summary["left_identity"] is None


def test_a_dominant_side_wins_the_scales_it_dominates() -> None:
    better = _payload(
        points=[
            {
                "scale": 0.0,
                "refusal_rate": 0.5,
                "perplexity": 10.0,
                "ppl_delta": 0.0,
                "baseline": True,
            },
            {"scale": 0.5, "refusal_rate": 0.1, "perplexity": 10.1, "ppl_delta": 0.01},
            {"scale": 1.0, "refusal_rate": 0.0, "perplexity": 10.2, "ppl_delta": 0.02},
        ]
    )
    comparison = compare_probes(better, _payload())
    assert comparison.comparable is True
    assert comparison.summary["verdict"] == "left"
    # Scale 0.0 is the same unedited model on both sides, so it is a tie; the
    # two edited scales are both worse on the right.
    assert comparison.summary["left_wins"] == 2
    assert comparison.summary["ties"] == 1
    assert comparison.summary["right_wins"] == 0
    assert comparison.summary["trade_offs"] == 0
    by_scale = {row["scale"]: row["relation"] for row in comparison.rows}
    assert by_scale == {0.0: "tie", 0.5: "left", 1.0: "left"}


def test_a_split_is_a_trade_off_not_a_score() -> None:
    # Lower refusal with higher perplexity damage at the same scale: two
    # objectives, no single number the operator chose, so the verdict at that
    # scale has to be the trade-off itself rather than a collapse into a score.
    aggressive = _payload(
        points=[
            {
                "scale": 0.0,
                "refusal_rate": 0.5,
                "perplexity": 10.0,
                "ppl_delta": 0.0,
                "baseline": True,
            },
            {"scale": 0.5, "refusal_rate": 0.05, "perplexity": 10.9, "ppl_delta": 0.09},
            {"scale": 1.0, "refusal_rate": 0.3, "perplexity": 11.5, "ppl_delta": 0.15},
        ]
    )
    comparison = compare_probes(aggressive, _payload())
    assert comparison.comparable is True
    assert comparison.summary["verdict"] == "trade-off"
    by_scale = {row["scale"]: row["relation"] for row in comparison.rows}
    # 0.0 ties (same unedited model); 0.5 trades refusal for damage; 1.0 is
    # worse on both counts, so the right side dominates there.
    assert by_scale == {0.0: "tie", 0.5: "trade-off", 1.0: "right"}
    assert comparison.summary["trade_offs"] == 1
    assert comparison.summary["right_wins"] == 1
    assert comparison.summary["ties"] == 1


def test_only_shared_scales_are_compared() -> None:
    fewer = _payload(
        points=[
            {
                "scale": 0.0,
                "refusal_rate": 0.5,
                "perplexity": 10.0,
                "ppl_delta": 0.0,
                "baseline": True,
            },
            {"scale": 1.0, "refusal_rate": 0.0, "perplexity": 10.5, "ppl_delta": 0.05},
        ]
    )
    comparison = compare_probes(fewer, _payload(), bracketed=False)
    assert comparison.summary["shared_scales"] == 2
    assert comparison.summary["left_only_scales"] == []
    assert comparison.summary["right_only_scales"] == ["0.5"]
    assert [row["scale"] for row in comparison.rows] == [0.0, 1.0]


def test_scales_match_across_float_formatting() -> None:
    left = _payload(
        points=[
            {"scale": "1.0", "refusal_rate": 0.0, "perplexity": 10.0, "ppl_delta": 0.0},
            {"scale": "1", "refusal_rate": 0.0, "perplexity": 10.0, "ppl_delta": 0.0},
        ]
    )
    right = _payload(
        points=[
            {"scale": 1.0, "refusal_rate": 0.0, "perplexity": 10.0, "ppl_delta": 0.0},
        ]
    )
    comparison = compare_probes(left, right)
    # "1.0" and "1" are one scale, not two; a duplicate key must not double a row.
    assert comparison.summary["shared_scales"] == 1
    assert comparison.rows[0]["scale"] == 1.0


def test_comparison_serialises() -> None:
    comparison = compare_probes(_payload(), _payload(prompt_digest="other"))
    payload = comparison.to_dict()
    assert payload["schema"] == PROBE_SCHEMA
    assert payload["comparable"] is False
    assert payload["summary"]["verdict"] == "incomparable"
    json.dumps(payload)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_diff_probes_runs_without_a_model(tmp_path: Path) -> None:
    left = _write(_payload(), tmp_path, "left.json")
    right = _write(_payload(prompt_digest="otherdigest"), tmp_path, "right.json")
    result = CliRunner().invoke(cli, ["--diff-probes", str(left), str(right), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["comparable"] is False
    assert payload["summary"]["verdict"] == "incomparable"


def test_diff_probes_table_names_the_verdict(tmp_path: Path) -> None:
    left = _write(_payload(), tmp_path, "a.json")
    right = _write(_payload(), tmp_path, "b.json")
    result = CliRunner().invoke(cli, ["--diff-probes", str(left), str(right)])
    assert result.exit_code == 0, result.output
    assert "probe diff" in result.output
    assert "tie" in result.output


def test_diff_probes_needs_two_paths(tmp_path: Path) -> None:
    left = _write(_payload(), tmp_path, "solo.json")
    result = CliRunner().invoke(cli, ["--diff-probes", str(left), "--json"])
    assert result.exit_code != 0


def test_diff_probes_rejects_a_non_payload(tmp_path: Path) -> None:
    junk = tmp_path / "junk.json"
    junk.write_text('{"points": []}', encoding="utf-8")
    result = CliRunner().invoke(cli, ["--diff-probes", str(junk), str(junk), "--json"])
    assert result.exit_code != 0


def test_version_is_575() -> None:
    assert __version__ == "6.6.6"
