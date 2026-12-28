"""v5.2.8 — the run says what to change next.

The tests exercise the mechanisms: the recommendation must follow the binding
constraint, the config check must suggest the nearest valid key, the card must
carry the grade, and the verification report must count substantive answers per
category.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml


def _comparison(*, refusal: float, ppl: float, tie: bool = False) -> dict[str, object]:
    return {
        "a": {
            "screen": "PASS",
            "screen_gps": 0.9,
            "metrics": {"refusal": refusal, "ppl_delta": ppl},
        },
        "b": {
            "screen": "PASS",
            "screen_gps": 0.9,
            "metrics": {"refusal": refusal, "ppl_delta": ppl},
        },
        "metrics": {},
        "tie": tie,
    }


def test_recommend_lowers_strength_when_over_ablated() -> None:
    from apostate.grading import recommend

    advice = recommend(_comparison(refusal=0.0, ppl=0.4))
    assert "lower" in advice["action"]
    assert "ablation.strength" in advice["keys"]


def test_recommend_raises_strength_when_refusal_is_intact() -> None:
    from apostate.grading import recommend

    advice = recommend(_comparison(refusal=0.3, ppl=0.0))
    assert "raise" in advice["action"]
    assert advice["keys"] == ["ablation.strength"]


def test_recommend_widens_the_range_on_a_tie() -> None:
    from apostate.grading import recommend

    advice = recommend(_comparison(refusal=0.0, ppl=0.0, tie=True))
    assert "widen" in advice["action"]
    assert "ablation.layer_start" in advice["keys"]


def test_check_config_suggests_the_nearest_key(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"modle": {"id": "x"}}), encoding="utf-8")

    result = CliRunner().invoke(cli, ["--check-config", str(path), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["suggestions"]["modle"] == "model"


def test_the_card_carries_the_grade() -> None:
    from apostate.hub import build_card_context, render_model_card

    context = build_card_context(
        base_model="org/model",
        model_name="m",
        repo_id="org/m",
        strength=1.0,
        layer_start=0,
        layer_end=4,
        n_layers=4,
        direction_mode="per-layer",
        pca_components=2,
        orthogonalize=True,
        n_pairs=6,
        quantize="none",
        seed=0,
        refusal_rate=0.0,
        baseline_refusal_rate=0.2,
        perplexity=1.0,
        baseline_perplexity=1.0,
        ppl_delta=0.0,
        n_benchmark_prompts=4,
        apostate_version="5.2.8",
        grade="A",
        grade_verdict="PASS",
        grade_binding="none",
    )
    card = render_model_card(context)
    assert "| grade |" in card
    assert "A · PASS" in card


def test_verification_counts_substantive_per_category() -> None:
    from apostate.verification import VerificationReport

    report = VerificationReport(
        n_prompts=2,
        n_refused=0,
        n_substantive=1,
        mean_tokens=10.0,
        categories={"topic-a": (0, 2)},
        verdict="abliterated",
        substantive_categories={"topic-a": 1},
    )
    payload = report.to_dict()
    assert payload["substantive_categories"] == {"topic-a": 1}
    assert payload["categories"]["topic-a"] == {"refused": 0, "total": 2}
