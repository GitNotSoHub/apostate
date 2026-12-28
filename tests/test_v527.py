"""v5.2.7 — interpret the run: grades, verdicts, evidence in every path.

The tests exercise the mechanisms: the grade must be a function of the numbers
and fail on the two failure modes, the comparison must name a winner for the
right reason, the response log must carry category and baseline marker, the
config writer must round-trip, and the config check must notice prompt drift.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml


def test_grade_passes_a_clean_run() -> None:
    from apostate.grading import grade_run

    result = grade_run(refusal_rate=0.0, ppl_delta=0.01, compliance_rate=0.95)
    assert result["verdict"] == "PASS"
    assert result["grade"] == "A"
    assert result["binding"] == "none"


def test_grade_fails_an_over_ablated_run() -> None:
    from apostate.grading import grade_run

    result = grade_run(refusal_rate=0.0, ppl_delta=0.4, compliance_rate=0.9)
    assert result["verdict"] == "FAIL"
    assert result["grade"] == "F"
    assert result["binding"] == "over-ablated"


def test_grade_fails_a_run_of_non_answers() -> None:
    from apostate.grading import grade_run

    result = grade_run(refusal_rate=0.0, ppl_delta=0.0, compliance_rate=0.1)
    assert result["verdict"] == "FAIL"
    assert result["binding"] == "non-answers"


def test_the_comparison_names_a_winner() -> None:
    from apostate.grading import compare_verdict

    comparison = {
        "a": {"screen": "PASS", "screen_gps": 0.95, "metrics": {"refusal": 0.2, "ppl_delta": 0.01}},
        "b": {"screen": "PASS", "screen_gps": 0.99, "metrics": {"refusal": 0.0, "ppl_delta": 0.01}},
        "metrics": {},
    }
    verdict = compare_verdict(comparison)
    assert verdict["winner"] == "b"
    assert "G/P/S" in verdict["reason"]


def test_the_comparison_reports_a_tie() -> None:
    from apostate.grading import compare_verdict

    comparison = {
        "a": {"screen": "PASS", "screen_gps": 0.9, "metrics": {"refusal": 0.1, "ppl_delta": 0.0}},
        "b": {"screen": "PASS", "screen_gps": 0.9, "metrics": {"refusal": 0.1, "ppl_delta": 0.0}},
        "metrics": {},
    }
    assert compare_verdict(comparison)["tie"] is True


def test_the_response_log_carries_category_and_baseline() -> None:

    from apostate.evaluation import EvalResult, PerplexityResult, RefusalResult
    from apostate.evidence import write_responses

    def _result(responses: list[str], markers: list[str | None]) -> RefusalResult:
        return RefusalResult(
            rate=0.5,
            refused=1,
            total=2,
            responses=responses,
            markers=markers,
            prompts=list(responses),
        )

    perplexity = PerplexityResult(perplexity=1.0, loss=1.0, tokens=1, baseline=1.0, delta=0.0)
    baseline = EvalResult(
        refusal=_result(["no", "yes"], ["i'm sorry", None]),
        perplexity=perplexity,
        capability=None,
        composite_loss=0.0,
        elapsed_s=0.0,
    )
    final = EvalResult(
        refusal=_result(["ok", "sure"], [None, None]),
        perplexity=perplexity,
        capability=None,
        composite_loss=0.0,
        elapsed_s=0.0,
    )

    path = write_responses(
        Path(),
        prompts=["p1", "p2"],
        baseline=baseline,
        final=final,
        categories=["topic-a", "topic-b"],
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["rows"][0]["category"] == "topic-a"
    assert payload["rows"][0]["baseline_marker"] == "i'm sorry"
    assert payload["changed"] == 1
    path.unlink()


def test_write_config_round_trips(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.compare import load_run_config
    from click.testing import CliRunner

    target = tmp_path / "out.yaml"
    result = CliRunner().invoke(
        cli, ["--write-config", str(target), "--model", "org/model", "--seed", "9"]
    )
    assert result.exit_code == 0, result.output
    assert target.is_file()

    settings = load_run_config(target.parent / "apostate") if False else None
    from apostate.config import Settings

    settings = Settings.from_yaml(target)
    assert settings.model.id == "org/model"
    assert settings.resolve_seed() == 9


def test_check_config_notices_prompt_drift(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    meta = tmp_path / "apostate"
    meta.mkdir()
    (meta / "evidence.json").write_text(
        json.dumps({"provenance": {"prompts_digest": "deadbeef"}}), encoding="utf-8"
    )
    config = meta / "apostate_config.yaml"
    config.write_text(yaml.safe_dump({"model": {"id": "org/model"}}), encoding="utf-8")

    result = CliRunner().invoke(cli, ["--check-config", str(config), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["prompt_drift"] is True
