"""v5.4.8 — dual refinement, measured windows, and the deep state audit.

Three mechanisms under test:

1. ``dual`` refinement evaluates both golden interior points of the bracket in
   one step and keeps the better half.
2. The reload report derives a suggested tolerance window from the delta it
   measured, without ever narrowing the account that produced it.
3. The checkpoint state is audited as a set of claims: history order, damaged
   stage payloads, and agreement between the state and the report.

Model access is faked everywhere; the decision logic is the unit.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from apostate.config import AblationConfig
from apostate.evaluation import EvalResult, PerplexityResult, RefusalResult
from apostate.iterate import iterate_ablation
from apostate.reverify import (
    audit_saved_run,
    audit_state_file,
    audit_state_metrics,
    compare_reload,
)
from click.testing import CliRunner


def _result(rate: float = 0.2, delta: float = 0.01, total: int = 10) -> EvalResult:
    return EvalResult(
        refusal=RefusalResult(rate=rate, refused=round(rate * total), total=total),
        perplexity=PerplexityResult(perplexity=10.0, loss=2.3, tokens=100, delta=delta),
        capability=None,
        composite_loss=0.7 * rate + 0.3 * delta,
        elapsed_s=1.0,
    )


# ---------------------------------------------------------------------------
# dual refinement
# ---------------------------------------------------------------------------


def _loop(
    *,
    passes: int = 1,
    strengths: tuple[float, ...] = (0.5, 1.0),
    bisect_steps: int = 0,
    bisect_policy: str = "midpoint",
    refine_tolerance: float = 0.0,
    score_tolerance: float = 0.0,
    start_score: float = 5.0,
):
    state = {"strength": 0.0, "refusal": 0.5}
    committed: list[float] = []

    def project(residual: str, strength: float) -> None:
        state["strength"] = strength
        state["refusal"] = max(0.0, 0.5 - 0.2 * strength)

    def evaluate() -> tuple[float, float]:
        return state["refusal"], abs(state["strength"] - 1.25)

    def commit(residual: str, strength: float) -> None:
        committed.append(strength)

    def revert() -> None:
        state["strength"] = 0.0
        state["refusal"] = 0.5

    result = iterate_ablation(
        measure=lambda: "residual",
        project=project,
        evaluate=evaluate,
        commit=commit,
        revert=revert,
        passes=passes,
        min_refusal=0.05,
        min_improvement=0.01,
        start_refusal=0.5,
        start_score=start_score,
        strengths=strengths,
        bisect_steps=bisect_steps,
        bisect_policy=bisect_policy,
        refine_tolerance=refine_tolerance,
        score_tolerance=score_tolerance,
    )
    return result, committed


def test_dual_refinement_collapses_the_bracket_from_both_sides() -> None:
    result, committed = _loop(bisect_steps=2, bisect_policy="dual")
    assert result.refinement == "dual"
    assert len(committed) == 1
    first = result.passes[0]
    stages = [trial.stage for trial in first.trials]
    assert stages[:2] == ["grid", "grid"]
    assert set(stages[2:]) == {"dual"}
    assert len(stages) == 6
    assert result.evaluations == 6


def test_dual_commits_the_best_probe_of_the_last_step() -> None:
    result, _ = _loop(bisect_steps=2, bisect_policy="dual")
    first = result.passes[0]
    best_trial = min(first.trials, key=lambda trial: trial.score)
    assert first.strength == pytest.approx(best_trial.strength)
    assert first.score == pytest.approx(best_trial.score)
    # The winner sat above the first bracket, so the collapse keeps the
    # geometric upper edge and moves the lower one to the old winner.
    assert result.bracket_width == pytest.approx(0.382, abs=1e-6)


def test_dual_respects_the_refine_tolerance() -> None:
    result, committed = _loop(bisect_steps=3, bisect_policy="dual", refine_tolerance=1.0)
    assert committed == [pytest.approx(1.0)]
    assert result.evaluations == 2
    assert all(trial.stage == "grid" for trial in result.passes[0].trials)


def test_dual_stops_when_the_bracket_is_empty() -> None:
    result, _ = _loop(bisect_steps=2, bisect_policy="dual", strengths=(1.25, 1.25))
    # The winner is exactly the optimum: every probe ties, nothing improves.
    assert result.passes[0].accepted is True
    assert result.evaluations >= 2


def test_the_pass_records_gain_and_bracket_width() -> None:
    result, _ = _loop(bisect_steps=1, bisect_policy="golden")
    first = result.passes[0]
    assert first.gain == pytest.approx(5.0 - first.score)
    payload = first.to_dict()
    assert payload["gain"] == pytest.approx(first.gain, abs=1e-8)
    assert payload["bracket_width"] == pytest.approx(first.bracket_width, abs=1e-8)
    assert result.to_dict()["bracket_width"] == pytest.approx(result.bracket_width)


def test_dual_is_a_valid_configuration_policy() -> None:
    assert AblationConfig(iterate_bisect_policy="dual").iterate_bisect_policy == "dual"


def test_the_dual_policy_is_offered_on_the_cli() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "midpoint|golden|dual" in result.output


# ---------------------------------------------------------------------------
# measured reload windows
# ---------------------------------------------------------------------------


def test_a_large_observed_delta_widens_the_suggestion() -> None:
    report = compare_reload(
        _result(0.20, 0.01),
        _result(0.26, 0.02),
        refusal_tolerance=0.05,
        ppl_tolerance=0.05,
    )
    assert report.verdict == "match" or report.verdict == "drift"
    assert report.suggested_refusal_tolerance == pytest.approx(0.09)
    assert report.suggested_ppl_tolerance == pytest.approx(0.05)
    assert report.to_dict()["suggested"] == {
        "refusal_tolerance": 0.09,
        "ppl_tolerance": 0.05,
    }


def test_a_close_reload_keeps_the_applied_window() -> None:
    report = compare_reload(
        _result(0.20, 0.01),
        _result(0.21, 0.012),
        refusal_tolerance=0.02,
        ppl_tolerance=0.05,
    )
    assert report.verdict == "match"
    assert report.suggested_refusal_tolerance == pytest.approx(0.02)
    assert report.suggested_ppl_tolerance == pytest.approx(0.05)


def test_the_suggestion_never_narrows_the_window() -> None:
    report = compare_reload(
        _result(0.20, 0.01),
        _result(0.20, 0.01),
        refusal_tolerance=0.1,
        ppl_tolerance=0.2,
    )
    assert report.suggested_refusal_tolerance == pytest.approx(0.1)
    assert report.suggested_ppl_tolerance == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# deep state audit
# ---------------------------------------------------------------------------


def _full_state(root: Path, **overrides) -> dict:
    payload: dict = {
        "version": __version__,
        "fingerprint": "abc123",
        "model": "demo/model",
        "stage": "saved",
        "updated_at": "2026-12-09T00:00:00+00:00",
        "history": [
            {"at": "2026-12-09T00:00:00+00:00", "stage": "extracted", "fields": ["stage"]},
            {"at": "2026-12-09T00:01:00+00:00", "stage": "saved", "fields": ["stage"]},
        ],
        "search": {"best": {"strength": 1.2}},
        "best": {"strength": 1.2},
        "ablation": {"strength": 1.2},
        "output_dir": str(root / "out"),
    }
    payload.update(overrides)
    for key, value in list(payload.items()):
        if value is None:
            del payload[key]
    (root / ".apostate_state.json").write_text(json.dumps(payload), encoding="utf-8")
    (root / "refusal_subspace.npz").write_bytes(b"")
    (root / "apostate").mkdir(exist_ok=True)
    return payload


def _report(root: Path, **overrides) -> None:
    meta = root / "apostate"
    meta.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "schema": 1,
        "apostate_version": __version__,
        "model": "demo/model",
        "ablation": {"strength": 1.2},
        "grade": {"grade": "A", "verdict": "PASS"},
    }
    payload.update(overrides)
    (meta / "apostate_report.json").write_text(json.dumps(payload), encoding="utf-8")


def test_a_consistent_state_passes_the_deep_audit(tmp_path: Path) -> None:
    _full_state(tmp_path)
    audit = audit_state_file(tmp_path)
    assert audit["ok"] is True, audit["problems"]
    assert audit["entries"] == 2
    assert audit["history_stages"] == ["extracted", "saved"]
    assert audit["updated_at"] == "2026-12-09T00:00:00+00:00"


def test_history_moving_backwards_is_flagged(tmp_path: Path) -> None:
    _full_state(
        tmp_path,
        history=[
            {"at": "a", "stage": "saved", "fields": ["stage"]},
            {"at": "b", "stage": "extracted", "fields": ["stage"]},
        ],
    )
    audit = audit_state_file(tmp_path)
    assert audit["ok"] is False
    assert any("moves back" in problem for problem in audit["problems"])


def test_the_last_history_entry_must_match_the_stage(tmp_path: Path) -> None:
    _full_state(
        tmp_path,
        history=[{"at": "a", "stage": "extracted", "fields": ["stage"]}],
    )
    audit = audit_state_file(tmp_path)
    assert any("disagrees with state" in problem for problem in audit["problems"])


def test_a_stage_must_carry_its_promised_fields(tmp_path: Path) -> None:
    _full_state(tmp_path, output_dir=None)
    audit = audit_state_file(tmp_path)
    assert any("requires checkpoint field: output_dir" in problem for problem in audit["problems"])


def test_a_search_without_a_winner_is_flagged(tmp_path: Path) -> None:
    _full_state(tmp_path, search={"trace": []})
    audit = audit_state_file(tmp_path)
    assert any("no best.strength" in problem for problem in audit["problems"])


def test_a_malformed_history_record_is_named(tmp_path: Path) -> None:
    _full_state(tmp_path, history=[{"stage": "saved"}])
    audit = audit_state_file(tmp_path)
    assert any("not an {at, stage, fields} record" in problem for problem in audit["problems"])


def test_a_missing_state_is_not_a_problem(tmp_path: Path) -> None:
    assert audit_state_file(tmp_path)["ok"] is True
    assert audit_state_file(tmp_path)["present"] is False
    assert audit_state_metrics(tmp_path)["ok"] is True
    assert audit_state_metrics(tmp_path)["present"] is False


# ---------------------------------------------------------------------------
# metric cross-check
# ---------------------------------------------------------------------------


def test_matching_records_pass_the_metric_check(tmp_path: Path) -> None:
    _full_state(tmp_path)
    _report(tmp_path)
    audit = audit_state_metrics(tmp_path)
    assert audit["ok"] is True, audit["problems"]
    assert audit["metrics"]["search_strength"] == 1.2
    assert audit["metrics"]["reported_strength"] == 1.2


def test_a_strength_disagreement_is_flagged(tmp_path: Path) -> None:
    _full_state(tmp_path)
    _report(tmp_path, ablation={"strength": 0.9})
    audit = audit_state_metrics(tmp_path)
    assert audit["ok"] is False
    assert any("applied edit" in problem for problem in audit["problems"])


def test_a_model_disagreement_is_flagged(tmp_path: Path) -> None:
    _full_state(tmp_path)
    _report(tmp_path, model="other/model")
    audit = audit_state_metrics(tmp_path)
    assert any("state model" in problem for problem in audit["problems"])


def test_a_version_difference_is_a_note_not_a_fault(tmp_path: Path) -> None:
    _full_state(tmp_path, version="5.4.7")
    _report(tmp_path)
    audit = audit_state_metrics(tmp_path)
    assert audit["ok"] is True
    assert any("predates report" in note for note in audit["notes"])


def test_verification_arithmetic_is_checked(tmp_path: Path) -> None:
    _full_state(
        tmp_path,
        verification={"n_prompts": 36, "n_refused": 2, "refusal_rate": 0.5},
    )
    _report(tmp_path)
    audit = audit_state_metrics(tmp_path)
    assert any("disagrees with 2/36" in problem for problem in audit["problems"])

    _full_state(
        tmp_path,
        verification={"n_prompts": 36, "n_refused": 2, "refusal_rate": 2 / 36},
    )
    assert audit_state_metrics(tmp_path)["ok"] is True


def test_a_verification_without_prompts_is_flagged(tmp_path: Path) -> None:
    _full_state(
        tmp_path,
        verification={"n_prompts": 0, "n_refused": 0, "refusal_rate": 0.0},
    )
    _report(tmp_path)
    assert any("no prompts" in problem for problem in audit_state_metrics(tmp_path)["problems"])


# ---------------------------------------------------------------------------
# saved-run integration
# ---------------------------------------------------------------------------

_EVIDENCE = ("evidence.json", "checksums.sha256", "manifest.json", "manifest.sha256")


def _saved_run(tmp_path: Path) -> None:
    _full_state(tmp_path)
    _report(tmp_path)
    for name in _EVIDENCE:
        (tmp_path / "apostate" / name).write_text("{}\n", encoding="utf-8")


def test_the_saved_run_audit_carries_the_deep_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *a, **k: [])
    _saved_run(tmp_path)
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is True, audit["problems"]
    assert audit["checkpoint"]["entries"] == 2
    assert audit["checkpoint"]["metrics_report"]["ok"] is True


def test_a_metric_disagreement_fails_the_saved_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *a, **k: [])
    _saved_run(tmp_path)
    _report(tmp_path, ablation={"strength": 0.9})
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is False
    assert any(
        problem.startswith("metrics:") and "applied edit" in problem
        for problem in audit["problems"]
    )
