"""v5.4.7 — the refinement searches, the scorers compose, the state is audited.

Four mechanisms under test:

1. Golden-ratio refinement: a probe on the far side of the winning bracket
   reaches a strength midpoint halving cannot reach in the same budget.
2. Score stall: an accepted pass whose gain is too small ends the loop.
3. Scorer composition: ``chain:name*weight+...`` is parsed, validated and
   summed through the registry.
4. Quantization-aware reload tolerances and the checkpoint-state audit.

Model access is faked everywhere; the decision logic is the unit.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from apostate.config import AblationConfig, ModelConfig, VerificationConfig
from apostate.evaluation import EvalResult, PerplexityResult, RefusalResult
from apostate.iterate import PassTrial, iterate_ablation
from apostate.reverify import (
    TOLERANCE_PRESETS,
    audit_checkpoint,
    audit_saved_run,
    compare_reload,
    effective_tolerances,
    run_reload_verification,
)
from apostate.scorers import (
    ChainScorer,
    ScoreContext,
    build_chain,
    parse_chain,
    resolve_scorer,
)
from click.testing import CliRunner
from pydantic import ValidationError


def _result(rate: float = 0.2, delta: float = 0.01, total: int = 10) -> EvalResult:
    return EvalResult(
        refusal=RefusalResult(rate=rate, refused=round(rate * total), total=total),
        perplexity=PerplexityResult(perplexity=10.0, loss=2.3, tokens=100, delta=delta),
        capability=None,
        composite_loss=0.7 * rate + 0.3 * delta,
        elapsed_s=1.0,
    )


def _context(objective: float = 0.5, baseline: float | None = 0.3) -> ScoreContext:
    return ScoreContext(
        result=_result(),
        objective=objective,
        baseline_objective=baseline,
    )


# ---------------------------------------------------------------------------
# golden refinement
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


def test_golden_refinement_probes_a_new_strength() -> None:
    result, committed = _loop(bisect_steps=2, bisect_policy="golden")
    assert result.refinement == "golden"
    assert committed == [pytest.approx(1.263924, abs=1e-5)]
    assert result.passes[0].strength == pytest.approx(1.263924, abs=1e-5)
    stages = [trial.stage for trial in result.passes[0].trials]
    assert stages == ["grid", "grid", "golden", "golden"]


def test_midpoint_refinement_is_unchanged_by_default() -> None:
    result, committed = _loop(bisect_steps=1)
    assert result.refinement == "midpoint"
    assert committed == [pytest.approx(1.25)]
    assert [trial.stage for trial in result.passes[0].trials] == ["grid", "grid", "bisect"]


def test_refine_tolerance_stops_before_spending_probes() -> None:
    result, committed = _loop(bisect_steps=3, refine_tolerance=1.0)
    assert committed == [pytest.approx(1.0)]
    assert result.evaluations == 2
    assert all(trial.stage == "grid" for trial in result.passes[0].trials)


def test_score_stall_ends_the_loop_after_a_small_gain() -> None:
    result, _ = _loop(score_tolerance=0.8, start_score=1.0)
    assert result.stop_reason == "stalled"
    assert result.accepted == 1
    assert result.evaluations == 2


def test_a_zero_score_tolerance_keeps_the_budget_stop() -> None:
    result, _ = _loop(passes=1, start_score=1.0)
    assert result.stop_reason == "budget"
    assert result.accepted == 1


def test_an_unknown_refinement_policy_is_rejected() -> None:
    with pytest.raises(ValueError, match="bisect_policy"):
        iterate_ablation(
            measure=lambda: "residual",
            project=lambda residual, strength: None,
            evaluate=lambda: (0.1, 0.2),
            commit=lambda residual, strength: None,
            revert=lambda: None,
            passes=1,
            min_refusal=0.05,
            min_improvement=0.01,
            start_refusal=0.5,
            start_score=1.0,
            bisect_policy="ternary",
        )


def test_negative_tolerances_are_rejected() -> None:
    with pytest.raises(ValueError, match="refine_tolerance"):
        iterate_ablation(
            measure=lambda: "residual",
            project=lambda residual, strength: None,
            evaluate=lambda: (0.1, 0.2),
            commit=lambda residual, strength: None,
            revert=lambda: None,
            passes=1,
            min_refusal=0.05,
            min_improvement=0.01,
            start_refusal=0.5,
            start_score=1.0,
            refine_tolerance=-0.1,
        )
    with pytest.raises(ValueError, match="score_tolerance"):
        iterate_ablation(
            measure=lambda: "residual",
            project=lambda residual, strength: None,
            evaluate=lambda: (0.1, 0.2),
            commit=lambda residual, strength: None,
            revert=lambda: None,
            passes=1,
            min_refusal=0.05,
            min_improvement=0.01,
            start_refusal=0.5,
            start_score=1.0,
            score_tolerance=-0.1,
        )


def test_a_golden_trial_serialises_its_stage() -> None:
    trial = PassTrial(strength=1.1, refusal_rate=0.1, score=0.2, stage="golden")
    assert trial.to_dict()["stage"] == "golden"


def test_the_iteration_record_names_the_refinement() -> None:
    result, _ = _loop(bisect_steps=1, bisect_policy="golden")
    payload = result.to_dict()
    assert payload["refinement"] == "golden"
    assert payload["passes"][0]["trials"][-1]["stage"] == "golden"


# ---------------------------------------------------------------------------
# scorer composition
# ---------------------------------------------------------------------------


def test_a_chain_parses_weights_and_prefix() -> None:
    assert parse_chain("refusal*0.7+policy*0.3") == [("refusal", 0.7), ("policy", 0.3)]
    assert parse_chain("chain:relative") == [("relative", 1.0)]


def test_a_chain_sums_its_terms() -> None:
    chain = build_chain("chain:refusal*2+policy")
    ctx = _context(objective=0.5)
    expected = 2.0 * (0.2 + 1e-4 * 0.01) + 0.5
    assert chain.score(ctx) == pytest.approx(expected)


def test_a_chain_delegates_the_baseline() -> None:
    chain = build_chain("chain:relative*2")
    assert chain.baseline_score(_context(baseline=0.3)) == pytest.approx(0.6)


def test_a_chain_reports_its_spec() -> None:
    payload = build_chain("chain:refusal*0.6+relative*0.4").to_dict()
    assert payload["spec"] == "chain:refusal*0.6+relative*0.4"
    assert payload["parts"] == [
        {"name": "refusal", "weight": 0.6},
        {"name": "relative", "weight": 0.4},
    ]


def test_resolve_scorer_accepts_a_chain_spec() -> None:
    scorer = resolve_scorer("chain:policy*0.5+refusal*0.5")
    assert isinstance(scorer, ChainScorer)
    assert scorer.score(_context(objective=0.4)) == pytest.approx(
        0.5 * 0.4 + 0.5 * (0.2 + 1e-4 * 0.01)
    )


def test_a_chain_rejects_bad_specs() -> None:
    from apostate.config import ConfigurationError

    with pytest.raises(ConfigurationError, match="empty"):
        parse_chain("chain:")
    with pytest.raises(ConfigurationError, match="empty term"):
        parse_chain("chain:policy++refusal")
    with pytest.raises(ConfigurationError, match="not a number"):
        parse_chain("chain:policy*heavy")
    with pytest.raises(ConfigurationError, match="positive"):
        parse_chain("chain:policy*0")
    with pytest.raises(ConfigurationError, match="names a spec"):
        parse_chain("chain:chain:policy")


def test_an_unknown_chain_term_fails_before_the_run() -> None:
    from apostate.config import ConfigurationError

    with pytest.raises(ConfigurationError, match="unknown scorer"):
        build_chain("chain:nonexistent*0.5")


# ---------------------------------------------------------------------------
# quantization-aware reload tolerances
# ---------------------------------------------------------------------------


def test_none_quantization_keeps_the_configured_window() -> None:
    assert effective_tolerances("none", refusal=0.02, ppl=0.05) == (0.02, 0.05)


def test_4bit_widens_both_tolerances() -> None:
    assert effective_tolerances("4bit-nf4") == (0.05, 0.12)
    assert effective_tolerances("4bit-fp4") == (0.05, 0.12)
    assert TOLERANCE_PRESETS["8bit"] == (0.03, 0.08)


def test_a_wider_operator_setting_is_never_narrowed() -> None:
    assert effective_tolerances("4bit-nf4", refusal=0.2, ppl=0.5) == (0.2, 0.5)


def test_an_unknown_method_falls_back_to_full_precision() -> None:
    assert effective_tolerances("int3") == (0.02, 0.05)


def test_the_reload_report_records_the_tolerance_source() -> None:
    report = compare_reload(
        _result(0.2, 0.01),
        _result(0.22, 0.02),
        refusal_tolerance=0.05,
        ppl_tolerance=0.12,
        tolerance_source="preset:4bit-nf4",
    )
    assert report.verdict == "match"
    assert report.to_dict()["tolerance_source"] == "preset:4bit-nf4"


def test_a_failed_reload_keeps_the_source(tmp_path: Path) -> None:
    def explode() -> EvalResult:
        raise RuntimeError("boom")

    report = run_reload_verification(
        explode,
        tmp_path,
        _result(),
        tolerance_source="preset:8bit",
    )
    assert report.verdict == "failed"
    assert report.tolerance_source == "preset:8bit"


# ---------------------------------------------------------------------------
# checkpoint audit
# ---------------------------------------------------------------------------


def _state(root: Path, **overrides) -> Path:
    payload = {
        "version": __version__,
        "fingerprint": "abc123",
        "model": "demo/model",
        "stage": "saved",
    }
    payload.update(overrides)
    path = root / ".apostate_state.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_a_missing_state_file_is_not_a_problem(tmp_path: Path) -> None:
    audit = audit_checkpoint(tmp_path)
    assert audit["ok"] is True
    assert audit["present"] is False
    assert audit["problems"] == []


def test_a_consistent_saved_state_passes(tmp_path: Path) -> None:
    _state(tmp_path)
    (tmp_path / "refusal_subspace.npz").write_bytes(b"")
    (tmp_path / "apostate").mkdir()
    audit = audit_checkpoint(tmp_path)
    assert audit["ok"] is True
    assert audit["stage"] == "saved"
    assert audit["fingerprint"] == "abc123"


def test_a_stage_without_its_archive_is_a_problem(tmp_path: Path) -> None:
    _state(tmp_path, stage="extracted")
    audit = audit_checkpoint(tmp_path)
    assert audit["ok"] is False
    assert any("requires refusal_subspace.npz" in problem for problem in audit["problems"])


def test_an_unknown_stage_is_named(tmp_path: Path) -> None:
    _state(tmp_path, stage="teleported")
    audit = audit_checkpoint(tmp_path)
    assert audit["ok"] is False
    assert any("stage unknown" in problem for problem in audit["problems"])


def test_a_missing_state_field_is_named(tmp_path: Path) -> None:
    _state(tmp_path)
    (tmp_path / ".apostate_state.json").write_text(
        json.dumps({"version": __version__, "model": "x", "stage": "init"}),
        encoding="utf-8",
    )
    audit = audit_checkpoint(tmp_path)
    assert any("missing field: fingerprint" in problem for problem in audit["problems"])


def test_a_non_object_state_is_reported(tmp_path: Path) -> None:
    (tmp_path / ".apostate_state.json").write_text("[]", encoding="utf-8")
    audit = audit_checkpoint(tmp_path)
    assert audit["ok"] is False
    assert any("not a JSON object" in problem for problem in audit["problems"])


# ---------------------------------------------------------------------------
# saved-run audit integration
# ---------------------------------------------------------------------------


def _write_run(tmp_path: Path, *, report: dict | None = None) -> Path:
    meta = tmp_path / "apostate"
    meta.mkdir(parents=True, exist_ok=True)
    payload = report or {
        "schema": 1,
        "apostate_version": __version__,
        "model": "demo/model",
        "ablation": {},
        "grade": {},
        "scorer": {"name": "relative"},
    }
    (meta / "apostate_report.json").write_text(json.dumps(payload), encoding="utf-8")
    for name in ("evidence.json", "checksums.sha256", "manifest.json", "manifest.sha256"):
        (meta / name).write_text("{}\n", encoding="utf-8")
    return meta


def test_a_recorded_mismatch_still_reports_the_scorer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meta = _write_run(tmp_path)
    (meta / "reverify.json").write_text('{"verdict": "mismatch"}', encoding="utf-8")
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *a, **k: [])
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is False
    assert audit["reload"] == "mismatch"
    assert audit["scorer"] == "relative"
    assert audit["checkpoint"]["present"] is False


def test_a_broken_checkpoint_fails_the_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_run(tmp_path)
    _state(tmp_path, stage="saved")
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *a, **k: [])
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is False
    assert any(problem.startswith("checkpoint:") for problem in audit["problems"])


# ---------------------------------------------------------------------------
# journal report context
# ---------------------------------------------------------------------------


def test_the_audit_row_carries_the_report_context(tmp_path: Path) -> None:
    from apostate.journal import audit_run, audit_trend

    meta = tmp_path / "run" / "apostate"
    meta.mkdir(parents=True)
    (meta / "basis_journal.json").write_text(
        json.dumps({"journal_version": 1, "model_id": "demo", "entries": []}),
        encoding="utf-8",
    )
    (meta / "apostate_report.json").write_text(
        json.dumps(
            {
                "apostate_version": __version__,
                "model": "demo/model",
                "scorer": {"name": "chain:refusal*0.7+relative*0.3"},
                "grade": {"verdict": "abliterated"},
            }
        ),
        encoding="utf-8",
    )

    row = audit_run(tmp_path / "run")
    assert row["report"]["version"] == __version__
    assert row["report"]["scorer"] == "chain:refusal*0.7+relative*0.3"
    assert row["report"]["grade"] == {"verdict": "abliterated"}

    trend = audit_trend(tmp_path)
    assert trend["scorers"] == ["chain:refusal*0.7+relative*0.3"]
    assert trend["versions"] == [__version__]


def test_a_run_without_a_report_has_no_context(tmp_path: Path) -> None:
    from apostate.journal import audit_run

    meta = tmp_path / "apostate"
    meta.mkdir(parents=True)
    (meta / "basis_journal.json").write_text(
        json.dumps({"journal_version": 1, "model_id": "demo", "entries": []}),
        encoding="utf-8",
    )
    assert audit_run(tmp_path)["report"] is None


# ---------------------------------------------------------------------------
# configuration and CLI surface
# ---------------------------------------------------------------------------


def test_the_refinement_defaults_are_backward_compatible() -> None:
    config = AblationConfig()
    assert config.iterate_bisect_policy == "midpoint"
    assert config.iterate_refine_tolerance == 0.0
    assert config.iterate_score_tolerance == 0.0


def test_the_refinement_policy_is_constrained() -> None:
    assert AblationConfig(iterate_bisect_policy="golden").iterate_bisect_policy == "golden"
    with pytest.raises(ValidationError):
        AblationConfig(iterate_bisect_policy="ternary")


def test_the_new_tolerances_are_bounded() -> None:
    with pytest.raises(ValidationError):
        AblationConfig(iterate_refine_tolerance=2.0)
    with pytest.raises(ValidationError):
        AblationConfig(iterate_score_tolerance=-0.1)


def test_auto_tolerance_defaults_on() -> None:
    assert VerificationConfig().reload_auto_tolerance is True
    assert ModelConfig().dtype == "auto"


def _build_settings(**overrides):
    from apostate.cli import build_settings

    base = {
        "model": "demo/model",
        "config_path": None,
        "output_dir": None,
        "quantize": None,
        "auto_tune": True,
        "coeff": None,
        "layer_start": None,
        "layer_end": None,
        "pca_components": None,
        "benchmark_prompts": None,
        "upload_repo": None,
        "verbose": False,
        "resume": False,
        "device_map": None,
        "seed": None,
        "private": None,
    }
    base.update(overrides)
    return build_settings(**base)


def test_cli_overrides_reach_the_new_settings() -> None:
    settings = _build_settings(
        iterate_bisect_policy="golden",
        iterate_refine_tolerance=0.02,
        iterate_score_tolerance=0.015,
        verify_reload_auto_tolerance=False,
    )
    assert settings.ablation.iterate_bisect_policy == "golden"
    assert settings.ablation.iterate_refine_tolerance == 0.02
    assert settings.ablation.iterate_score_tolerance == 0.015
    assert settings.verification.reload_auto_tolerance is False


def test_the_new_flags_are_documented_in_help() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--iterate-bisect-policy",
        "--iterate-refine-tolerance",
        "--iterate-score-tolerance",
        "--verify-auto-tolerance",
    ):
        assert flag in result.output


def test_plan_reports_the_refinement_policy() -> None:
    from apostate.api import Apostate

    plan = Apostate(settings=_build_settings()).plan()
    assert plan["iterate_bisect_policy"] == "midpoint"
    assert plan["iterate_refine_tolerance"] == 0.0
    assert plan["iterate_score_tolerance"] == 0.0
    assert plan["verify_reload_auto_tolerance"] is True
