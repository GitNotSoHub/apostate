"""v5.4.6 — the artifact is checked, the loop converges, the search refines.

Three mechanisms under test:

1. Reload verification (OBLITERATUS's ``verify-checkpoint``): the saved
   directory is evaluated as a fresh model and compared with the in-process
   measurements under explicit tolerances.
2. Saved-run audit: manifest, report, evidence and the recorded reload verdict,
   without loading any weights.
3. Residual-loop convergence: a repeated residual digest stops the loop, and a
   deterministic bisection step evaluates a strength the grid cannot reach.

The model access is faked; comparison and decision logic are the units.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from apostate.config import AblationConfig, VerificationConfig
from apostate.evaluation import EvalResult, PerplexityResult, RefusalResult
from apostate.iterate import PassTrial, iterate_ablation
from apostate.reverify import audit_saved_run, compare_reload, run_reload_verification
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


# ---------------------------------------------------------------------------
# reload verification
# ---------------------------------------------------------------------------


def test_an_identical_reload_matches() -> None:
    report = compare_reload(_result(0.2, 0.01), _result(0.2, 0.01))
    assert report.verdict == "match"
    assert report.ok is True
    assert report.refusal_delta == pytest.approx(0.0)
    assert report.ppl_delta == pytest.approx(0.0)
    assert report.n_prompts == 10


def test_a_small_difference_is_a_match() -> None:
    report = compare_reload(_result(0.2, 0.01), _result(0.21, 0.02))
    assert report.verdict == "match"
    assert report.ok is True


def test_a_larger_difference_drifts_but_stays_usable() -> None:
    report = compare_reload(_result(0.2, 0.01), _result(0.23, 0.06))
    assert report.verdict == "drift"
    assert report.ok is True
    assert report.refusal_delta == pytest.approx(0.03)


def test_a_difference_beyond_twice_the_tolerance_is_a_mismatch() -> None:
    report = compare_reload(_result(0.2, 0.01), _result(0.3, 0.01))
    assert report.verdict == "mismatch"
    assert report.ok is False


def test_a_changed_prompt_count_is_a_mismatch() -> None:
    report = compare_reload(_result(0.2, 0.01, total=10), _result(0.2, 0.01, total=20))
    assert report.verdict == "mismatch"
    assert report.n_prompts == 20


def test_a_failed_reload_is_a_verdict_not_an_exception(tmp_path: Path) -> None:
    def explode() -> EvalResult:
        raise RuntimeError("boom")

    report = run_reload_verification(explode, tmp_path, _result(0.2, 0.01))
    assert report.verdict == "failed"
    assert report.ok is False
    assert "RuntimeError: boom" in (report.error or "")


def test_a_successful_reload_compares_the_results(tmp_path: Path) -> None:
    report = run_reload_verification(lambda: _result(0.2, 0.01), tmp_path, _result(0.2, 0.01))
    assert report.verdict == "match"
    assert report.model_dir == str(tmp_path)


def test_the_reload_report_serialises_the_verdict() -> None:
    payload = compare_reload(_result(), _result()).to_dict()
    assert payload["verdict"] == "match"
    assert payload["ok"] is True
    assert set(payload) >= {"model_dir", "n_prompts", "refusal_delta", "ppl_delta"}


# ---------------------------------------------------------------------------
# saved-run audit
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
    }
    (meta / "apostate_report.json").write_text(json.dumps(payload), encoding="utf-8")
    for name in ("evidence.json", "checksums.sha256", "manifest.json", "manifest.sha256"):
        (meta / name).write_text("{}\n", encoding="utf-8")
    return meta


def test_an_empty_directory_reports_the_missing_manifest(tmp_path: Path) -> None:
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is False
    assert any("no manifest.json" in problem for problem in audit["problems"])
    assert any("apostate_report.json" in problem for problem in audit["problems"])


def test_a_complete_run_survives_its_own_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_run(tmp_path)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is True
    assert audit["problems"] == []
    assert audit["version"] == __version__
    assert audit["reload"] is None


def test_a_recorded_mismatch_fails_the_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meta = _write_run(tmp_path)
    (meta / "reverify.json").write_text('{"verdict": "mismatch"}', encoding="utf-8")
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is False
    assert audit["reload"] == "mismatch"
    assert any("reload verification: mismatch" in problem for problem in audit["problems"])


def test_a_malformed_reload_record_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meta = _write_run(tmp_path)
    (meta / "reverify.json").write_text("{", encoding="utf-8")
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is False
    assert any("unreadable reverify.json" in problem for problem in audit["problems"])


def test_a_report_missing_required_fields_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_run(tmp_path, report={"schema": 1})
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    audit = audit_saved_run(tmp_path)
    required = {problem for problem in audit["problems"] if problem.startswith("report missing")}
    assert required == {
        "report missing field: apostate_version",
        "report missing field: model",
        "report missing field: ablation",
        "report missing field: grade",
    }


# ---------------------------------------------------------------------------
# bisection and structural convergence
# ---------------------------------------------------------------------------


def _loop(
    *,
    passes: int = 1,
    strengths: tuple[float, ...] = (0.5, 1.0),
    bisect_steps: int = 0,
    start_score: float = 5.0,
    fingerprint=None,
):
    state = {"strength": 0.0, "refusal": 0.5}
    committed: list[float] = []

    def measure() -> str:
        return "residual"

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
        measure=measure,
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
        fingerprint=fingerprint,
    )
    return result, committed


def test_bisection_reaches_a_strength_between_grid_points() -> None:
    result, committed = _loop(bisect_steps=1)
    assert result.stop_reason == "budget"
    assert result.accepted == 1
    assert committed == [pytest.approx(1.25)]
    assert result.passes[0].strength == pytest.approx(1.25)
    stages = [trial.stage for trial in result.passes[0].trials]
    assert stages == ["grid", "grid", "bisect"]
    assert result.evaluations == 3


def test_bisection_disabled_keeps_the_pure_grid() -> None:
    result, committed = _loop(bisect_steps=0)
    assert committed == [pytest.approx(1.0)]
    assert [trial.stage for trial in result.passes[0].trials] == ["grid", "grid"]
    assert result.evaluations == 2


def test_a_repeated_residual_digest_converges_the_loop() -> None:
    calls = {"evaluations": 0}

    def evaluate() -> tuple[float, float]:
        calls["evaluations"] += 1
        return 0.1, 1.0 - 0.5 * calls["evaluations"]

    result = iterate_ablation(
        measure=lambda: "same",
        project=lambda residual, strength: None,
        evaluate=evaluate,
        commit=lambda residual, strength: None,
        revert=lambda: None,
        passes=3,
        min_refusal=0.05,
        min_improvement=0.01,
        start_refusal=0.5,
        start_score=5.0,
        strengths=(0.5, 1.0),
        fingerprint=lambda residual: residual,
    )
    assert result.stop_reason == "converged"
    assert result.accepted == 1
    assert len(result.passes) == 1
    assert result.evaluations == 2


def test_a_pass_without_a_fingerprint_does_not_converge_early() -> None:
    ticks = {"score": 1.0}

    def evaluate() -> tuple[float, float]:
        ticks["score"] *= 0.5
        return 0.1, ticks["score"]

    result = iterate_ablation(
        measure=lambda: "residual",
        project=lambda residual, strength: None,
        evaluate=evaluate,
        commit=lambda residual, strength: None,
        revert=lambda: None,
        passes=2,
        min_refusal=0.0,
        min_improvement=0.01,
        start_refusal=0.5,
        start_score=5.0,
        strengths=(1.0,),
    )
    assert result.stop_reason == "budget"
    assert result.accepted == 2


def test_negative_bisection_steps_are_rejected() -> None:
    with pytest.raises(ValueError, match="bisect_steps"):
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
            bisect_steps=-1,
        )


def test_empty_strengths_are_still_rejected() -> None:
    with pytest.raises(ValueError, match="strengths"):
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
            strengths=(),
        )


def test_a_bisection_trial_serialises_its_stage() -> None:
    trial = PassTrial(strength=0.75, refusal_rate=0.1, score=0.4, stage="bisect")
    assert trial.to_dict()["stage"] == "bisect"
    assert trial.to_dict()["strength"] == 0.75


# ---------------------------------------------------------------------------
# configuration and CLI surface
# ---------------------------------------------------------------------------


def test_bisection_defaults_to_one_step() -> None:
    assert AblationConfig().iterate_bisect_steps == 1


def test_bisection_is_bounded() -> None:
    assert AblationConfig(iterate_bisect_steps=0).iterate_bisect_steps == 0
    assert AblationConfig(iterate_bisect_steps=4).iterate_bisect_steps == 4
    with pytest.raises(ValidationError):
        AblationConfig(iterate_bisect_steps=5)
    with pytest.raises(ValidationError):
        AblationConfig(iterate_bisect_steps=-1)


def test_reload_verification_defaults_to_off() -> None:
    config = VerificationConfig()
    assert config.reload is False
    assert config.reload_tolerance == 0.02
    assert config.reload_ppl_tolerance == 0.05


def test_reload_tolerances_are_bounded() -> None:
    with pytest.raises(ValidationError):
        VerificationConfig(reload_tolerance=2.0)
    with pytest.raises(ValidationError):
        VerificationConfig(reload_ppl_tolerance=-0.1)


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


def test_cli_overrides_reach_the_settings() -> None:
    settings = _build_settings(
        iterate_bisect_steps=2,
        verify_reload=True,
        verify_reload_tolerance=0.03,
        verify_reload_ppl_tolerance=0.08,
    )
    assert settings.ablation.iterate_bisect_steps == 2
    assert settings.verification.reload is True
    assert settings.verification.reload_tolerance == 0.03
    assert settings.verification.reload_ppl_tolerance == 0.08


def test_the_new_flags_are_documented_in_help() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in ("--verify-run", "--verify-reload", "--iterate-bisect-steps"):
        assert flag in result.output


def test_verify_run_fails_on_a_directory_without_evidence(tmp_path: Path) -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--model", str(tmp_path), "--verify-run", str(tmp_path)])
    assert result.exit_code == 3
    combined = result.output + (result.stderr or "")
    assert "run broken" in combined or "no manifest.json" in combined
