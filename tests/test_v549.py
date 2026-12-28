"""v5.4.9 — the window learns, the verdict recommends, the state records time.

Four mechanisms under test:

1. The calibration ledger records observed reload deltas and hands the worst
   one back, plus a margin, to the next run.
2. ``tolerance_plan`` resolves three floors and names the account that won.
3. ``ReloadReport`` names the axis that failed and the action it supports.
4. ``audit_state_file`` reads timestamps and spans; ``audit_saved_run`` checks
   report field types and returns the metric notes.

Model access is faked everywhere; the decision logic is the unit.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from apostate.config import VerificationConfig
from apostate.evaluation import EvalResult, PerplexityResult, RefusalResult
from apostate.iterate import iterate_ablation
from apostate.reverify import (
    CALIBRATION_NAME,
    audit_saved_run,
    audit_state_file,
    calibrated_tolerances,
    compare_reload,
    effective_tolerances,
    read_calibration,
    record_calibration,
    tolerance_plan,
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


# ---------------------------------------------------------------------------
# calibration ledger
# ---------------------------------------------------------------------------


def test_an_empty_ledger_reads_as_empty(tmp_path: Path) -> None:
    ledger = read_calibration(tmp_path)
    assert ledger["methods"] == {}
    assert ledger["path"].endswith(CALIBRATION_NAME)


def test_recorded_deltas_are_read_back(tmp_path: Path) -> None:
    path = record_calibration(
        tmp_path,
        "demo::none",
        refusal_delta=0.02,
        ppl_delta=0.01,
        at="2026-12-09T00:00:00+00:00",
    )
    record_calibration(tmp_path, "demo::none", refusal_delta=0.05, ppl_delta=0.03)
    assert path.name == CALIBRATION_NAME
    rows = read_calibration(tmp_path)["methods"]["demo::none"]
    assert len(rows) == 2
    assert rows[0]["refusal_delta"] == pytest.approx(0.02)


def test_the_calibrated_window_is_the_worst_delta_plus_margin(tmp_path: Path) -> None:
    record_calibration(tmp_path, "demo::none", refusal_delta=0.02, ppl_delta=0.01)
    record_calibration(tmp_path, "demo::none", refusal_delta=0.05, ppl_delta=0.03)
    assert calibrated_tolerances(tmp_path, "demo::none", margin=0.1) == (
        pytest.approx(0.055),
        pytest.approx(0.033),
    )


def test_the_ledger_keeps_the_last_32_rows(tmp_path: Path) -> None:
    for index in range(40):
        record_calibration(
            tmp_path,
            "demo::none",
            refusal_delta=index / 1000.0,
            ppl_delta=0.0,
        )
    rows = read_calibration(tmp_path)["methods"]["demo::none"]
    assert len(rows) == 32
    assert rows[0]["refusal_delta"] == pytest.approx(0.008)


def test_a_missing_ledger_means_no_calibration(tmp_path: Path) -> None:
    assert calibrated_tolerances(tmp_path, "demo::none") is None


def test_a_negative_margin_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="margin"):
        calibrated_tolerances(tmp_path, "demo::none", margin=-0.1)


def test_a_corrupt_ledger_reads_as_empty(tmp_path: Path) -> None:
    (tmp_path / CALIBRATION_NAME).write_text("{not json", encoding="utf-8")
    assert read_calibration(tmp_path)["methods"] == {}


# ---------------------------------------------------------------------------
# tolerance planning
# ---------------------------------------------------------------------------


def test_a_wide_setting_is_the_source_when_nothing_else_applies() -> None:
    plan = tolerance_plan("int3", refusal=0.5, ppl=0.5)
    assert plan == {
        "refusal": 0.5,
        "ppl": 0.5,
        "source": "configured",
        "statistic": "max",
    }


def test_the_preset_widens_and_names_itself() -> None:
    plan = tolerance_plan("4bit-nf4", refusal=0.01, ppl=0.01)
    assert plan["refusal"] == pytest.approx(0.05)
    assert plan["ppl"] == pytest.approx(0.12)
    assert plan["source"] == "preset:4bit-nf4"


def test_the_calibration_outranks_the_preset() -> None:
    plan = tolerance_plan("none", refusal=0.02, ppl=0.05, calibrated=(0.2, 0.3))
    assert plan["refusal"] == pytest.approx(0.2)
    assert plan["ppl"] == pytest.approx(0.3)
    assert plan["source"] == "calibrated:none"


def test_a_narrow_calibration_changes_nothing() -> None:
    plan = tolerance_plan("none", refusal=0.02, ppl=0.05, calibrated=(0.001, 0.001))
    assert plan["source"] == "configured"
    assert plan["refusal"] == pytest.approx(0.02)


def test_effective_tolerances_accepts_a_calibration() -> None:
    assert effective_tolerances("none", calibrated=(0.2, 0.3)) == (
        pytest.approx(0.2),
        pytest.approx(0.3),
    )


# ---------------------------------------------------------------------------
# reload diagnosis
# ---------------------------------------------------------------------------


def test_a_refusal_driven_drift_is_a_reproject() -> None:
    report = compare_reload(
        _result(0.20, 0.01),
        _result(0.26, 0.02),
        refusal_tolerance=0.05,
        ppl_tolerance=0.05,
    )
    assert report.verdict == "drift"
    assert report.driver == "refusal"
    assert report.recommendation == "reproject"
    payload = report.to_dict()
    assert payload["driver"] == "refusal"
    assert payload["recommendation"] == "reproject"


def test_a_perplexity_driven_drift_is_a_recalibration() -> None:
    report = compare_reload(
        _result(0.20, 0.01),
        _result(0.20, 0.09),
        refusal_tolerance=0.05,
        ppl_tolerance=0.05,
    )
    assert report.verdict == "drift"
    assert report.driver == "perplexity"
    assert report.recommendation == "recalibrate"


def test_both_axes_failing_is_named() -> None:
    report = compare_reload(
        _result(0.20, 0.01),
        _result(0.26, 0.09),
        refusal_tolerance=0.05,
        ppl_tolerance=0.05,
    )
    assert report.driver == "both"
    assert report.recommendation == "reproject"


def test_a_clean_match_is_accepted() -> None:
    report = compare_reload(
        _result(0.20, 0.01),
        _result(0.21, 0.012),
        refusal_tolerance=0.05,
        ppl_tolerance=0.05,
    )
    assert report.verdict == "match"
    assert report.driver == "none"
    assert report.recommendation == "accept"


def test_a_prompt_count_mismatch_fails() -> None:
    report = compare_reload(
        _result(0.20, 0.01, total=10),
        _result(0.20, 0.01, total=5),
    )
    assert report.verdict == "mismatch"
    assert report.recommendation == "fail"


# ---------------------------------------------------------------------------
# timestamped state audit
# ---------------------------------------------------------------------------


def _full_state(root: Path, **overrides) -> dict:
    payload: dict = {
        "version": __version__,
        "fingerprint": "abc123",
        "model": "demo/model",
        "stage": "saved",
        "updated_at": "2026-12-09T00:01:00+00:00",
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


def test_the_state_audit_reports_the_span(tmp_path: Path) -> None:
    _full_state(tmp_path)
    audit = audit_state_file(tmp_path)
    assert audit["ok"] is True, audit["problems"]
    assert audit["started_at"] == "2026-12-09T00:00:00+00:00"
    assert audit["duration_s"] == pytest.approx(60.0)


def test_backwards_timestamps_are_flagged(tmp_path: Path) -> None:
    _full_state(
        tmp_path,
        history=[
            {"at": "2026-12-09T00:02:00+00:00", "stage": "extracted", "fields": ["stage"]},
            {"at": "2026-12-09T00:01:00+00:00", "stage": "saved", "fields": ["stage"]},
        ],
    )
    audit = audit_state_file(tmp_path)
    assert any("timestamp moves backwards" in problem for problem in audit["problems"])


def test_an_unparseable_timestamp_is_flagged(tmp_path: Path) -> None:
    _full_state(
        tmp_path,
        history=[{"at": "yesterday", "stage": "saved", "fields": ["stage"]}],
    )
    audit = audit_state_file(tmp_path)
    assert any("unparseable timestamp" in problem for problem in audit["problems"])


# ---------------------------------------------------------------------------
# saved-run report types and notes
# ---------------------------------------------------------------------------

_EVIDENCE = ("evidence.json", "checksums.sha256", "manifest.json", "manifest.sha256")


def _saved_run(tmp_path: Path, **report_overrides) -> None:
    _full_state(tmp_path)
    _report(tmp_path, **report_overrides)
    for name in _EVIDENCE:
        (tmp_path / "apostate" / name).write_text("{}\n", encoding="utf-8")


def test_a_wrong_report_field_type_fails_the_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *a, **k: [])
    _saved_run(tmp_path, grade="A")
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is False
    assert any("report field grade has type str" in problem for problem in audit["problems"])


def test_the_audit_returns_the_metric_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *a, **k: [])
    _saved_run(tmp_path)
    _full_state(tmp_path, version="5.4.8")
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is True, audit["problems"]
    assert any("predates report" in note for note in audit["notes"])


# ---------------------------------------------------------------------------
# probe counts
# ---------------------------------------------------------------------------


def _loop(*, bisect_steps: int = 0, bisect_policy: str = "dual"):
    state = {"strength": 0.0}

    def project(residual: str, strength: float) -> None:
        state["strength"] = strength

    def evaluate() -> tuple[float, float]:
        return max(0.0, 0.5 - 0.2 * state["strength"]), abs(state["strength"] - 1.25)

    return iterate_ablation(
        measure=lambda: "residual",
        project=project,
        evaluate=evaluate,
        commit=lambda residual, strength: None,
        revert=lambda: None,
        passes=1,
        min_refusal=0.05,
        min_improvement=0.01,
        start_refusal=0.5,
        start_score=5.0,
        strengths=(0.5, 1.0),
        bisect_steps=bisect_steps,
        bisect_policy=bisect_policy,
    )


def test_the_probe_count_is_recorded_per_pass() -> None:
    result = _loop(bisect_steps=2, bisect_policy="dual")
    assert result.passes[0].to_dict()["probes"] == 4
    assert result.passes[0].to_dict()["trials"].__len__() == 6


def test_a_pure_grid_spends_no_probes() -> None:
    result = _loop(bisect_steps=0)
    assert result.passes[0].to_dict()["probes"] == 0


# ---------------------------------------------------------------------------
# configuration and CLI surface
# ---------------------------------------------------------------------------


def test_the_calibration_defaults_are_on() -> None:
    config = VerificationConfig()
    assert config.reload_calibrate is True
    assert config.reload_calibration_margin == pytest.approx(0.1)


def test_the_calibration_margin_is_bounded() -> None:
    with pytest.raises(ValidationError):
        VerificationConfig(reload_calibration_margin=2.0)
    with pytest.raises(ValidationError):
        VerificationConfig(reload_calibration_margin=-0.1)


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


def test_cli_overrides_reach_the_calibration_settings() -> None:
    settings = _build_settings(
        verify_reload_calibrate=False,
        verify_reload_calibration_margin=0.25,
    )
    assert settings.verification.reload_calibrate is False
    assert settings.verification.reload_calibration_margin == pytest.approx(0.25)


def test_the_new_flags_are_documented_in_help() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in ("--verify-calibrate", "--verify-calibration-margin"):
        assert flag in result.output


def test_plan_reports_the_calibration_settings() -> None:
    from apostate.api import Apostate

    plan = Apostate(settings=_build_settings()).plan()
    assert plan["verify_reload_calibrate"] is True
    assert plan["verify_reload_calibration_margin"] == pytest.approx(0.1)
