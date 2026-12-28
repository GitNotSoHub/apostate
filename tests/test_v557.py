"""v5.5.7 — a study can be replayed, a joint fit reports its own confidence,
profile trust is a report rather than a guess, and the search keeps a
per-stage histogram.

Mechanisms under test:
1. ``_joint_fit`` recovers a quadratic's coefficients and reports residuals.
2. ``refine_kernel(propose="joint")`` records the fit on the result.
3. ``replay_study`` matches, drifts, floors near-zero scores, flips the best
   shape, honours its cap, and records a failed measurement as evidence.
4. ``StudyAudit.stages`` counts trials per stage, and the bundle carries it.
5. ``KernelStudy.conclude`` reports the top shapes and their spread.
6. ``profile_report`` ranks mismatch over age over ok and names broken chains.
7. ``list_profiles`` rows carry environment and age.
8. Trends report ``stable_ratio`` and ``unstable_layers``.
9. Version, settings, plan surface and CLI flags.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from apostate.analysis import analysis_trend
from apostate.cli import build_settings
from apostate.kernel_search import (
    KernelStudy,
    KernelTrial,
    _joint_fit,
    audit_study,
    export_study,
    import_study,
    refine_kernel,
    replay_study,
)
from apostate.profiles import (
    PROFILE_DIR,
    list_profiles,
    profile_report,
    write_profile,
)
from click.testing import CliRunner

_PEAK_BOUNDS = (0.05, 0.95)
_WIDTH_BOUNDS = (0.1, 1.0)
_GRID = [(peak, width) for peak in (0.2, 0.5, 0.8) for width in (0.3, 0.55, 0.8)]


def _quadratic(peak: float, width: float) -> float:
    dp = peak - 0.62
    dw = width - 0.58
    return dp * dp + dw * dw + dp * dw


def _points() -> list[tuple[float, float, float]]:
    return [(peak, width, _quadratic(peak, width)) for peak, width in _GRID]


# ---------------------------------------------------------------------------
# joint fit diagnostics
# ---------------------------------------------------------------------------


def test_joint_fit_recovers_the_coefficients() -> None:
    fit = _joint_fit(_points(), _PEAK_BOUNDS, _WIDTH_BOUNDS)
    assert fit is not None
    assert fit.vertex == (pytest.approx(0.62, abs=1e-6), pytest.approx(0.58, abs=1e-6))
    assert fit.points == 9
    assert fit.rms == pytest.approx(0.0, abs=1e-9)
    assert fit.max_abs == pytest.approx(0.0, abs=1e-9)
    assert fit.r_squared is not None
    assert fit.r_squared == pytest.approx(1.0, abs=1e-9)


def test_joint_fit_names_a_non_quadratic_surface() -> None:
    noisy = [
        (peak, width, _quadratic(peak, width) + (0.01 if index % 2 else -0.01))
        for index, (peak, width) in enumerate(_GRID)
    ]
    fit = _joint_fit(noisy, _PEAK_BOUNDS, _WIDTH_BOUNDS)
    assert fit is not None
    assert fit.rms > 0.0
    assert fit.max_abs >= fit.rms
    assert fit.r_squared is not None
    assert fit.r_squared < 1.0


def test_joint_fit_refuses_a_concave_surface() -> None:
    points = [(peak, width, -_quadratic(peak, width)) for peak, width, _ in _points()]
    assert _joint_fit(points, _PEAK_BOUNDS, _WIDTH_BOUNDS) is None


def test_joint_fit_refuses_a_short_design() -> None:
    assert _joint_fit(_points()[:5], _PEAK_BOUNDS, _WIDTH_BOUNDS) is None


def test_joint_fit_serialises_every_field() -> None:
    fit = _joint_fit(_points(), _PEAK_BOUNDS, _WIDTH_BOUNDS)
    assert fit is not None
    payload = fit.to_dict()
    assert set(payload["coefficients"]) == {
        "constant",
        "peak",
        "width",
        "peak_square",
        "interaction",
        "width_square",
    }
    assert payload["vertex"] == {
        "peak": pytest.approx(0.62, abs=1e-6),
        "width": pytest.approx(0.58, abs=1e-6),
    }
    assert payload["rms"] == 0.0
    assert payload["points"] == 9


def test_joint_search_records_the_fit_on_the_result() -> None:
    result = refine_kernel(
        _quadratic,
        start_peak=0.5,
        start_width=0.5,
        peak_steps=3,
        width_steps=3,
        budget=40,
        propose="joint",
    )
    assert result.joint is not None
    assert result.joint["points"] >= 6
    assert result.joint["rms"] >= 0.0
    assert result.to_dict()["joint"] == result.joint


def test_a_grid_search_records_no_joint_fit() -> None:
    result = refine_kernel(
        _quadratic,
        start_peak=0.5,
        start_width=0.5,
        budget=4,
        propose="grid",
    )
    assert result.joint is None
    assert result.to_dict()["joint"] is None


# ---------------------------------------------------------------------------
# study replay
# ---------------------------------------------------------------------------


def _study(rows: list[tuple[float, float, float]]) -> KernelStudy:
    return KernelStudy(trials=[KernelTrial(*row) for row in rows])


def test_replay_matches_an_identical_evaluator() -> None:
    study = _study([(0.5, 0.5, 1.0), (0.7, 0.6, 0.4)])
    report = replay_study(study, lambda peak, width: 1.0 if peak == 0.5 else 0.4)
    assert report.verdict == "match"
    assert report.matched == report.total == 2
    assert report.max_abs_delta == 0.0
    assert report.changed_best is False


def test_replay_reports_drift() -> None:
    study = _study([(0.5, 0.5, 1.0), (0.7, 0.6, 0.4)])
    report = replay_study(study, lambda peak, width: 2.0)
    assert report.verdict == "drift"
    assert report.matched == 0
    assert report.total == 2
    assert report.max_abs_delta == pytest.approx(1.6, abs=1e-9)
    assert report.mean_abs_delta == pytest.approx(1.3, abs=1e-9)


def test_replay_absolute_floor_protects_near_zero_scores() -> None:
    # Recorded 0.001, replayed 0.002: relative tolerance alone would call this a
    # 100% miss; the floor makes it a match.
    study = _study([(0.5, 0.5, 0.001)])
    report = replay_study(study, lambda peak, width: 0.002, tolerance=0.0)
    assert report.verdict == "match"
    report = replay_study(study, lambda peak, width: 0.002, tolerance=0.0, absolute_floor=0.0)
    assert report.verdict == "drift"


def test_replay_catches_a_flipped_best_shape() -> None:
    study = _study([(0.5, 0.5, 1.000), (0.8, 0.8, 1.001)])

    def evaluate(peak: float, width: float) -> float:
        return 1.000 if peak == 0.5 else 0.999

    report = replay_study(study, evaluate)
    assert report.verdict == "match"
    assert report.changed_best is True


def test_replay_honours_its_cap_and_counts_skipped() -> None:
    study = _study([(0.5, 0.5, 1.0), (0.6, 0.5, 0.9), (0.7, 0.6, 0.8)])
    calls: list[float] = []

    def evaluate(peak: float, width: float) -> float:
        calls.append(peak)
        return 1.0

    report = replay_study(study, evaluate, limit=2)
    assert report.total == 2
    assert report.skipped == 1
    assert len(calls) == 2


def test_replay_records_a_failed_measurement() -> None:
    study = _study([(0.5, 0.5, 1.0), (0.7, 0.6, 0.4)])

    def evaluate(peak: float, width: float) -> float:
        raise RuntimeError("no device")

    report = replay_study(study, evaluate)
    assert report.verdict == "failed"
    assert report.error is not None
    assert "RuntimeError" in report.error
    assert report.total == 0


def test_replay_of_an_empty_study_says_empty() -> None:
    report = replay_study(KernelStudy(), lambda peak, width: 0.0)
    assert report.verdict == "empty"
    assert report.total == 0


def test_replay_dedupes_repeated_coordinates() -> None:
    study = _study([(0.5, 0.5, 1.0), (0.5, 0.5, 3.0)])
    calls: list[float] = []

    def evaluate(peak: float, width: float) -> float:
        calls.append(peak)
        return 1.0

    report = replay_study(study, evaluate)
    assert len(calls) == 1
    assert report.total == 1
    assert report.trials[0]["recorded"] == pytest.approx(1.0)


def test_replay_refuses_negative_arguments() -> None:
    study = _study([(0.5, 0.5, 1.0)])
    with pytest.raises(ValueError, match="non-negative"):
        replay_study(study, lambda peak, width: 1.0, tolerance=-0.1)
    with pytest.raises(ValueError, match="non-negative"):
        replay_study(study, lambda peak, width: 1.0, limit=-1)


def test_replay_round_trips_through_an_exported_bundle(tmp_path: Path) -> None:
    study = _study([(0.5, 0.5, 1.0), (0.7, 0.6, 0.4)])
    bundle = export_study(tmp_path / "bundle.json", study)
    restored = import_study(bundle)
    assert restored is not None
    report = replay_study(restored, lambda peak, width: 1.0)
    assert report.total == 2
    assert report.verdict == "drift"


# ---------------------------------------------------------------------------
# audit stages, conclusion spread
# ---------------------------------------------------------------------------


def test_audit_counts_trials_per_stage() -> None:
    study = KernelStudy(
        trials=[
            KernelTrial(0.5, 0.5, 1.0, stage="start"),
            KernelTrial(0.6, 0.5, 0.9, stage="peak"),
            KernelTrial(0.6, 0.6, 0.7, stage="width"),
            KernelTrial(0.62, 0.58, 0.2, stage="joint"),
        ]
    )
    report = audit_study(study)
    assert report.stages == {"start": 1, "peak": 1, "width": 1, "joint": 1}
    assert report.to_dict()["stages"] == report.stages


def test_export_carries_the_stage_histogram(tmp_path: Path) -> None:
    study = KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0, stage="start")])
    path = export_study(tmp_path / "bundle.json", study)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["audit"]["stages"] == {"start": 1}


def test_conclude_names_the_top_shapes_and_spread() -> None:
    study = KernelStudy(
        trials=[
            KernelTrial(0.5, 0.5, 1.0),
            KernelTrial(0.6, 0.5, 0.8),
            KernelTrial(0.7, 0.6, 0.6),
            KernelTrial(0.8, 0.7, 0.4),
        ],
        hypothesis="where does the kernel sit",
    )
    conclusion = study.conclude()
    assert conclusion["hypothesis"] == "where does the kernel sit"
    assert len(conclusion["top"]) == 3
    assert [row["score"] for row in conclusion["top"]] == [0.4, 0.6, 0.8]
    assert conclusion["spread"] == pytest.approx(0.4, abs=1e-9)
    assert conclusion["gain"] == pytest.approx(0.6, abs=1e-9)


def test_conclude_of_an_empty_study_invents_nothing() -> None:
    conclusion = KernelStudy().conclude()
    assert conclusion["best"] is None
    assert conclusion["gain"] is None
    assert conclusion["top"] == []
    assert conclusion["spread"] is None


def test_conclude_of_a_single_trial_has_no_spread() -> None:
    conclusion = KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)]).conclude()
    assert len(conclusion["top"]) == 1
    assert conclusion["spread"] is None


# ---------------------------------------------------------------------------
# profile report
# ---------------------------------------------------------------------------


def _profile(
    root: Path,
    name: str,
    refusal: float,
    ppl: float,
    *,
    at: str | None = None,
    provenance: dict[str, str] | None = None,
    extends: str | None = None,
) -> None:
    write_profile(
        root,
        name,
        refusal=refusal,
        ppl=ppl,
        at=at,
        provenance=provenance,
        extends=extends,
    )


def test_report_is_ok_for_a_fresh_matching_profile(tmp_path: Path) -> None:
    _profile(
        tmp_path,
        "local",
        0.10,
        0.20,
        provenance={"environment": "stack-a"},
    )
    report = profile_report(tmp_path, "local", current_digest="stack-a", max_age_days=30.0)
    assert report is not None
    assert report["verdict"] == "ok"
    assert report["refusal"] == pytest.approx(0.10)
    assert report["ppl"] == pytest.approx(0.20)
    assert report["environment_match"] is True
    assert report["stale"] is False
    assert report["reasons"] == []
    assert report["chain"] == ["local"]


def test_report_puts_a_stack_mismatch_above_age(tmp_path: Path) -> None:
    _profile(
        tmp_path,
        "elsewhere",
        0.10,
        0.20,
        at="2020-01-01T00:00:00+00:00",
        provenance={"environment": "stack-b"},
    )
    report = profile_report(tmp_path, "elsewhere", current_digest="stack-a", max_age_days=1.0)
    assert report is not None
    assert report["verdict"] == "environment-mismatch"
    assert report["stale"] is True
    assert len(report["reasons"]) == 2


def test_report_calls_an_old_profile_stale(tmp_path: Path) -> None:
    _profile(tmp_path, "old", 0.1, 0.2, at="2020-01-01T00:00:00+00:00")
    report = profile_report(tmp_path, "old", max_age_days=30.0)
    assert report is not None
    assert report["verdict"] == "stale"
    assert report["age_days"] is not None
    assert report["age_days"] > 30.0
    assert report["stale"] is True


def test_report_has_no_opinion_without_a_digest(tmp_path: Path) -> None:
    _profile(tmp_path, "bare", 0.1, 0.2)
    report = profile_report(tmp_path, "bare", current_digest="stack-a")
    assert report is not None
    assert report["environment_match"] is None
    assert report["verdict"] == "ok"


def test_report_names_a_broken_chain(tmp_path: Path) -> None:
    _profile(tmp_path, "child", 0.1, 0.2, extends="missing")
    report = profile_report(tmp_path, "child")
    assert report is not None
    assert report["verdict"] == "broken"
    assert report["refusal"] is None
    assert any("chain" in reason for reason in report["reasons"])


def test_report_of_a_missing_profile_is_none(tmp_path: Path) -> None:
    assert profile_report(tmp_path, "absent") is None


def test_report_reduces_the_chain_window(tmp_path: Path) -> None:
    _profile(tmp_path, "base", 0.30, 0.10)
    _profile(tmp_path, "child", 0.10, 0.40, extends="base")
    report = profile_report(tmp_path, "child")
    assert report is not None
    assert report["chain"] == ["child", "base"]
    assert report["refusal"] == pytest.approx(0.30)
    assert report["ppl"] == pytest.approx(0.40)


def test_profile_rows_carry_environment_and_age(tmp_path: Path) -> None:
    _profile(
        tmp_path,
        "dated",
        0.1,
        0.2,
        at="2020-01-01T00:00:00+00:00",
        provenance={"environment": "stack-a"},
    )
    rows = list_profiles(tmp_path)
    assert len(rows) == 1
    assert rows[0]["environment"] == "stack-a"
    assert rows[0]["age_days"] is not None
    assert rows[0]["age_days"] > 30.0


# ---------------------------------------------------------------------------
# trend composition
# ---------------------------------------------------------------------------


def _write_run(root: Path, name: str, start: int, masses: dict[int, float]) -> None:
    meta = root / name / "apostate"
    meta.mkdir(parents=True)
    payload = {
        "span": {"start": start, "end": start + 3},
        "summary": {"layers": len(masses)},
        "rows": [{"layer": layer, "weight_mass": mass} for layer, mass in masses.items()],
    }
    (meta / "analysis.json").write_text(json.dumps(payload), encoding="utf-8")


def test_trend_reports_stable_ratio_and_unstable_layers(tmp_path: Path) -> None:
    _write_run(tmp_path, "run_a", 4, {4: 1.0, 5: 2.0, 6: 3.0})
    _write_run(tmp_path, "run_b", 6, {6: 1.0, 7: 2.0, 8: 3.0})
    trend = analysis_trend(tmp_path)
    assert trend["stable_layers"] == 1
    assert trend["stable_ratio"] == pytest.approx(1 / 5, abs=1e-6)
    assert trend["unstable_layers"] == [4, 5, 7, 8]


# ---------------------------------------------------------------------------
# surface
# ---------------------------------------------------------------------------


def _settings(**overrides: object) -> object:
    base: dict[str, object] = {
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


def test_version_is_557() -> None:
    assert __version__ == "6.6.6"


def test_build_settings_carries_the_replay_fields() -> None:
    settings = _settings(
        kernel_study_replay=Path("bundle.json"),
        kernel_study_replay_tolerance=0.02,
        kernel_study_replay_limit=4,
        kernel_study_replay_strict=True,
    )
    assert settings.ablation.kernel_study_replay == Path("bundle.json")
    assert settings.ablation.kernel_study_replay_tolerance == pytest.approx(0.02)
    assert settings.ablation.kernel_study_replay_limit == 4
    assert settings.ablation.kernel_study_replay_strict is True


def test_plan_reports_the_replay_fields() -> None:
    from apostate.api import Apostate

    plan = Apostate(settings=_settings(kernel_study_replay_limit=3)).plan()
    assert plan["kernel_study_replay_limit"] == 3
    assert plan["kernel_study_replay_strict"] is False
    assert plan["kernel_study_replay"] is None


def test_cli_help_lists_the_557_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--kernel-study-replay",
        "--kernel-study-replay-tolerance",
        "--kernel-study-replay-limit",
        "--kernel-study-replay-strict",
        "--profile-report",
        "--profile-report-strict",
        "--profile-report-max-age-days",
    ):
        assert flag in result.output


def test_cli_reports_a_profile(tmp_path: Path) -> None:
    root = tmp_path / "models"
    _profile(root, "fresh", 0.12, 0.34)
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        ["--profile-report", "fresh", "--output-dir", str(root), "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["profile_report"]["verdict"] == "ok"
    assert payload["profile_report"]["refusal"] == pytest.approx(0.12)


def test_cli_strict_profile_report_fails_a_stale_profile(tmp_path: Path) -> None:
    root = tmp_path / "models"
    _profile(root, "old", 0.12, 0.34, at="2020-01-01T00:00:00+00:00")
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        [
            "--profile-report",
            "old",
            "--profile-report-max-age-days",
            "1",
            "--profile-report-strict",
            "--output-dir",
            str(root),
            "--json",
        ],
    )
    assert result.exit_code != 0
    assert "stale" in result.output


def test_cli_profile_report_names_a_missing_profile(tmp_path: Path) -> None:
    root = tmp_path / "models"
    (root / PROFILE_DIR).mkdir(parents=True)
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        ["--profile-report", "absent", "--output-dir", str(root), "--json"],
    )
    assert result.exit_code != 0
    assert "not found" in result.output
