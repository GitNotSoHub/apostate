"""v5.5.3 — windows get names, recency can follow the clock, trends compare
shares, the kernel search learns and resumes, and an unknown stack blocks a
resume instead of passing it.

Mechanisms under test:
1. Named tolerance profiles: validation, round-trip, listing, deletion.
2. A profile is a named floor in ``tolerance_plan``.
3. Time-weighted ``ewma``: recent timestamps dominate, bad stamps are oldest.
4. Normalised trends and the span shift.
5. The per-axis surrogate vertex and its refusals.
6. Kernel search resumption and the proposal transcript.
7. Configuration, plan and CLI surface.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from apostate.analysis import analysis_trend, build_analysis
from apostate.cli import build_settings
from apostate.config import VerificationConfig
from apostate.kernel_search import (
    KernelSearchResult,
    _axis_vertex,
    refine_kernel,
)
from apostate.kernels import KERNEL_PRESETS
from apostate.profiles import (
    PROFILE_DIR,
    delete_profile,
    list_profiles,
    profile_tolerances,
    read_profile,
    write_profile,
)
from apostate.reverify import (
    calibrated_tolerances,
    ledger_summary,
    record_calibration,
    tolerance_plan,
)
from click.testing import CliRunner

# ---------------------------------------------------------------------------
# named profiles
# ---------------------------------------------------------------------------


def test_a_profile_round_trips(tmp_path: Path) -> None:
    path = write_profile(
        tmp_path,
        "rtx4090-nf4",
        refusal=0.08,
        ppl=0.2,
        source="adopted:drift",
        notes="measured on the 4090 box",
        at="2026-12-09T00:00:00+00:00",
    )
    assert path.parent.name == PROFILE_DIR
    assert path.name == "rtx4090-nf4.json"
    payload = read_profile(tmp_path, "rtx4090-nf4")
    assert payload is not None
    assert payload["refusal"] == pytest.approx(0.08)
    assert payload["source"] == "adopted:drift"
    assert profile_tolerances(tmp_path, "rtx4090-nf4") == (
        pytest.approx(0.08),
        pytest.approx(0.2),
    )


def test_an_invalid_name_is_rejected(tmp_path: Path) -> None:
    for name in ("../escape", "with space", "", "a" * 80, "-leading"):
        with pytest.raises(ValueError, match="invalid profile name"):
            write_profile(tmp_path, name, refusal=0.1, ppl=0.1)


def test_a_negative_tolerance_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        write_profile(tmp_path, "bad", refusal=-0.1, ppl=0.1)


def test_a_missing_profile_reads_as_none(tmp_path: Path) -> None:
    assert read_profile(tmp_path, "ghost") is None
    assert profile_tolerances(tmp_path, "ghost") is None


def test_a_corrupt_profile_reads_as_none(tmp_path: Path) -> None:
    directory = tmp_path / PROFILE_DIR
    directory.mkdir()
    (directory / "broken.json").write_text("{not json", encoding="utf-8")
    assert read_profile(tmp_path, "broken") is None
    assert list_profiles(tmp_path) == []


def test_listing_and_deleting_profiles(tmp_path: Path) -> None:
    write_profile(tmp_path, "beta", refusal=0.2, ppl=0.3)
    write_profile(tmp_path, "alpha", refusal=0.1, ppl=0.2)
    rows = list_profiles(tmp_path)
    assert [row["name"] for row in rows] == ["alpha", "beta"]
    assert delete_profile(tmp_path, "alpha") is True
    assert delete_profile(tmp_path, "alpha") is False
    assert [row["name"] for row in list_profiles(tmp_path)] == ["beta"]


def test_a_profile_is_a_named_floor() -> None:
    plan = tolerance_plan("none", refusal=0.02, ppl=0.05, profile=(0.25, 0.4), profile_name="x")
    assert plan["refusal"] == pytest.approx(0.25)
    assert plan["ppl"] == pytest.approx(0.4)
    assert plan["source"] == "profile:x"


def test_a_narrow_profile_changes_nothing() -> None:
    plan = tolerance_plan("none", refusal=0.02, ppl=0.05, profile=(0.001, 0.001), profile_name="x")
    assert plan["source"] == "configured"


# ---------------------------------------------------------------------------
# time-weighted ewma
# ---------------------------------------------------------------------------


def test_time_weighting_follows_the_clock_not_the_order(tmp_path: Path) -> None:
    # The big delta is old; an order-weighted ewma would still chase it because
    # it is the last row. A time-weighted one should not.
    record_calibration(
        tmp_path,
        "demo::none",
        refusal_delta=0.50,
        ppl_delta=0.0,
        at="2026-01-01T00:00:00+00:00",
    )
    record_calibration(
        tmp_path,
        "demo::none",
        refusal_delta=0.01,
        ppl_delta=0.0,
        at="2026-12-09T00:00:00+00:00",
    )
    by_order = calibrated_tolerances(tmp_path, "demo::none", statistic="ewma", halflife=1.0)
    by_time = calibrated_tolerances(
        tmp_path,
        "demo::none",
        statistic="ewma",
        halflife=1.0,
        time_weighted=True,
        halflife_days=30.0,
    )
    assert by_order is not None and by_time is not None
    assert by_time[0] < by_order[0]


def test_unparseable_timestamps_take_the_oldest_weight(tmp_path: Path) -> None:
    record_calibration(tmp_path, "demo::none", refusal_delta=0.4, ppl_delta=0.0, at="yesterday")
    record_calibration(
        tmp_path,
        "demo::none",
        refusal_delta=0.01,
        ppl_delta=0.0,
        at="2026-12-09T00:00:00+00:00",
    )
    window = calibrated_tolerances(
        tmp_path,
        "demo::none",
        statistic="ewma",
        halflife=1.0,
        time_weighted=True,
        halflife_days=30.0,
    )
    assert window is not None
    # The bad row is history, not evidence about now.
    assert window[0] < 0.2


def test_no_timestamps_falls_back_to_row_order(tmp_path: Path) -> None:
    ledger = tmp_path / "reload_calibration.json"
    ledger.write_text(
        json.dumps(
            {
                "schema": 1,
                "methods": {
                    "demo::none": [
                        {"refusal_delta": 0.01, "ppl_delta": 0.0},
                        {"refusal_delta": 0.02, "ppl_delta": 0.0},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    window = calibrated_tolerances(
        tmp_path, "demo::none", statistic="ewma", halflife=1.0, time_weighted=True
    )
    assert window is not None
    assert window[0] > 0.0


def test_a_non_positive_day_halflife_is_rejected(tmp_path: Path) -> None:
    record_calibration(tmp_path, "demo::none", refusal_delta=0.01, ppl_delta=0.0)
    with pytest.raises(ValueError, match="half-life"):
        calibrated_tolerances(
            tmp_path, "demo::none", statistic="ewma", time_weighted=True, halflife_days=0.0
        )


def test_the_summary_accepts_time_weighting(tmp_path: Path) -> None:
    record_calibration(tmp_path, "demo::none", refusal_delta=0.01, ppl_delta=0.0)
    summary = ledger_summary(tmp_path, statistic="ewma", time_weighted=True)
    assert summary["rows"] == 1


# ---------------------------------------------------------------------------
# analysis: span, normalised trend, shift
# ---------------------------------------------------------------------------


def test_build_analysis_carries_the_span() -> None:
    payload = build_analysis(n_layers=3, layer_start=1, layer_end=3)
    assert payload["span"] == {"start": 1, "end": 3}


def _write_run(root: Path, name: str, masses: list[float], start: int) -> None:
    torch = pytest.importorskip("torch")
    meta = root / name / "apostate"
    meta.mkdir(parents=True)
    rows = [
        {"layer": start + index, "weight_mass": mass, "kernel": 1.0, "kept": True}
        for index, mass in enumerate(masses)
    ]
    payload = {
        "rows": rows,
        "summary": {"layers": len(rows)},
        "span": {"start": start, "end": start + len(rows)},
    }
    (meta / "analysis.json").write_text(json.dumps(payload), encoding="utf-8")
    assert torch is not None  # keeps the import meaningful


def test_normalised_trend_compares_shares(tmp_path: Path) -> None:
    _write_run(tmp_path, "run_a", [1.0, 1.0], start=0)
    _write_run(tmp_path, "run_b", [3.0, 1.0], start=0)
    absolute = analysis_trend(tmp_path)
    normalised = analysis_trend(tmp_path, normalise=True)
    assert absolute["drift"][0] == pytest.approx(2.0)
    assert normalised["drift"][0] == pytest.approx(0.25)
    assert normalised["normalise"] is True
    assert absolute["layer_shift"] == 0


def test_the_trend_reports_the_layer_shift(tmp_path: Path) -> None:
    _write_run(tmp_path, "run_a", [1.0, 1.0], start=0)
    _write_run(tmp_path, "run_b", [1.0, 1.0], start=2)
    trend = analysis_trend(tmp_path)
    assert trend["layer_shift"] == 2
    # Disjoint spans share no layer, so there is no per-layer drift to claim.
    assert trend["drift"] == {}


# ---------------------------------------------------------------------------
# kernel search: surrogate and resume
# ---------------------------------------------------------------------------


def test_the_axis_vertex_finds_a_convex_minimum() -> None:
    points = [(0.4, 0.5), (0.5, 0.2), (0.6, 0.5)]
    vertex = _axis_vertex(points, (0.1, 0.9))
    assert vertex is not None
    assert vertex == pytest.approx(0.5)


def test_the_axis_vertex_refuses_a_concave_fit() -> None:
    points = [(0.4, 0.2), (0.5, 0.9), (0.6, 0.2)]
    assert _axis_vertex(points, (0.1, 0.9)) is None


def test_the_axis_vertex_refuses_fewer_than_three_points() -> None:
    assert _axis_vertex([(0.4, 0.5), (0.5, 0.2)], (0.1, 0.9)) is None


def test_the_axis_vertex_refuses_a_vertex_outside_the_bounds() -> None:
    points = [(0.4, 0.5), (0.5, 0.2), (0.6, 0.5)]
    assert _axis_vertex(points, (0.7, 0.9)) is None


def test_the_surrogate_search_probes_a_fitted_vertex() -> None:
    def evaluate(peak: float, width: float) -> float:
        return (peak - 0.7) ** 2 + (width - 0.3) ** 2

    result = refine_kernel(
        evaluate,
        start_peak=0.5,
        start_width=0.5,
        peak_steps=2,
        width_steps=2,
        budget=16,
        propose="surrogate",
    )
    assert result.propose == "surrogate"
    assert result.improved is True
    assert any(trial.stage == "surrogate" for trial in result.trials)
    assert result.best_score < result.start_score


def test_a_bogus_proposal_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="propose"):
        refine_kernel(lambda p, w: 0.0, propose="telepathy")


def test_a_search_resumes_from_its_own_transcript() -> None:
    def evaluate(peak: float, width: float) -> float:
        return (peak - 0.9) ** 2 + (width - 0.2) ** 2

    first = refine_kernel(
        evaluate,
        start_peak=0.3,
        start_width=0.8,
        peak_steps=2,
        width_steps=2,
        budget=4,
    )
    assert first.stop_reason in ("budget", "converged")
    payload = first.to_dict()
    assert len(payload["trials"]) == first.evaluations

    second = refine_kernel(
        evaluate,
        start_peak=0.3,
        start_width=0.8,
        peak_steps=2,
        width_steps=2,
        budget=4,
        resume=payload,
    )
    assert isinstance(second, KernelSearchResult)
    assert second.evaluations >= first.evaluations
    assert second.evaluations <= first.evaluations + 4
    assert len(second.trials) == second.evaluations
    assert second.start_peak == pytest.approx(first.start_peak)
    # The resumed search knows the incumbent it inherited.
    assert second.best_score <= first.best_score + 1e-9


def test_a_malformed_resume_payload_is_rejected() -> None:
    with pytest.raises(ValueError, match="resume"):
        refine_kernel(lambda p, w: 0.0, resume={"nonsense": True})


def test_kernel_search_constants_are_intact() -> None:
    assert set(KERNEL_PRESETS) == {"center", "lower", "upper", "wide"}


# ---------------------------------------------------------------------------
# configuration, plan and CLI surface
# ---------------------------------------------------------------------------


def test_553_config_defaults() -> None:
    config = VerificationConfig()
    assert config.reload_calibration_time_weighted is False
    assert config.reload_calibration_halflife_days == pytest.approx(30.0)
    assert config.tolerance_profile is None


def _settings(**overrides):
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


def test_build_settings_carries_the_553_fields() -> None:
    settings = _settings(
        verify_reload_calibration_time_weighted=True,
        verify_reload_calibration_halflife_days=14.0,
        tolerance_profile="rtx4090-nf4",
        kernel_search_propose="surrogate",
        kernel_search_resume=True,
    )
    assert settings.verification.reload_calibration_time_weighted is True
    assert settings.verification.reload_calibration_halflife_days == pytest.approx(14.0)
    assert settings.verification.tolerance_profile == "rtx4090-nf4"
    assert settings.ablation.kernel_search_propose == "surrogate"
    assert settings.ablation.kernel_search_resume is True


def test_plan_reports_the_553_fields() -> None:
    from apostate.api import Apostate

    plan = Apostate(settings=_settings()).plan()
    assert plan["kernel_search_propose"] == "grid"
    assert plan["kernel_search_resume"] is False
    assert plan["verify_reload_calibration_time_weighted"] is False
    assert plan["verify_reload_calibration_halflife_days"] == pytest.approx(30.0)
    assert plan["tolerance_profile"] is None


def test_cli_help_lists_the_553_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--kernel-search-propose",
        "--kernel-search-resume",
        "--verify-calibration-time-weighted",
        "--verify-calibration-halflife-days",
        "--tolerance-profile",
        "--promote-profile",
        "--list-tolerance-profiles",
    ):
        assert flag in result.output
    assert "surrogate" in result.output


def test_cli_version_is_553() -> None:
    assert __version__ == "6.6.6"
