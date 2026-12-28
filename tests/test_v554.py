"""v5.5.4 — profiles carry provenance, the ledger reports its age, trends
align after the window moves, and a kernel study accumulates across runs.

Mechanisms under test:
1. Profile schema validation: unsupported schema, bad bounds, bad provenance.
2. Provenance round-trips; schema-1 profiles stay readable.
3. ``ledger_age``: age in days, staleness, empty ledger.
4. ``ledger_summary`` rows carry age and staleness against a fixed clock.
5. ``analysis_trend(..., align=True)`` re-keys a shifted window.
6. ``KernelStudy`` round-trip, dedupe on append, resume payload.
7. A resumed search does not re-measure the study's coordinates.
8. Promotion validates the config it merges into.
9. Configuration, plan and CLI surface.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from apostate import __version__
from apostate.analysis import analysis_trend
from apostate.cli import build_settings
from apostate.kernel_search import (
    KernelStudy,
    KernelTrial,
    append_study,
    load_study,
    refine_kernel,
)
from apostate.profiles import (
    profile_provenance,
    read_profile,
    validate_profile,
    write_profile,
)
from apostate.reverify import (
    ledger_age,
    ledger_summary,
    promote_tolerances,
    record_calibration,
    run_provenance,
)
from click.testing import CliRunner

# ---------------------------------------------------------------------------
# profile schema and provenance
# ---------------------------------------------------------------------------


def _valid_profile(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema": 2,
        "name": "rtx4090-nf4",
        "refusal": 0.08,
        "ppl": 0.2,
        "source": "promoted:adopted",
        "notes": None,
        "at": "2026-12-10T00:00:00+00:00",
    }
    payload.update(overrides)
    return payload


def test_a_valid_profile_has_no_problems() -> None:
    assert validate_profile(_valid_profile()) == []


def test_an_unsupported_schema_is_a_problem() -> None:
    problems = validate_profile(_valid_profile(schema=99))
    assert any("schema" in problem for problem in problems)


def test_a_schema_one_profile_still_reads(tmp_path: Path) -> None:
    path = tmp_path / "tolerance_profiles" / "legacy.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "schema": 1,
                "name": "legacy",
                "refusal": 0.05,
                "ppl": 0.1,
                "source": "manual",
                "notes": None,
                "at": "2026-01-01T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    payload = read_profile(tmp_path, "legacy")
    assert payload is not None
    assert payload["refusal"] == pytest.approx(0.05)
    assert profile_provenance(tmp_path, "legacy") is None


def test_out_of_range_tolerances_are_problems() -> None:
    assert any("refusal" in p for p in validate_profile(_valid_profile(refusal=1.5)))
    assert any("ppl" in p for p in validate_profile(_valid_profile(ppl=99.0)))
    assert any("refusal" in p for p in validate_profile(_valid_profile(refusal="high")))


def test_a_malformed_provenance_block_is_a_problem() -> None:
    problems = validate_profile(_valid_profile(provenance=["not", "a", "mapping"]))
    assert any("provenance" in problem for problem in problems)


def test_a_rejected_record_reads_as_absent(tmp_path: Path) -> None:
    path = tmp_path / "tolerance_profiles" / "broken.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_valid_profile(refusal=7.0)), encoding="utf-8")
    assert read_profile(tmp_path, "broken") is None


def test_provenance_round_trips(tmp_path: Path) -> None:
    provenance = {
        "run": "apostate_models/demo",
        "model": "demo/model",
        "version": __version__,
        "environment": "abc123",
        "digest": None,
    }
    write_profile(
        tmp_path,
        "with-prov",
        refusal=0.07,
        ppl=0.15,
        source="promoted:adopted",
        provenance=provenance,
    )
    payload = read_profile(tmp_path, "with-prov")
    assert payload is not None
    assert payload["schema"] == 3
    stored = profile_provenance(tmp_path, "with-prov")
    assert stored is not None
    assert stored["run"] == "apostate_models/demo"
    assert stored["version"] == "6.6.6"
    assert "digest" not in stored


def test_a_non_mapping_provenance_argument_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="provenance"):
        write_profile(
            tmp_path,
            "bad-prov",
            refusal=0.1,
            ppl=0.1,
            provenance=["nope"],  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# ledger age
# ---------------------------------------------------------------------------


def test_ledger_age_counts_days_since_the_newest_row(tmp_path: Path) -> None:
    now = datetime(2026, 12, 10, tzinfo=UTC)
    record_calibration(
        tmp_path,
        "demo::none",
        refusal_delta=0.01,
        ppl_delta=0.02,
        at=(now - timedelta(days=10)).isoformat(),
    )
    record_calibration(
        tmp_path,
        "demo::none",
        refusal_delta=0.01,
        ppl_delta=0.02,
        at=(now - timedelta(days=3)).isoformat(),
    )
    report = ledger_age(tmp_path, "demo::none", now=now)
    assert report["rows"] == 2
    assert report["age_days"] == pytest.approx(3.0, abs=1e-3)
    assert report["stale"] is False


def test_an_old_ledger_is_reported_stale(tmp_path: Path) -> None:
    now = datetime(2026, 12, 10, tzinfo=UTC)
    record_calibration(
        tmp_path,
        "demo::none",
        refusal_delta=0.01,
        ppl_delta=0.02,
        at=(now - timedelta(days=200)).isoformat(),
    )
    report = ledger_age(tmp_path, stale_after_days=90.0, now=now)
    assert report["stale"] is True
    assert report["threshold_days"] == pytest.approx(90.0)


def test_an_empty_ledger_has_no_age(tmp_path: Path) -> None:
    report = ledger_age(tmp_path)
    assert report["rows"] == 0
    assert report["age_days"] is None
    assert report["stale"] is False


def test_ledger_summary_rows_carry_age(tmp_path: Path) -> None:
    now = datetime(2026, 12, 10, tzinfo=UTC)
    record_calibration(
        tmp_path,
        "demo::none",
        refusal_delta=0.02,
        ppl_delta=0.03,
        at=(now - timedelta(days=120)).isoformat(),
    )
    summary = ledger_summary(tmp_path, stale_after_days=90.0, now=now)
    row = summary["keys"][0]
    assert row["age_days"] == pytest.approx(120.0, abs=1e-3)
    assert row["stale"] is True


# ---------------------------------------------------------------------------
# shifted trends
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


def test_a_shifted_window_is_realigned_before_comparison(tmp_path: Path) -> None:
    _write_run(tmp_path, "run_a", 4, {4: 1.0, 5: 2.0, 6: 3.0})
    _write_run(tmp_path, "run_b", 6, {6: 1.0, 7: 2.0, 8: 3.0})
    raw = analysis_trend(tmp_path)
    aligned = analysis_trend(tmp_path, align=True)
    assert raw["layer_shift"] == 2
    assert raw["aligned"] is False
    assert aligned["aligned"] is True
    # After re-keying, run_b's layer 6 sits at layer 4 and matches run_a there.
    assert aligned["drift"] == {}
    assert raw["drift"]


def test_alignment_is_a_noop_without_a_shift(tmp_path: Path) -> None:
    _write_run(tmp_path, "run_a", 4, {4: 1.0, 5: 2.0})
    _write_run(tmp_path, "run_b", 4, {4: 2.0, 5: 2.0})
    aligned = analysis_trend(tmp_path, align=True)
    assert aligned["layer_shift"] == 0
    assert aligned["aligned"] is False
    assert aligned["drift"] == {4: 1.0}


# ---------------------------------------------------------------------------
# kernel study
# ---------------------------------------------------------------------------


def test_a_study_round_trips(tmp_path: Path) -> None:
    study = KernelStudy()
    study.observe(0.6, 1.0, 0.42, run="run_a")
    study.observe(0.8, 0.9, 0.31, run="run_b")
    path = tmp_path / "kernel_study.json"
    path.write_text(json.dumps(study.to_dict()), encoding="utf-8")
    loaded = load_study(path)
    assert loaded is not None
    assert len(loaded.trials) == 2
    best = loaded.best()
    assert best is not None
    assert best.score == pytest.approx(0.31)
    assert best.peak == pytest.approx(0.8)


def test_a_malformed_study_file_reads_as_absent(tmp_path: Path) -> None:
    path = tmp_path / "kernel_study.json"
    path.write_text("{not json", encoding="utf-8")
    assert load_study(path) is None
    path.write_text(json.dumps(["a", "list"]), encoding="utf-8")
    assert load_study(path) is None


def test_append_dedupes_measured_shapes(tmp_path: Path) -> None:
    from apostate.kernel_search import KernelSearchResult

    path = tmp_path / "kernel_study.json"
    first = KernelSearchResult(
        start_peak=0.5,
        start_width=1.0,
        start_score=0.6,
        best_peak=0.6,
        best_width=0.8,
        best_score=0.4,
        evaluations=3,
        trials=(KernelTrial(0.6, 0.8, 0.4),),
    )
    append_study(path, first, run="run_a")
    second = KernelSearchResult(
        start_peak=0.5,
        start_width=1.0,
        start_score=0.6,
        best_peak=0.6,
        best_width=0.8,
        best_score=0.4,
        evaluations=2,
        trials=(KernelTrial(0.6, 0.8, 0.4), KernelTrial(0.7, 0.9, 0.35)),
    )
    study = append_study(path, second, run="run_b")
    assert len(study.trials) == 2
    assert [row["run"] for row in study.runs] == ["run_a", "run_b"]
    reloaded = load_study(path)
    assert reloaded is not None
    assert len(reloaded.trials) == 2


def test_the_resume_payload_is_the_study_incumbent(tmp_path: Path) -> None:
    study = KernelStudy()
    study.observe(0.6, 1.0, 0.42)
    study.observe(0.8, 0.9, 0.31)
    payload = study.resume_payload()
    assert payload is not None
    assert payload["best"]["peak"] == pytest.approx(0.8)
    assert payload["best"]["width"] == pytest.approx(0.9)
    assert payload["evaluations"] == 2
    assert len(payload["trials"]) == 2
    assert KernelStudy().resume_payload() is None


def test_a_resumed_search_spends_its_budget_on_new_coordinates(tmp_path: Path) -> None:
    study = KernelStudy()
    study.observe(0.6, 1.0, 0.5)
    seen: list[tuple[float, float]] = []

    def score(peak: float, width: float) -> float:
        seen.append((round(peak, 6), round(width, 6)))
        return (peak - 0.85) ** 2 + (width - 0.95) ** 2

    result = refine_kernel(
        score,
        start_peak=0.6,
        start_width=1.0,
        peak_steps=1,
        width_steps=1,
        budget=2,
        resume=study.resume_payload(),
    )
    assert (0.6, 1.0) not in seen
    # The restored count is the study's one trial; the budget buys two new
    # measurements, so the result holds exactly three evaluations.
    assert result.evaluations == 3
    assert len(seen) == 2
    assert result.best_score <= 0.5


# ---------------------------------------------------------------------------
# strict promotion
# ---------------------------------------------------------------------------


def test_promotion_refuses_an_out_of_range_existing_field(tmp_path: Path) -> None:
    run = tmp_path / "run"
    meta = run / "apostate"
    meta.mkdir(parents=True)
    (meta / "reverify.json").write_text(
        json.dumps(
            {
                "suggested": {
                    "refusal_tolerance": 0.2,
                    "ppl_tolerance": 0.3,
                }
            }
        ),
        encoding="utf-8",
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        "verification:\n  reload_tolerance: 3.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outside"):
        promote_tolerances(run, config_path=config)


def test_promotion_refuses_a_non_mapping_section(tmp_path: Path) -> None:
    run = tmp_path / "run"
    meta = run / "apostate"
    meta.mkdir(parents=True)
    (meta / "reverify.json").write_text(
        json.dumps({"suggested": {"refusal_tolerance": 0.2, "ppl_tolerance": 0.3}}),
        encoding="utf-8",
    )
    config = tmp_path / "config.yaml"
    config.write_text("verification: [1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-mapping verification"):
        promote_tolerances(run, config_path=config)


def test_run_provenance_reads_the_report(tmp_path: Path) -> None:
    meta = tmp_path / "apostate"
    meta.mkdir(parents=True)
    (meta / "apostate_report.json").write_text(
        json.dumps(
            {
                "model": "demo/model",
                "apostate_version": __version__,
                "environment": {"digest": "abc123"},
            }
        ),
        encoding="utf-8",
    )
    provenance = run_provenance(tmp_path)
    assert provenance["model"] == "demo/model"
    assert provenance["version"] == "6.6.6"
    assert provenance["environment"] == "abc123"


def test_run_provenance_tolerates_a_missing_report(tmp_path: Path) -> None:
    provenance = run_provenance(tmp_path)
    assert provenance["run"] == str(tmp_path)
    assert provenance["model"] is None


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


def test_build_settings_carries_the_554_fields() -> None:
    settings = _settings(
        verify_reload_calibration_stale_days=45.0,
        kernel_study=True,
    )
    assert settings.verification.reload_calibration_stale_days == pytest.approx(45.0)
    assert settings.ablation.kernel_study is True


def test_plan_reports_the_554_fields() -> None:
    from apostate.api import Apostate

    plan = Apostate(settings=_settings()).plan()
    assert plan["verify_reload_calibration_stale_days"] == pytest.approx(90.0)
    assert plan["kernel_study"] is False
    assert plan["kernel_study_path"] is None


def test_cli_help_lists_the_554_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--verify-calibration-stale-days",
        "--kernel-study",
        "--kernel-study-path",
        "--ledger-age",
    ):
        assert flag in result.output


def test_ledger_age_cli_reports_the_window(tmp_path: Path) -> None:
    record_calibration(
        tmp_path,
        "demo::none",
        refusal_delta=0.01,
        ppl_delta=0.02,
        at="2026-01-01T00:00:00+00:00",
    )
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        ["--ledger-age", "--output-dir", str(tmp_path), "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["age"]["rows"] == 1
    assert payload["age"]["last_at"].startswith("2026-01-01")


def test_cli_version_is_554() -> None:
    assert __version__ == "6.6.6"
