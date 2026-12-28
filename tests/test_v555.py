"""v5.5.5 — windows come from their own stack, one clock drives weighting and
age, profiles inherit, every trend run is aligned, promotion rejects unknown
keys, and a kernel study travels as a bundle.

Mechanisms under test:
1. ``extends`` round-trips, refuses self-inheritance and invalid base names.
2. ``profile_chain`` resolves leaf-first, and returns ``None`` on a cycle, a
   missing base, an invalid record or a depth past the limit.
3. ``profile_tolerances`` reduces a chain with ``max``: every entry is a floor.
4. ``_time_weights`` reads the wall clock, not the newest row.
5. Environment-matched windows filter before reducing and report
   ``matched_rows``; no match means ``None``, never a foreign window.
6. One clock: age and weighting agree when given the same ``now``.
7. ``analysis_trend(..., align=True)`` aligns every run and reports
   ``shifts`` and ``pairwise``.
8. Study hypothesis, conclusion gain, export/import bundle, merge precedence.
9. Promotion rejects unknown verification keys and accepts a known section.
10. Configuration, plan and CLI surface.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from apostate import __version__
from apostate.analysis import analysis_trend
from apostate.cli import build_settings
from apostate.kernel_search import (
    KernelSearchResult,
    KernelStudy,
    KernelTrial,
    append_study,
    export_study,
    import_study,
    load_study,
    merge_studies,
)
from apostate.profiles import (
    PROFILE_DIR,
    list_profiles,
    profile_chain,
    profile_tolerances,
    read_profile,
    validate_profile,
    write_profile,
)
from apostate.reverify import (
    calibrated_tolerances,
    ledger_age,
    ledger_summary,
    promote_tolerances,
    record_calibration,
)
from click.testing import CliRunner

# ---------------------------------------------------------------------------
# profile inheritance
# ---------------------------------------------------------------------------


def _profile(
    root: Path,
    name: str,
    refusal: float,
    ppl: float,
    *,
    extends: str | None = None,
    provenance: dict[str, object] | None = None,
) -> None:
    write_profile(
        root,
        name,
        refusal=refusal,
        ppl=ppl,
        source="hand",
        extends=extends,
        provenance=provenance,
    )


def test_extends_round_trips_and_listing_reports_it(tmp_path: Path) -> None:
    _profile(tmp_path, "rtx4090-nf4", 0.10, 0.40, provenance={"model": "demo"})
    _profile(tmp_path, "rtx4090-nf4-v2", 0.06, 0.60, extends="rtx4090-nf4")
    payload = read_profile(tmp_path, "rtx4090-nf4-v2")
    assert payload is not None
    assert payload["schema"] == 3
    assert payload["extends"] == "rtx4090-nf4"
    rows = {row["name"]: row for row in list_profiles(tmp_path)}
    assert rows["rtx4090-nf4-v2"]["extends"] == "rtx4090-nf4"
    assert rows["rtx4090-nf4"]["extends"] is None
    assert rows["rtx4090-nf4"]["has_provenance"] is True
    assert rows["rtx4090-nf4-v2"]["has_provenance"] is False


def test_a_profile_cannot_extend_itself(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="extend itself"):
        _profile(tmp_path, "solo", 0.1, 0.2, extends="solo")


def test_an_invalid_base_name_is_refused_on_write(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="invalid profile name"):
        _profile(tmp_path, "child", 0.1, 0.2, extends="not a name!")


def test_validate_profile_flags_a_non_string_base() -> None:
    payload = {
        "schema": 3,
        "name": "child",
        "refusal": 0.1,
        "ppl": 0.2,
        "source": "hand",
        "extends": 7,
    }
    problems = validate_profile(payload)
    assert any("invalid profile base" in problem for problem in problems)


def test_schema_three_without_extends_validates_clean() -> None:
    payload = {
        "schema": 3,
        "name": "plain",
        "refusal": 0.1,
        "ppl": 0.2,
        "source": "hand",
        "extends": None,
    }
    assert validate_profile(payload) == []


def test_a_future_schema_is_unreadable(tmp_path: Path) -> None:
    directory = tmp_path / PROFILE_DIR
    directory.mkdir(parents=True)
    (directory / "future.json").write_text(
        json.dumps({"schema": 4, "name": "future", "refusal": 0.1, "ppl": 0.2}),
        encoding="utf-8",
    )
    assert read_profile(tmp_path, "future") is None


def test_a_schema_two_profile_stays_readable(tmp_path: Path) -> None:
    directory = tmp_path / PROFILE_DIR
    directory.mkdir(parents=True)
    (directory / "old.json").write_text(
        json.dumps(
            {
                "schema": 2,
                "name": "old",
                "refusal": 0.08,
                "ppl": 0.3,
                "source": "promoted:adopted",
            }
        ),
        encoding="utf-8",
    )
    payload = read_profile(tmp_path, "old")
    assert payload is not None
    assert payload.get("extends") is None
    assert profile_tolerances(tmp_path, "old") == (0.08, 0.3)


# ---------------------------------------------------------------------------
# chain resolution
# ---------------------------------------------------------------------------


def test_chain_resolves_leaf_first(tmp_path: Path) -> None:
    _profile(tmp_path, "base", 0.10, 0.40)
    _profile(tmp_path, "mid", 0.08, 0.50, extends="base")
    _profile(tmp_path, "leaf", 0.05, 0.60, extends="mid")
    assert profile_chain(tmp_path, "leaf") == ["leaf", "mid", "base"]


def test_chain_returns_none_on_a_cycle(tmp_path: Path) -> None:
    _profile(tmp_path, "a", 0.1, 0.2, extends="b")
    _profile(tmp_path, "b", 0.1, 0.2, extends="a")
    assert profile_chain(tmp_path, "a") is None
    assert profile_tolerances(tmp_path, "a") is None


def test_chain_returns_none_on_a_missing_base(tmp_path: Path) -> None:
    _profile(tmp_path, "orphan", 0.1, 0.2, extends="ghost")
    assert profile_chain(tmp_path, "orphan") is None


def test_chain_returns_none_past_the_depth_limit(tmp_path: Path) -> None:
    _profile(tmp_path, "p1", 0.1, 0.2)
    for index in range(2, 10):
        _profile(tmp_path, f"p{index}", 0.1, 0.2, extends=f"p{index - 1}")
    # Nine entries in the chain is one past the limit of eight.
    assert profile_chain(tmp_path, "p9") is None
    assert profile_chain(tmp_path, "p8") is not None


def test_inheritance_is_a_floor_not_a_ceiling(tmp_path: Path) -> None:
    # The child narrows one axis and widens the other. The base's wider refusal
    # survives; the child's wider ppl survives.
    _profile(tmp_path, "base", 0.10, 0.40)
    _profile(tmp_path, "child", 0.05, 0.60, extends="base")
    assert profile_tolerances(tmp_path, "child") == (0.10, 0.60)


def test_a_retuned_base_widens_its_children(tmp_path: Path) -> None:
    _profile(tmp_path, "base", 0.10, 0.40)
    _profile(tmp_path, "child", 0.05, 0.30, extends="base")
    assert profile_tolerances(tmp_path, "child") == (0.10, 0.40)
    _profile(tmp_path, "base", 0.20, 0.40)
    assert profile_tolerances(tmp_path, "child") == (0.20, 0.40)


# ---------------------------------------------------------------------------
# one clock; environment-matched windows
# ---------------------------------------------------------------------------


def test_weighting_reads_the_wall_clock_not_the_newest_row(tmp_path: Path) -> None:
    # The big delta is the older row. Order weighting would still chase the
    # last row even if it were ancient; the clock buries it instead.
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
        at="2026-12-01T00:00:00+00:00",
    )
    now = datetime(2026, 12, 10, tzinfo=UTC)
    by_order = calibrated_tolerances(
        tmp_path, "demo::none", margin=0.0, statistic="ewma", halflife=1.0
    )
    by_clock = calibrated_tolerances(
        tmp_path,
        "demo::none",
        margin=0.0,
        statistic="ewma",
        halflife=1.0,
        time_weighted=True,
        halflife_days=1.0,
        now=now,
    )
    assert by_order is not None
    assert by_clock is not None
    # Order weighting still returns the old delta because it is the last row;
    # the clock weights it at 2**-343 and the fresh row at 2**-9.
    assert by_order[0] > 0.1
    assert by_clock[0] == pytest.approx(0.01, abs=1e-4)


def test_age_and_weighting_share_one_clock(tmp_path: Path) -> None:
    record_calibration(
        tmp_path,
        "demo::none",
        refusal_delta=0.10,
        ppl_delta=0.02,
        at="2026-01-01T00:00:00+00:00",
    )
    now = datetime(2026, 4, 1, tzinfo=UTC)
    age = ledger_age(tmp_path, now=now)
    summary = ledger_summary(tmp_path, now=now)
    assert age["age_days"] == pytest.approx(90.0, abs=1e-3)
    assert summary["keys"][0]["age_days"] == age["age_days"]
    assert summary["keys"][0]["stale"] is False


def test_environment_matching_filters_to_the_current_stack(tmp_path: Path) -> None:
    record_calibration(
        tmp_path, "demo::none", refusal_delta=0.10, ppl_delta=0.01, environment="aaa"
    )
    record_calibration(
        tmp_path, "demo::none", refusal_delta=0.50, ppl_delta=0.05, environment="bbb"
    )
    record_calibration(
        tmp_path, "demo::none", refusal_delta=0.20, ppl_delta=0.02, environment="aaa"
    )
    matched = calibrated_tolerances(
        tmp_path,
        "demo::none",
        margin=0.0,
        environment="aaa",
        match_environment=True,
    )
    mixed = calibrated_tolerances(tmp_path, "demo::none", margin=0.0)
    assert matched == (0.20, 0.02)
    assert mixed == (0.50, 0.05)


def test_a_stack_with_no_rows_yields_no_window(tmp_path: Path) -> None:
    record_calibration(
        tmp_path, "demo::none", refusal_delta=0.10, ppl_delta=0.01, environment="aaa"
    )
    assert (
        calibrated_tolerances(
            tmp_path,
            "demo::none",
            environment="ccc",
            match_environment=True,
        )
        is None
    )
    summary = ledger_summary(tmp_path, environment="ccc", match_environment=True)
    row = summary["keys"][0]
    assert row["rows"] == 1
    assert row["matched_rows"] == 0
    assert row["last_at"] is None
    assert summary["matched_rows"] == 0


def test_summary_counts_matched_rows_beside_total(tmp_path: Path) -> None:
    record_calibration(
        tmp_path, "demo::none", refusal_delta=0.10, ppl_delta=0.01, environment="aaa"
    )
    record_calibration(
        tmp_path, "demo::none", refusal_delta=0.20, ppl_delta=0.02, environment="bbb"
    )
    summary = ledger_summary(tmp_path, environment="aaa", match_environment=True)
    assert summary["keys"][0]["rows"] == 2
    assert summary["keys"][0]["matched_rows"] == 1
    assert summary["rows"] == 2
    assert summary["matched_rows"] == 1


# ---------------------------------------------------------------------------
# pairwise trend alignment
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


def test_every_run_is_aligned_against_the_first(tmp_path: Path) -> None:
    _write_run(tmp_path, "run_a", 4, {4: 1.0, 5: 2.0, 6: 3.0})
    _write_run(tmp_path, "run_b", 6, {6: 1.0, 7: 2.0, 8: 3.0})
    _write_run(tmp_path, "run_c", 8, {8: 1.0, 9: 2.0, 10: 3.0})
    raw = analysis_trend(tmp_path)
    aligned = analysis_trend(tmp_path, align=True)
    assert raw["shifts"] == [0, 2, 4]
    assert raw["layer_shift"] == 4
    assert raw["aligned"] is False
    assert aligned["aligned"] is True
    assert aligned["drift"] == {}
    assert all(entry["drift"] == {} for entry in aligned["pairwise"])


def test_pairwise_carries_each_runs_own_shift(tmp_path: Path) -> None:
    _write_run(tmp_path, "run_a", 4, {4: 1.0, 5: 2.0})
    _write_run(tmp_path, "run_b", 6, {6: 1.0, 7: 2.0})
    _write_run(tmp_path, "run_c", 8, {8: 1.0, 9: 2.0})
    trend = analysis_trend(tmp_path, align=True)
    shifts = [entry["shift"] for entry in trend["pairwise"]]
    assert shifts == [2, 4]
    assert [entry["max_abs_drift"] for entry in trend["pairwise"]] == [0.0, 0.0]


def test_pairwise_is_evidence_before_alignment_too(tmp_path: Path) -> None:
    # The windows overlap on layer 6 only: mass 3.0 against 1.0 there, so the
    # unaligned pairwise drift is -2.0 even though the shapes are identical.
    _write_run(tmp_path, "run_a", 4, {4: 1.0, 5: 2.0, 6: 3.0})
    _write_run(tmp_path, "run_b", 6, {6: 1.0, 7: 2.0, 8: 3.0})
    raw = analysis_trend(tmp_path)
    entry = raw["pairwise"][0]
    assert entry["shift"] == 2
    assert entry["max_abs_drift"] == pytest.approx(2.0, abs=1e-6)
    assert "run_b" in str(entry["run"])


# ---------------------------------------------------------------------------
# portable kernel study
# ---------------------------------------------------------------------------


def _result(*trials: KernelTrial, evaluations: int = 0) -> KernelSearchResult:
    best = min(trials, key=lambda trial: trial.score) if trials else None
    return KernelSearchResult(
        start_peak=trials[0].peak if trials else 0.5,
        start_width=trials[0].width if trials else 1.0,
        start_score=trials[0].score if trials else 1.0,
        best_peak=best.peak if best is not None else 0.5,
        best_width=best.width if best is not None else 1.0,
        best_score=best.score if best is not None else 1.0,
        trials=trials,
        evaluations=evaluations or len(trials),
    )


def test_study_hypothesis_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "kernel_study.json"
    append_study(
        path,
        _result(KernelTrial(0.5, 1.0, 1.0), KernelTrial(0.8, 1.0, 0.4)),
        run="demo",
        hypothesis="the peak sits above the midpoint",
    )
    study = load_study(path)
    assert study is not None
    assert study.hypothesis == "the peak sits above the midpoint"
    assert len(study.trials) == 2
    assert study.runs[0]["run"] == "demo"
    assert json.loads(path.read_text(encoding="utf-8"))["schema"] == 5


def test_an_empty_hypothesis_keeps_the_stored_question(tmp_path: Path) -> None:
    path = tmp_path / "kernel_study.json"
    append_study(path, _result(KernelTrial(0.5, 1.0, 1.0)), hypothesis="first question")
    append_study(path, _result(KernelTrial(0.6, 1.0, 0.9)), hypothesis="")
    study = load_study(path)
    assert study is not None
    assert study.hypothesis == "first question"


def test_conclusion_reports_the_gain_against_the_first_trial() -> None:
    study = KernelStudy(
        trials=[KernelTrial(0.5, 1.0, 1.0), KernelTrial(0.8, 1.0, 0.4)],
        hypothesis="peaks high",
    )
    conclusion = study.conclude()
    assert conclusion["best"] == {
        "peak": 0.8,
        "width": 1.0,
        "score": 0.4,
        "stage": "peak",
    }
    assert conclusion["gain"] == pytest.approx(0.6, abs=1e-6)
    assert conclusion["hypothesis"] == "peaks high"
    assert conclusion["trials"] == 2


def test_an_empty_study_has_no_conclusion() -> None:
    conclusion = KernelStudy().conclude()
    assert conclusion["best"] is None
    assert conclusion["gain"] is None
    assert conclusion["trials"] == 0


def test_export_bundle_import_round_trip(tmp_path: Path) -> None:
    study = KernelStudy(
        trials=[KernelTrial(0.5, 1.0, 1.0), KernelTrial(0.7, 0.9, 0.3)],
        hypothesis="question",
    )
    bundle = export_study(tmp_path / "bundle.json", study)
    payload = json.loads(bundle.read_text(encoding="utf-8"))
    assert payload["kind"] == "apostate-kernel-study"
    assert payload["schema"] == 3
    assert payload["conclusion"]["gain"] == pytest.approx(0.7, abs=1e-6)
    assert payload["audit"]["ok"] is True
    assert payload["audit"]["trials"] == 2
    imported = import_study(bundle)
    assert imported is not None
    assert imported.hypothesis == "question"
    assert len(imported.trials) == 2


def test_import_rejects_a_wrong_kind(tmp_path: Path) -> None:
    path = tmp_path / "other.json"
    path.write_text(json.dumps({"kind": "something-else", "study": {}}), encoding="utf-8")
    assert import_study(path) is None


def test_import_accepts_a_bare_study(tmp_path: Path) -> None:
    study = KernelStudy(trials=[KernelTrial(0.5, 1.0, 1.0)])
    path = tmp_path / "bare.json"
    path.write_text(json.dumps(study.to_dict()), encoding="utf-8")
    imported = import_study(path)
    assert imported is not None
    assert len(imported.trials) == 1
    assert imported.hypothesis == ""


def test_merge_keeps_the_base_score_for_a_shared_shape() -> None:
    base = KernelStudy(
        trials=[KernelTrial(0.5, 1.0, 0.2)],
        runs=[{"run": "a"}],
    )
    incoming = KernelStudy(
        trials=[KernelTrial(0.5, 1.0, 0.9), KernelTrial(0.7, 0.9, 0.1)],
        runs=[{"run": "b"}],
        hypothesis="incoming question",
    )
    merged = merge_studies(base, incoming)
    scores = {(round(t.peak, 6), round(t.width, 6)): t.score for t in merged.trials}
    assert scores[(0.5, 1.0)] == pytest.approx(0.2)
    assert scores[(0.7, 0.9)] == pytest.approx(0.1)
    assert len(merged.trials) == 2
    assert [row["run"] for row in merged.runs] == ["a", "b"]
    assert merged.hypothesis == "incoming question"


def test_merge_keeps_the_base_hypothesis_when_it_has_one() -> None:
    base = KernelStudy(hypothesis="base question")
    merged = merge_studies(base, KernelStudy(hypothesis="incoming"))
    assert merged.hypothesis == "base question"


# ---------------------------------------------------------------------------
# strict promotion keys
# ---------------------------------------------------------------------------


def _suggested_run(root: Path, refusal: float = 0.2, ppl: float = 0.3) -> Path:
    run = root / "run"
    meta = run / "apostate"
    meta.mkdir(parents=True)
    (meta / "reverify.json").write_text(
        json.dumps({"suggested": {"refusal_tolerance": refusal, "ppl_tolerance": ppl}}),
        encoding="utf-8",
    )
    return run


def test_promotion_rejects_unknown_verification_keys(tmp_path: Path) -> None:
    run = _suggested_run(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text(
        "verification:\n  reload_tolerance: 0.1\n  reload_tolerence: 0.2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown verification keys"):
        promote_tolerances(run, config_path=config)


def test_promotion_accepts_a_known_section(tmp_path: Path) -> None:
    run = _suggested_run(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text("verification:\n  reload_tolerance: 0.05\n", encoding="utf-8")
    result = promote_tolerances(run, config_path=config)
    assert result["written"] is True
    written = config.read_text(encoding="utf-8")
    assert "reload_tolerance: 0.2" in written
    assert "reload_ppl_tolerance: 0.3" in written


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


def test_build_settings_carries_the_555_fields() -> None:
    settings = _settings(
        verify_reload_calibration_match_environment=True,
        kernel_study_hypothesis="where the peak sits",
    )
    assert settings.verification.reload_calibration_match_environment is True
    assert settings.ablation.kernel_study_hypothesis == "where the peak sits"


def test_plan_reports_the_555_fields() -> None:
    from apostate.api import Apostate

    plan = Apostate(settings=_settings()).plan()
    assert plan["verify_reload_calibration_match_environment"] is False
    assert plan["kernel_study_hypothesis"] is None


def test_cli_help_lists_the_555_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--verify-calibration-match-environment",
        "--kernel-study-hypothesis",
        "--kernel-study-export",
        "--kernel-study-import",
        "--promote-profile-extends",
    ):
        assert flag in result.output


def test_cli_exports_the_study_as_a_bundle(tmp_path: Path) -> None:
    study_path = tmp_path / "apostate" / "kernel_study.json"
    study_path.parent.mkdir(parents=True)
    study = KernelStudy(
        trials=[KernelTrial(0.6, 1.0, 0.8)],
        hypothesis="exported question",
    )
    study_path.write_text(json.dumps(study.to_dict()), encoding="utf-8")
    from apostate.cli import cli

    bundle = tmp_path / "bundle.json"
    result = CliRunner().invoke(
        cli,
        [
            "--kernel-study-export",
            str(bundle),
            "--output-dir",
            str(tmp_path),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["study_export"]["trials"] == 1
    exported = json.loads(bundle.read_text(encoding="utf-8"))
    assert exported["study"]["hypothesis"] == "exported question"


def test_cli_imports_a_study_bundle(tmp_path: Path) -> None:
    bundle = export_study(
        tmp_path / "bundle.json",
        KernelStudy(trials=[KernelTrial(0.7, 0.9, 0.2)], hypothesis="imported"),
    )
    root = tmp_path / "models"
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        [
            "--kernel-study-import",
            str(bundle),
            "--output-dir",
            str(root),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["study_import"]["trials"] == 1
    local = load_study(root / "apostate" / "kernel_study.json")
    assert local is not None
    assert local.hypothesis == "imported"


def test_cli_promotes_a_profile_that_inherits(tmp_path: Path) -> None:
    root = tmp_path / "models"
    _profile(root, "base", 0.10, 0.40)
    run = _suggested_run(tmp_path, refusal=0.05, ppl=0.60)
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        [
            "--promote-tolerances",
            str(run),
            "--promote-profile",
            "child",
            "--promote-profile-extends",
            "base",
            "--output-dir",
            str(root),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = read_profile(root, "child")
    assert payload is not None
    assert payload["extends"] == "base"
    assert profile_chain(root, "child") == ["child", "base"]
    assert profile_tolerances(root, "child") == (0.10, 0.60)


def test_cli_version_is_555() -> None:
    assert __version__ == "6.6.6"
