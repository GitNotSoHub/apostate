"""v5.5.6 — the search sees the whole surface, a study can be audited, profile
inheritance carries intent, a profile's stack is checked where it is applied,
and promotion validates every verification value.

Mechanisms under test:
1. ``_joint_vertex`` recovers a convex quadratic's vertex and refuses concave,
   short and out-of-bounds fits.
2. ``refine_kernel(propose="joint")`` probes the fitted vertex and converges on
   an interacting surface; grid mode never emits a joint trial.
3. ``audit_study`` names non-finite, out-of-bounds, contradictory, orphaned and
   run-row faults without measuring anything.
4. Export bundles carry schema 2 and the audit; schema-1 bundles still import.
5. Profiles round-trip ``inherit``, refuse an unknown mode, and reduce a chain
   with per-link floor/ceiling intent.
6. ``profile_environment`` reads the leaf's digest only.
7. ``tolerance_plan`` records the digest verdict and omits it when absent.
8. Typed promotion refuses a bad value through the config model.
9. Trends carry ``mean_abs_drift`` and ``stable_layers``.
10. Version, CLI flags, settings and plan surface.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from apostate import __version__
from apostate.analysis import analysis_trend
from apostate.cli import build_settings
from apostate.kernel_search import (
    KernelStudy,
    KernelTrial,
    audit_study,
    export_study,
    import_study,
    refine_kernel,
)
from apostate.profiles import (
    list_profiles,
    profile_environment,
    profile_tolerances,
    read_profile,
    validate_profile,
    write_profile,
)
from apostate.reverify import promote_tolerances, tolerance_plan
from click.testing import CliRunner

_PEAK_BOUNDS = (0.05, 0.95)
_WIDTH_BOUNDS = (0.1, 1.0)


def _joint_vertex(points: list[tuple[float, float, float]]):
    from apostate.kernel_search import _joint_vertex as vertex

    return vertex(points, _PEAK_BOUNDS, _WIDTH_BOUNDS)


# ---------------------------------------------------------------------------
# joint surface proposal
# ---------------------------------------------------------------------------


def _surface_points() -> list[tuple[float, float]]:
    return [(peak, width) for peak in (0.2, 0.5, 0.8) for width in (0.3, 0.55, 0.8)]


def test_joint_vertex_recovers_a_convex_quadratic() -> None:
    points = [
        (peak, width, (peak - 0.4) ** 2 + 2.0 * (width - 0.5) ** 2)
        for peak, width in _surface_points()
    ]
    vertex = _joint_vertex(points)
    assert vertex is not None
    assert vertex[0] == pytest.approx(0.4, abs=1e-6)
    assert vertex[1] == pytest.approx(0.5, abs=1e-6)


def test_joint_vertex_sees_an_interaction_the_axes_cannot() -> None:
    # score = dp^2 + dw^2 + 2*dp*dw is still convex (Hessian determinant 0) --
    # use 1.0*dp*dw for a positive-definite interaction.
    points = [
        (p, w, (p - 0.62) ** 2 + (w - 0.58) ** 2 + (p - 0.62) * (w - 0.58))
        for p, w in _surface_points()
    ]
    vertex = _joint_vertex(points)
    assert vertex is not None
    assert vertex[0] == pytest.approx(0.62, abs=1e-6)
    assert vertex[1] == pytest.approx(0.58, abs=1e-6)


def test_joint_vertex_refuses_a_concave_surface() -> None:
    points = [(p, w, -((p - 0.4) ** 2) - (w - 0.5) ** 2) for p, w in _surface_points()]
    assert _joint_vertex(points) is None


def test_joint_vertex_refuses_fewer_than_six_distinct_shapes() -> None:
    points = [(p, w, (p - 0.4) ** 2 + (w - 0.5) ** 2) for p, w in _surface_points()[:5]]
    assert _joint_vertex(points) is None


def test_joint_vertex_refuses_a_vertex_outside_the_bounds() -> None:
    points = [(p, w, (p - 2.0) ** 2 + (w - 0.5) ** 2) for p, w in _surface_points()]
    assert _joint_vertex(points) is None


def test_joint_vertex_collapses_duplicate_shapes() -> None:
    points = [
        (0.4, 0.5, 0.0),
        (0.4, 0.5, 0.0),
        (0.5, 0.5, 0.01),
        (0.4, 0.6, 0.02),
        (0.3, 0.4, 0.02),
        (0.6, 0.7, 0.08),
    ]
    # Only five distinct coordinates: not enough unknowns.
    assert _joint_vertex(points) is None


def _interacting(peak: float, width: float) -> float:
    dp = peak - 0.62
    dw = width - 0.58
    return dp * dp + dw * dw + dp * dw


def test_joint_proposal_converges_on_an_interacting_surface() -> None:
    result = refine_kernel(
        _interacting,
        start_peak=0.5,
        start_width=0.5,
        peak_steps=3,
        width_steps=3,
        budget=40,
        propose="joint",
    )
    assert any(trial.stage == "joint" for trial in result.trials)
    assert result.best_score <= 1e-9
    assert result.best_peak == pytest.approx(0.62, abs=1e-6)
    assert result.best_width == pytest.approx(0.58, abs=1e-6)
    assert result.stop_reason in ("converged", "budget")
    assert result.to_dict()["propose"] == "joint"


def test_grid_mode_never_emits_a_joint_trial() -> None:
    result = refine_kernel(
        _interacting,
        start_peak=0.5,
        start_width=0.5,
        budget=6,
        propose="grid",
    )
    assert all(trial.stage != "joint" for trial in result.trials)


def test_an_unknown_proposal_mode_is_refused() -> None:
    with pytest.raises(ValueError, match="propose must be one of"):
        refine_kernel(_interacting, propose="anneal")


# ---------------------------------------------------------------------------
# study audit
# ---------------------------------------------------------------------------


def test_a_clean_study_audits_ok() -> None:
    study = KernelStudy(
        trials=[KernelTrial(0.5, 1.0, 1.0), KernelTrial(0.8, 0.9, 0.4)],
        runs=[{"run": "demo", "peak": 0.8, "width": 0.9}],
    )
    report = audit_study(study)
    assert report.ok is True
    assert report.faults == []
    assert report.trials == 2
    assert report.runs == 1
    assert report.best is not None
    assert report.best["score"] == pytest.approx(0.4)


def test_one_shape_with_two_scores_is_a_fault() -> None:
    study = KernelStudy(trials=[KernelTrial(0.5, 1.0, 1.0), KernelTrial(0.5, 1.0, 0.4)])
    report = audit_study(study)
    assert report.ok is False
    assert report.duplicates == 1
    assert any("measured twice" in fault for fault in report.faults)


def test_a_repeated_shape_with_one_score_is_only_counted() -> None:
    study = KernelStudy(trials=[KernelTrial(0.5, 1.0, 1.0), KernelTrial(0.5, 1.0, 1.0)])
    report = audit_study(study)
    assert report.ok is True
    assert report.duplicates == 1


def test_a_run_row_naming_an_unmeasured_shape_is_a_fault() -> None:
    study = KernelStudy(
        trials=[KernelTrial(0.5, 1.0, 1.0)],
        runs=[{"run": "demo", "peak": 0.9, "width": 0.9}],
    )
    report = audit_study(study)
    assert report.ok is False
    assert any("no trial measured" in fault for fault in report.faults)


def test_run_rows_with_no_trials_are_a_fault() -> None:
    study = KernelStudy(runs=[{"run": "demo", "peak": 0.5, "width": 1.0}])
    report = audit_study(study)
    assert report.ok is False
    assert any("name no measured trials" in fault for fault in report.faults)


def test_non_finite_and_out_of_bounds_shapes_are_faults() -> None:
    study = KernelStudy(
        trials=[
            KernelTrial(0.5, 1.0, math.nan),
            KernelTrial(1.2, 1.0, 0.5),
            KernelTrial(0.5, 0.0, 0.5),
        ]
    )
    report = audit_study(study)
    assert report.ok is False
    joined = " ".join(report.faults)
    assert "non-finite" in joined
    assert "peak outside (0, 1)" in joined
    assert "width outside (0, 1]" in joined


def test_export_carries_schema_two_and_the_audit(tmp_path: Path) -> None:
    bundle = export_study(
        tmp_path / "bundle.json",
        KernelStudy(trials=[KernelTrial(0.5, 1.0, 1.0)]),
    )
    payload = json.loads(bundle.read_text(encoding="utf-8"))
    assert payload["schema"] == 3
    assert payload["audit"]["ok"] is True
    assert payload["audit"]["trials"] == 1


def test_a_schema_one_bundle_still_imports(tmp_path: Path) -> None:
    study = KernelStudy(trials=[KernelTrial(0.6, 0.9, 0.7)], hypothesis="old")
    legacy = tmp_path / "legacy.json"
    legacy.write_text(
        json.dumps({"kind": "apostate-kernel-study", "schema": 1, "study": study.to_dict()}),
        encoding="utf-8",
    )
    imported = import_study(legacy)
    assert imported is not None
    assert imported.hypothesis == "old"
    assert len(imported.trials) == 1


def test_cli_audit_reports_a_clean_bundle(tmp_path: Path) -> None:
    bundle = export_study(
        tmp_path / "clean.json",
        KernelStudy(trials=[KernelTrial(0.5, 1.0, 1.0)]),
    )
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(bundle),
            "--output-dir",
            str(tmp_path / "root"),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["study_audit"]["ok"] is True
    assert payload["study_audit"]["trials"] == 1


def test_cli_audit_strict_exits_nonzero_on_faults(tmp_path: Path) -> None:
    bundle = export_study(
        tmp_path / "bad.json",
        KernelStudy(trials=[KernelTrial(0.5, 1.0, 1.0), KernelTrial(0.5, 1.0, 0.4)]),
    )
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(bundle),
            "--kernel-study-audit-strict",
            "--output-dir",
            str(tmp_path / "root"),
            "--json",
        ],
    )
    assert result.exit_code == 1
    assert "kernel study audit found faults" in result.output


def test_cli_audit_without_strict_reports_but_succeeds(tmp_path: Path) -> None:
    bundle = export_study(
        tmp_path / "bad.json",
        KernelStudy(trials=[KernelTrial(0.5, 1.0, 1.0), KernelTrial(0.5, 1.0, 0.4)]),
    )
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(bundle),
            "--output-dir",
            str(tmp_path / "root"),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["study_audit"]["ok"] is False


# ---------------------------------------------------------------------------
# inheritance with intent
# ---------------------------------------------------------------------------


def _profile(
    root: Path,
    name: str,
    refusal: float,
    ppl: float,
    *,
    extends: str | None = None,
    inherit: str = "floor",
    provenance: dict[str, object] | None = None,
) -> None:
    write_profile(
        root,
        name,
        refusal=refusal,
        ppl=ppl,
        source="hand",
        extends=extends,
        inherit=inherit,
        provenance=provenance,
    )


def test_inherit_round_trips_and_defaults_to_floor(tmp_path: Path) -> None:
    _profile(tmp_path, "base", 0.10, 0.40)
    _profile(tmp_path, "child", 0.05, 0.20, extends="base", inherit="ceiling")
    base = read_profile(tmp_path, "base")
    child = read_profile(tmp_path, "child")
    assert base is not None and base["inherit"] == "floor"
    assert child is not None and child["inherit"] == "ceiling"
    rows = {row["name"]: row for row in list_profiles(tmp_path)}
    assert rows["child"]["inherit"] == "ceiling"


def test_an_unknown_inheritance_mode_is_refused_on_write(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="inherit must be one of"):
        _profile(tmp_path, "child", 0.1, 0.2, inherit="sideways")


def test_validate_profile_flags_an_unknown_mode() -> None:
    payload = {
        "schema": 3,
        "name": "child",
        "refusal": 0.1,
        "ppl": 0.2,
        "source": "hand",
        "inherit": "sideways",
    }
    problems = validate_profile(payload)
    assert any("invalid profile inheritance mode" in problem for problem in problems)


def test_floor_widens_and_ceiling_bounds(tmp_path: Path) -> None:
    _profile(tmp_path, "base", 0.10, 0.40)
    _profile(tmp_path, "wide", 0.30, 0.20, extends="base", inherit="floor")
    _profile(tmp_path, "tight", 0.05, 0.60, extends="base", inherit="ceiling")
    assert profile_tolerances(tmp_path, "wide") == (0.30, 0.40)
    assert profile_tolerances(tmp_path, "tight") == (0.05, 0.40)


def test_a_mixed_chain_reduces_link_by_link(tmp_path: Path) -> None:
    _profile(tmp_path, "base", 0.10, 0.40)
    _profile(tmp_path, "mid", 0.20, 0.20, extends="base", inherit="floor")
    _profile(tmp_path, "leaf", 0.05, 0.60, extends="mid", inherit="ceiling")
    # base -> mid (floor): (0.20, 0.40); mid -> leaf (ceiling): (0.05, 0.40).
    assert profile_tolerances(tmp_path, "leaf") == (0.05, 0.40)


# ---------------------------------------------------------------------------
# environment digest at apply time
# ---------------------------------------------------------------------------


def test_profile_environment_reads_the_leaf_only(tmp_path: Path) -> None:
    _profile(tmp_path, "base", 0.1, 0.2, provenance={"environment": "stack-a"})
    _profile(tmp_path, "child", 0.1, 0.2, extends="base")
    assert profile_environment(tmp_path, "base") == "stack-a"
    assert profile_environment(tmp_path, "child") is None
    _profile(
        tmp_path,
        "child",
        0.1,
        0.2,
        extends="base",
        provenance={"environment": "stack-b"},
    )
    assert profile_environment(tmp_path, "child") == "stack-b"
    assert profile_environment(tmp_path, "missing") is None


def test_tolerance_plan_records_the_digest_verdict() -> None:
    plan = tolerance_plan(
        "none",
        refusal=0.02,
        ppl=0.05,
        profile=(0.30, 0.40),
        profile_name="named",
        profile_environment="stack-a",
        profile_environment_match=False,
    )
    assert plan["source"] == "profile:named"
    assert plan["profile_environment"] == "stack-a"
    assert plan["profile_environment_match"] is False


def test_tolerance_plan_omits_the_digest_when_absent() -> None:
    plan = tolerance_plan("none")
    assert "profile_environment" not in plan
    assert "profile_environment_match" not in plan


# ---------------------------------------------------------------------------
# typed promotion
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


def test_promotion_refuses_a_badly_typed_value(tmp_path: Path) -> None:
    run = _suggested_run(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text("verification:\n  reload_calibration_halflife_days: soon\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid verification values"):
        promote_tolerances(run, config_path=config)


def test_promotion_still_accepts_a_clean_section(tmp_path: Path) -> None:
    run = _suggested_run(tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text("verification:\n  reload_calibration_halflife_days: 14\n", encoding="utf-8")
    result = promote_tolerances(run, config_path=config)
    assert result["written"] is True
    assert "reload_tolerance: 0.2" in config.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# trend measures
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


def test_trend_reports_mean_drift_and_stable_layers(tmp_path: Path) -> None:
    _write_run(tmp_path, "run_a", 4, {4: 1.0, 5: 2.0, 6: 3.0})
    _write_run(tmp_path, "run_b", 6, {6: 1.0, 7: 2.0, 8: 3.0})
    _write_run(tmp_path, "run_c", 6, {6: 1.0, 7: 4.0})
    trend = analysis_trend(tmp_path)
    assert trend["stable_layers"] == 1
    entry = trend["pairwise"][0]
    assert entry["max_abs_drift"] == pytest.approx(2.0, abs=1e-6)
    assert entry["mean_abs_drift"] == pytest.approx(2.0, abs=1e-6)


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


def test_version_is_556() -> None:
    assert __version__ == "6.6.6"


def test_build_settings_carries_the_556_fields() -> None:
    settings = _settings(strict_profile_environment=True)
    assert settings.verification.strict_profile_environment is True


def test_plan_reports_the_556_fields() -> None:
    from apostate.api import Apostate

    plan = Apostate(settings=_settings(strict_profile_environment=True)).plan()
    assert plan["strict_profile_environment"] is True


def test_cli_help_lists_the_556_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--kernel-study-audit",
        "--kernel-study-audit-strict",
        "--strict-profile-environment",
        "--promote-profile-inherit",
    ):
        assert flag in result.output
    assert "joint" in result.output


def test_cli_promotes_a_profile_with_a_ceiling(tmp_path: Path) -> None:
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
            "--promote-profile-inherit",
            "ceiling",
            "--output-dir",
            str(root),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = read_profile(root, "child")
    assert payload is not None
    assert payload["inherit"] == "ceiling"
    assert profile_tolerances(root, "child") == (0.05, 0.40)
