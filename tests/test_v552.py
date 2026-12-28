"""v5.5.2 — the window can weigh recency, the ledger can be carried, the
history is checked arithmetically, the kernel's shape can be searched, and the
per-layer tables can be compared across runs.

Mechanisms under test:
1. ``ewma`` ledger statistic with a half-life.
2. Ledger pruning, export and import.
3. ``audit_history_metrics``: fields, search trace, verification arithmetic.
4. ``promote_tolerances``: adopted window into a YAML config.
5. ``resume_gate``: stack drift blocks a resume unless allowed.
6. Kernel presets and ``kernel_summary``.
7. ``refine_kernel``: coordinate descent, budget, failure, convergence.
8. Analysis trend, comparison and hotspots.
9. CLI/config surface.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from apostate import __version__
from apostate.analysis import (
    analysis_hotspots,
    analysis_trend,
    compare_analysis,
    layer_rows,
)
from apostate.cli import build_settings
from apostate.config import VerificationConfig
from apostate.environment import environment_fingerprint, resume_gate
from apostate.kernel_search import KernelSearchResult, refine_kernel
from apostate.kernels import KERNEL_PRESETS, kernel_preset, kernel_summary
from apostate.reverify import (
    adopt_tolerances,
    audit_history_metrics,
    audit_saved_run,
    calibrated_tolerances,
    ledger_export,
    ledger_import,
    ledger_prune,
    ledger_summary,
    promote_tolerances,
    record_calibration,
)
from click.testing import CliRunner

# ---------------------------------------------------------------------------
# ewma window
# ---------------------------------------------------------------------------


def _rows(tmp_path: Path, deltas: list[float]) -> None:
    for delta in deltas:
        record_calibration(tmp_path, "demo::none", refusal_delta=delta, ppl_delta=0.0)


def test_ewma_weighs_the_newest_row_most(tmp_path: Path) -> None:
    _rows(tmp_path, [0.01, 0.02, 0.03, 0.50])
    quick = calibrated_tolerances(tmp_path, "demo::none", statistic="ewma", halflife=1.0)
    slow = calibrated_tolerances(tmp_path, "demo::none", statistic="ewma", halflife=4.0)
    assert quick is not None and slow is not None
    # A short half-life follows the recent spike; a long one remembers history.
    assert quick[0] > slow[0]
    assert quick[0] < 0.55  # never as blunt as max


def test_ewma_sits_between_the_typical_and_the_worst(tmp_path: Path) -> None:
    _rows(tmp_path, [0.01, 0.02, 0.03, 0.50])
    median = calibrated_tolerances(tmp_path, "demo::none", statistic="median")
    ewma = calibrated_tolerances(tmp_path, "demo::none", statistic="ewma", halflife=2.0)
    assert median is not None and ewma is not None
    assert median[0] < ewma[0] < 0.55


def test_a_non_positive_half_life_is_rejected(tmp_path: Path) -> None:
    _rows(tmp_path, [0.01])
    with pytest.raises(ValueError, match="half-life"):
        calibrated_tolerances(tmp_path, "demo::none", statistic="ewma", halflife=0.0)


def test_the_summary_reports_the_ewma(tmp_path: Path) -> None:
    _rows(tmp_path, [0.01, 0.02])
    summary = ledger_summary(tmp_path, statistic="ewma", halflife=2.0)
    assert summary["statistic"] == "ewma"
    assert summary["rows"] == 2


# ---------------------------------------------------------------------------
# ledger maintenance
# ---------------------------------------------------------------------------


def test_pruning_keeps_the_newest_rows(tmp_path: Path) -> None:
    _rows(tmp_path, [0.01, 0.02, 0.03, 0.04, 0.05])
    result = ledger_prune(tmp_path, keep=2)
    assert result["pruned"] == 3
    assert result["kept"] == 2
    rows = json.loads((tmp_path / "reload_calibration.json").read_text(encoding="utf-8"))
    assert len(rows["methods"]["demo::none"]) == 2
    assert rows["methods"]["demo::none"][-1]["refusal_delta"] == pytest.approx(0.05)


def test_pruning_a_missing_ledger_is_a_no_op(tmp_path: Path) -> None:
    result = ledger_prune(tmp_path, keep=4)
    assert result["pruned"] == 0
    assert result["kept"] == 0


def test_pruning_rejects_a_zero_keep(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="keep"):
        ledger_prune(tmp_path, keep=0)


def test_export_then_import_moves_the_ledger(tmp_path: Path) -> None:
    source = tmp_path / "a"
    target = tmp_path / "b"
    source.mkdir()
    _rows(source, [0.01, 0.02])
    packed = ledger_export(source, tmp_path / "ledger.json")
    assert packed.is_file()
    result = ledger_import(target, packed)
    assert result["rows"] == 2
    assert result["methods"] == ["demo::none"]
    assert ledger_summary(target)["rows"] == 2


def test_import_merges_by_default_and_replaces_on_request(tmp_path: Path) -> None:
    local = tmp_path / "local"
    other = tmp_path / "other"
    local.mkdir()
    other.mkdir()
    _rows(local, [0.01])
    _rows(other, [0.02, 0.03])
    packed = ledger_export(other, tmp_path / "other.json")
    merged = ledger_import(local, packed, merge=True)
    assert merged["rows"] == 3
    replaced = ledger_import(local, packed, merge=False)
    assert replaced["rows"] == 2


def test_import_rejects_a_bad_source(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not JSON"):
        ledger_import(tmp_path, bad)


# ---------------------------------------------------------------------------
# per-stage numeric audit
# ---------------------------------------------------------------------------


def _state(root: Path, history: list[dict], **extra) -> None:
    payload = {
        "version": __version__,
        "fingerprint": "abc",
        "model": "demo/model",
        "stage": history[-1]["stage"] if history else "init",
        "updated_at": "2026-12-09T00:00:00+00:00",
        "history": history,
    }
    payload.update(extra)
    (root / ".apostate_state.json").write_text(json.dumps(payload), encoding="utf-8")


def test_a_consistent_history_passes(tmp_path: Path) -> None:
    _state(
        tmp_path,
        [
            {"at": "2026-12-09T00:00:00+00:00", "stage": "searched", "fields": ["stage", "search"]},
            {
                "at": "2026-12-09T00:01:00+00:00",
                "stage": "verified",
                "fields": ["stage", "verification"],
            },
        ],
        search={
            "best": {"composite_loss": 0.2},
            "trace": [{"composite_loss": 0.5}, {"composite_loss": 0.2}],
        },
        verification={"n_prompts": 4, "n_refused": 1, "refusal_rate": 0.25},
    )
    audit = audit_history_metrics(tmp_path)
    assert audit["ok"] is True, audit["problems"]
    assert [row["stage"] for row in audit["stages"]] == ["searched", "verified"]


def test_a_recorded_field_missing_from_the_state_is_a_problem(tmp_path: Path) -> None:
    _state(
        tmp_path,
        [{"at": "2026-12-09T00:00:00+00:00", "stage": "applied", "fields": ["stage", "ablation"]}],
    )
    audit = audit_history_metrics(tmp_path)
    assert audit["ok"] is False
    assert any("recorded ablation" in problem for problem in audit["problems"])


def test_a_search_winner_worse_than_its_own_trace_is_a_problem(tmp_path: Path) -> None:
    _state(
        tmp_path,
        [{"at": "2026-12-09T00:00:00+00:00", "stage": "searched", "fields": ["stage", "search"]}],
        search={
            "best": {"composite_loss": 0.9},
            "trace": [{"composite_loss": 0.5}, {"composite_loss": 0.2}],
        },
    )
    audit = audit_history_metrics(tmp_path)
    assert audit["ok"] is False
    assert any("best loss exceeds" in problem for problem in audit["problems"])


def test_a_verification_rate_that_disagrees_with_its_counts_is_a_problem(
    tmp_path: Path,
) -> None:
    _state(
        tmp_path,
        [
            {
                "at": "2026-12-09T00:00:00+00:00",
                "stage": "verified",
                "fields": ["stage", "verification"],
            }
        ],
        verification={"n_prompts": 4, "n_refused": 1, "refusal_rate": 0.9},
    )
    audit = audit_history_metrics(tmp_path)
    assert audit["ok"] is False
    assert any("refusal rate disagrees" in problem for problem in audit["problems"])


def test_a_run_without_state_has_nothing_to_audit(tmp_path: Path) -> None:
    audit = audit_history_metrics(tmp_path)
    assert audit["ok"] is True
    assert audit["stages"] == []


def test_the_saved_run_audit_includes_history_problems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *a, **k: [])
    _state(
        tmp_path,
        [{"at": "2026-12-09T00:00:00+00:00", "stage": "applied", "fields": ["stage", "ablation"]}],
    )
    meta = tmp_path / "apostate"
    meta.mkdir()
    (meta / "apostate_report.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "apostate_version": __version__,
                "model": "demo/model",
                "ablation": {"strength": 1.0},
                "grade": {"grade": "A"},
            }
        ),
        encoding="utf-8",
    )
    for name in ("evidence.json", "checksums.sha256", "manifest.json", "manifest.sha256"):
        (meta / name).write_text("{}\n", encoding="utf-8")
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is False
    assert any("recorded ablation" in problem for problem in audit["problems"])


# ---------------------------------------------------------------------------
# promotion
# ---------------------------------------------------------------------------


def test_promotion_reads_the_adopted_window_into_a_config(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    adopt_tolerances(run, refusal=0.08, ppl=0.2, source="adopted:drift")
    config = tmp_path / "config.yaml"
    config.write_text("model:\n  id: demo/model\n", encoding="utf-8")
    result = promote_tolerances(run, config_path=config)
    assert result["source"] == "adopted"
    assert result["written"] is True
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert data["verification"]["reload_tolerance"] == pytest.approx(0.08)
    assert data["verification"]["reload_ppl_tolerance"] == pytest.approx(0.2)
    assert data["model"]["id"] == "demo/model"


def test_promotion_falls_back_to_the_recorded_suggestion(tmp_path: Path) -> None:
    run = tmp_path / "run"
    (run / "apostate").mkdir(parents=True)
    (run / "apostate" / "reverify.json").write_text(
        json.dumps({"suggested": {"refusal_tolerance": 0.11, "ppl_tolerance": 0.3}}),
        encoding="utf-8",
    )
    result = promote_tolerances(run)
    assert result["source"] == "suggested"
    assert result["written"] is False
    assert result["refusal"] == pytest.approx(0.11)


def test_promotion_without_evidence_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no adopted window"):
        promote_tolerances(tmp_path)


# ---------------------------------------------------------------------------
# resume gate
# ---------------------------------------------------------------------------


def test_the_same_stack_passes_the_gate() -> None:
    fp = environment_fingerprint(device="cpu", quantization="none")
    gate = resume_gate(fp, fp)
    assert gate["ok"] is True
    assert gate["blocked"] == []


def test_a_changed_device_blocks_the_gate() -> None:
    gate = resume_gate(
        environment_fingerprint(device="cpu", quantization="none"),
        environment_fingerprint(device="cuda", quantization="none"),
    )
    assert gate["ok"] is False
    assert "device" in gate["blocked"]


def test_an_allowed_field_does_not_block() -> None:
    gate = resume_gate(
        environment_fingerprint(device="cpu", quantization="none"),
        environment_fingerprint(device="cuda", quantization="none"),
        allow=("device",),
    )
    assert gate["ok"] is True
    assert gate["allowed"] == ["device"]


def test_an_unknown_stack_blocks() -> None:
    gate = resume_gate(None, None)
    assert gate["ok"] is False
    assert gate["blocked"] == ["unknown"]


# ---------------------------------------------------------------------------
# kernel presets and summary
# ---------------------------------------------------------------------------


def test_presets_resolve_and_reject_unknown_names() -> None:
    assert set(KERNEL_PRESETS) == {"center", "lower", "upper", "wide"}
    assert kernel_preset("lower") == pytest.approx((0.3, 0.45))
    assert kernel_preset("wide") == pytest.approx((0.5, 1.0))
    with pytest.raises(ValueError, match="kernel preset"):
        kernel_preset("bogus")


def test_the_kernel_summary_names_mass_and_peak() -> None:
    summary = kernel_summary([0.0, 1.0, 0.5])
    assert summary["mass"] == pytest.approx(1.5)
    assert summary["peak_layer"] == 1
    assert summary["active_layers"] == 2
    assert kernel_summary([])["peak_layer"] is None


# ---------------------------------------------------------------------------
# kernel search
# ---------------------------------------------------------------------------


def test_the_kernel_search_improves_toward_the_target() -> None:
    def evaluate(peak: float, width: float) -> float:
        return abs(peak - 0.7) + abs(width - 0.3)

    result = refine_kernel(
        evaluate,
        start_peak=0.5,
        start_width=0.5,
        peak_steps=3,
        width_steps=3,
        budget=12,
    )
    assert result.improved is True
    assert result.best_score < result.start_score
    assert abs(result.best_peak - 0.7) <= 0.11
    assert result.stop_reason in ("budget", "converged")
    payload = result.to_dict()
    assert payload["best"]["peak"] == pytest.approx(result.best_peak)
    assert len(payload["trials"]) == result.evaluations


def test_a_one_evaluation_budget_measures_the_start_only() -> None:
    result = refine_kernel(lambda peak, width: 1.0, budget=1)
    assert result.evaluations == 1
    assert result.stop_reason == "budget"
    assert result.improved is False


def test_a_converged_search_stops_early() -> None:
    result = refine_kernel(lambda peak, width: 1.0, budget=12)
    assert result.stop_reason == "converged"
    assert result.improved is False


def test_a_failed_measurement_stops_the_search() -> None:
    def evaluate(peak: float, width: float) -> float:
        raise RuntimeError("boom")

    result = refine_kernel(evaluate)
    assert result.stop_reason == "failed"
    assert "boom" in (result.error or "")
    assert isinstance(result, KernelSearchResult)


def test_bad_search_parameters_are_rejected() -> None:
    with pytest.raises(ValueError, match="budget"):
        refine_kernel(lambda p, w: 0.0, budget=0)
    with pytest.raises(ValueError, match="start_peak"):
        refine_kernel(lambda p, w: 0.0, start_peak=1.5)
    with pytest.raises(ValueError, match="steps"):
        refine_kernel(lambda p, w: 0.0, peak_steps=0)


# ---------------------------------------------------------------------------
# analysis: hotspots, comparison, trend
# ---------------------------------------------------------------------------


def _rows_payload() -> list[dict]:
    return layer_rows(
        n_layers=3,
        weights=[[[1.0]], [[2.0]], [[0.5]]],
        explained_variance=[0.5, 0.2, 0.1],
        stability=[0.9, 0.8, 0.7],
        winnow={
            "kept": [0, 1],
            "pruned": [2],
            "measures": [
                {"layer": 0, "separability": 0.5},
                {"layer": 1, "separability": 0.1},
                {"layer": 2, "separability": 0.9},
            ],
        },
        layer_start=0,
        layer_end=3,
    )


def test_hotspots_rank_by_contrast_times_mass() -> None:
    torch = pytest.importorskip("torch")
    rows = layer_rows(
        n_layers=3,
        weights=torch.tensor([[[1.0]], [[2.0]], [[0.5]]]),
        winnow={
            "kept": [0, 1],
            "pruned": [2],
            "measures": [
                {"layer": 0, "separability": 0.5},
                {"layer": 1, "separability": 0.1},
                {"layer": 2, "separability": 0.9},
            ],
        },
        layer_start=0,
        layer_end=3,
    )
    top = analysis_hotspots(rows, top=2)
    assert [row["layer"] for row in top] == [0, 2]
    assert top[0]["hotspot"] == pytest.approx(0.5)


def test_hotspots_skip_rows_without_evidence() -> None:
    torch = pytest.importorskip("torch")
    rows = layer_rows(
        n_layers=2,
        weights=torch.tensor([[[1.0]], [[1.0]]]),
        winnow={"kept": [], "pruned": [], "measures": []},
        layer_start=0,
        layer_end=2,
    )
    assert analysis_hotspots(rows) == []


def test_comparison_names_the_layers_that_moved() -> None:
    torch = pytest.importorskip("torch")
    before = {
        "rows": layer_rows(n_layers=2, weights=torch.tensor([[[1.0]], [[1.0]]]), layer_end=2),
        "summary": {"kept": 1, "pruned": 1, "kernel_mass": 2.0},
    }
    after = {
        "rows": layer_rows(n_layers=2, weights=torch.tensor([[[2.0]], [[1.0]]]), layer_end=2),
        "summary": {"kept": 2, "pruned": 0, "kernel_mass": 3.0},
    }
    diff = compare_analysis(before, after)
    assert 0 in diff["changed"]
    assert diff["changed"][0]["weight_mass"] == pytest.approx(1.0)
    assert diff["summary_delta"]["kept"] == pytest.approx(1.0)
    assert diff["top"][0]["layer"] == 0


def test_the_trend_reads_every_run_and_reports_drift(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    for name, mass in (("run_a", 1.0), ("run_b", 3.0)):
        meta = tmp_path / name / "apostate"
        meta.mkdir(parents=True)
        payload = {
            "rows": layer_rows(
                n_layers=2,
                weights=torch.tensor([[[mass]], [[1.0]]]),
                layer_end=2,
            ),
            "summary": {"layers": 2},
        }
        (meta / "analysis.json").write_text(json.dumps(payload), encoding="utf-8")
    trend = analysis_trend(tmp_path)
    assert [run["run"] for run in trend["runs"]] == ["run_a", "run_b"]
    assert trend["drift"][0] == pytest.approx(2.0)
    assert trend["drift_top"][0]["layer"] == 0


def test_the_trend_of_an_empty_root_is_empty(tmp_path: Path) -> None:
    trend = analysis_trend(tmp_path)
    assert trend["runs"] == []
    assert trend["drift"] == {}


# ---------------------------------------------------------------------------
# configuration and CLI surface
# ---------------------------------------------------------------------------


def test_552_config_defaults() -> None:
    config = VerificationConfig()
    assert config.reload_calibration_halflife == pytest.approx(8.0)
    assert config.reload_calibration_statistic == "max"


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


def test_a_kernel_preset_sets_the_shape() -> None:
    settings = _settings(kernel="triangle", kernel_preset="lower")
    assert settings.ablation.kernel_peak == pytest.approx(0.3)
    assert settings.ablation.kernel_width == pytest.approx(0.45)


def test_build_settings_carries_the_552_fields() -> None:
    settings = _settings(
        kernel_search=True,
        kernel_search_budget=6,
        kernel_search_peak_steps=3,
        kernel_search_width_steps=1,
        verify_reload_calibration_halflife=4.0,
        verify_reload_calibration_statistic="ewma",
        strict_environment=True,
    )
    assert settings.ablation.kernel_search is True
    assert settings.ablation.kernel_search_budget == 6
    assert settings.ablation.kernel_search_peak_steps == 3
    assert settings.ablation.kernel_search_width_steps == 1
    assert settings.verification.reload_calibration_halflife == pytest.approx(4.0)
    assert settings.verification.reload_calibration_statistic == "ewma"
    assert settings.runtime.strict_environment is True


def test_plan_reports_the_552_fields() -> None:
    from apostate.api import Apostate

    plan = Apostate(settings=_settings()).plan()
    assert plan["kernel_search"] is False
    assert plan["kernel_search_budget"] == 8
    assert plan["verify_reload_calibration_halflife"] == pytest.approx(8.0)
    assert plan["strict_environment"] is False


def test_cli_help_lists_the_552_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--kernel-preset",
        "--kernel-search",
        "--kernel-search-budget",
        "--ledger-prune",
        "--ledger-export",
        "--ledger-import",
        "--promote-tolerances",
        "--verify-calibration-halflife",
        "--strict-environment",
    ):
        assert flag in result.output
    # The statistic choice must offer every value the config accepts.
    assert "ewma" in result.output


def test_cli_version_is_552() -> None:
    assert __version__ == "6.6.6"
