"""v5.6.6 sweep â€” leverage-scaled prediction uncertainty, middle-sampled weight
digests, orphan repair, weighted majority restriction, and rank agreement.

Mechanisms under test:
1. ``_prediction_sigma`` is zero for an exact fit and grows with leverage.
2. The default digest samples the middle; edits between regions still escape.
3. ``orphan_trials`` names bad attribution; ``drop_orphans`` removes it.
4. ``minimum_share`` refuses a weak majority.
5. ``mode="rank"`` tolerates a monotone nonlinear scale.
6. Run rows record the coverage target.
7. The CLI drops orphans and writes the cleaned study.
8. Settings, plan and help carry the new surface.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from apostate import __version__
from apostate.cli import _model_digest, build_settings
from apostate.kernel_search import (
    KernelSearchResult,
    KernelStudy,
    KernelTrial,
    ReplayReport,
    _joint_fit,
    _prediction_sigma,
    append_study,
    audit_study,
    compare_replays,
)
from click.testing import CliRunner

_PEAK_BOUNDS = (0.05, 0.95)
_WIDTH_BOUNDS = (0.1, 1.0)
_GRID = [(peak, width) for peak in (0.2, 0.5, 0.8) for width in (0.3, 0.55, 0.8)]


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


def _result(
    rows: list[tuple[float, float, float]], front_target: float | None = None
) -> KernelSearchResult:
    trials = tuple(KernelTrial(*row) for row in rows)
    return KernelSearchResult(
        start_peak=trials[0].peak,
        start_width=trials[0].width,
        start_score=trials[0].score,
        best_peak=min(trials, key=lambda trial: trial.score).peak,
        best_width=min(trials, key=lambda trial: trial.score).width,
        best_score=min(trial.score for trial in trials),
        trials=trials,
        evaluations=len(trials),
        front_target=front_target,
    )


# ---------------------------------------------------------------------------
# leverage uncertainty
# ---------------------------------------------------------------------------


def test_prediction_sigma_scales_with_leverage() -> None:
    points = [(p, w, (p - 0.5) ** 2 + (w - 0.55) ** 2) for p, w in _GRID]
    fit = _joint_fit(points, _PEAK_BOUNDS, _WIDTH_BOUNDS)
    assert fit is not None
    coordinates = [(p, w) for p, w, _ in points]
    assert _prediction_sigma(fit, coordinates, (0.5, 0.55)) == 0.0
    noisy = replace(fit, rms=0.1)
    centre = _prediction_sigma(noisy, coordinates, (0.5, 0.55))
    edge = _prediction_sigma(noisy, coordinates, (0.05, 0.95))
    assert centre > 0.0
    assert edge > centre


# ---------------------------------------------------------------------------
# sampled digest
# ---------------------------------------------------------------------------


def _model_tree(tmp_path: Path, size: int) -> tuple[Path, Path]:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}\n", encoding="utf-8")
    weights = model / "model.safetensors"
    weights.write_bytes(b"a" * size)
    return model, weights


def test_sampled_digest_now_catches_the_middle(tmp_path: Path) -> None:
    model, weights = _model_tree(tmp_path, 200_000)
    settings = _settings(model=str(model))
    baseline = _model_digest(settings)
    payload = bytearray(weights.read_bytes())
    payload[100_000] = ord("b")
    weights.write_bytes(bytes(payload))
    assert _model_digest(settings) != baseline


def test_sampled_digest_misses_between_regions(tmp_path: Path) -> None:
    model, weights = _model_tree(tmp_path, 2_000_000)
    layout_settings = _settings(model=str(model))
    content_settings = _settings(model=str(model), model_digest_weights=True)
    layout = _model_digest(layout_settings)
    content = _model_digest(content_settings)
    payload = bytearray(weights.read_bytes())
    payload[100_000] = ord("b")
    weights.write_bytes(bytes(payload))
    assert _model_digest(layout_settings) == layout
    assert _model_digest(content_settings) != content


# ---------------------------------------------------------------------------
# orphan repair
# ---------------------------------------------------------------------------


def _orphan_study() -> KernelStudy:
    return KernelStudy(
        trials=[
            KernelTrial(0.5, 0.5, 1.0, run_id="ghost@2026"),
            KernelTrial(0.6, 0.6, 0.9),
        ],
        runs=[{"run": "a", "at": "2026", "best_peak": 0.6, "best_width": 0.6}],
    )


def test_orphan_trials_are_named_and_dropped() -> None:
    study = _orphan_study()
    audit = audit_study(study)
    assert audit.orphan_trials == [0]
    assert any("no run row records" in fault for fault in audit.faults)
    cleaned = study.drop_orphans()
    assert len(cleaned.trials) == 1
    assert cleaned.trials[0].run_id is None


# ---------------------------------------------------------------------------
# weighted majority
# ---------------------------------------------------------------------------


def _share_study() -> KernelStudy:
    return KernelStudy(
        runs=[
            {"run": "a", "prompt_digest": "d1"},
            {"run": "b", "prompt_digest": "d1"},
            {"run": "c", "prompt_digest": "d2"},
        ]
    )


def test_minimum_share_refuses_a_weak_majority() -> None:
    with pytest.raises(ValueError, match="below"):
        _share_study().restrict_to_majority(minimum_share=0.8)
    restricted = _share_study().restrict_to_majority(minimum_share=0.6)
    assert [row["run"] for row in restricted.runs] == ["a", "b"]


# ---------------------------------------------------------------------------
# rank agreement
# ---------------------------------------------------------------------------


def _rank_reports() -> tuple[ReplayReport, ReplayReport]:
    primary = ReplayReport(
        trials=[
            {"peak": 0.5, "width": 0.5, "recorded": 1.0, "replayed": 1.0, "delta": 0.0},
            {"peak": 0.6, "width": 0.6, "recorded": 1.0, "replayed": 2.0, "delta": 1.0},
            {"peak": 0.7, "width": 0.7, "recorded": 1.0, "replayed": 3.0, "delta": 2.0},
        ]
    )
    secondary = ReplayReport(
        trials=[
            {"peak": 0.5, "width": 0.5, "recorded": 1.0, "replayed": 2.7, "delta": 1.7},
            {"peak": 0.6, "width": 0.6, "recorded": 1.0, "replayed": 7.4, "delta": 6.4},
            {"peak": 0.7, "width": 0.7, "recorded": 1.0, "replayed": 20.0, "delta": 19.0},
        ]
    )
    return primary, secondary


def test_rank_mode_tolerates_a_monotone_scale() -> None:
    primary, secondary = _rank_reports()
    assert compare_replays(primary, secondary).verdict == "disagree"
    ranked = compare_replays(primary, secondary, mode="rank")
    assert ranked.rank_correlation == pytest.approx(1.0)
    assert ranked.rank_within is True
    assert ranked.verdict == "agree"


# ---------------------------------------------------------------------------
# run row target
# ---------------------------------------------------------------------------


def test_run_rows_record_the_coverage_target(tmp_path: Path) -> None:
    path = tmp_path / "study.json"
    append_study(path, _result([(0.5, 0.5, 1.0)], front_target=0.8), run="a")
    study = KernelStudy.from_dict(json.loads(path.read_text(encoding="utf-8")))
    assert study.runs[0]["front_target"] == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_drops_orphans(tmp_path: Path) -> None:
    path = tmp_path / "study.json"
    path.write_text(json.dumps(_orphan_study().to_dict()), encoding="utf-8")
    out = tmp_path / "cleaned.json"
    output = tmp_path / "models"
    output.mkdir()
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(path),
            "--kernel-study-drop-orphans",
            "--kernel-study-restrict-out",
            str(out),
            "--output-dir",
            str(output),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)["study_drop_orphans"]
    assert payload["orphans"] == 1
    assert payload["trials_before"] == 2
    assert payload["trials_after"] == 1
    cleaned = KernelStudy.from_dict(json.loads(out.read_text(encoding="utf-8")))
    assert len(cleaned.trials) == 1


# ---------------------------------------------------------------------------
# surface
# ---------------------------------------------------------------------------


def test_version_is_566() -> None:
    assert __version__ == "6.6.6"


def test_build_settings_carries_the_566_fields() -> None:
    settings = _settings(kernel_study_replay_agreement="rank")
    assert settings.ablation.kernel_study_replay_agreement == "rank"


def test_plan_reports_the_rank_mode() -> None:
    from apostate.api import Apostate

    plan = Apostate(settings=_settings(kernel_study_replay_agreement="rank")).plan()
    assert plan["kernel_study_replay_agreement"] == "rank"


def test_cli_help_lists_the_566_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--kernel-study-restrict-min-share",
        "--kernel-study-drop-orphans",
    ):
        assert flag in result.output
    assert "rank" in result.output
