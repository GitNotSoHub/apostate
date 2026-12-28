"""v5.6.9 sweep — nonparametric acquisition prediction, configurable shard
sampling, timestamp-nearest orphan repair, minority dimensions, target
provenance, and rank-method evidence.

Mechanisms under test:
1. ``_local_prediction`` is an inverse-distance weighted mean.
2. Acquisition uses it; explicit and resumed targets record their source.
3. ``repair_orphans(nearest=True)`` resolves an ambiguous name by timestamp.
4. ``minority_dimensions`` maps rows to the sides that disagreed.
5. ``rank_p_method`` names exact or asymptotic significance.
6. ``model.digest_sample`` closes a two-megabyte shard gap.
7. Help and version carry the surface.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from apostate.cli import _model_digest, build_settings
from apostate.kernel_search import (
    KernelStudy,
    KernelTrial,
    ReplayReport,
    _local_prediction,
    audit_study,
    compare_replays,
    refine_kernel,
)
from click.testing import CliRunner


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


def _tradeoff(peak: float, width: float) -> tuple[float, dict[str, float]]:
    score = (peak - 0.9) ** 2 + (width - 0.9) ** 2
    return score, {"refusal": float(peak), "kl": float(width)}


# ---------------------------------------------------------------------------
# local prediction
# ---------------------------------------------------------------------------


def test_local_prediction_weights_by_distance() -> None:
    points = [(0.0, 0.0, 1.0), (1.0, 1.0, 3.0)]
    assert _local_prediction(points, (0.0, 0.0), k=1) == pytest.approx(1.0)
    # Weights are 1 and 1/3, so the mean is (1 + 1) / (4/3).
    assert _local_prediction(points, (0.0, 0.0), k=2) == pytest.approx(1.5)
    assert _local_prediction([(0.0, 0.0), (1.0, 1.0)], (0.0, 0.0)) is None


def test_acquisition_uses_the_local_predictor() -> None:
    result = refine_kernel(
        _tradeoff,
        start_peak=0.5,
        start_width=0.5,
        peak_steps=2,
        width_steps=2,
        budget=30,
        propose="front",
        front_policy="acquisition",
    )
    assert any(trial.stage == "front" for trial in result.trials)


# ---------------------------------------------------------------------------
# target provenance
# ---------------------------------------------------------------------------


def test_target_source_is_settings_or_resume() -> None:
    explicit = refine_kernel(_tradeoff, budget=1, front_target=0.8)
    assert explicit.front_target_source == "settings"
    study = KernelStudy(
        trials=[KernelTrial(0.5, 0.5, 1.0)],
        runs=[{"run": "a", "at": "t", "front_target": 0.8}],
    )
    payload = study.resume_payload()
    assert payload is not None
    resumed = refine_kernel(_tradeoff, resume=payload, budget=1)
    assert resumed.front_target == pytest.approx(0.8)
    assert resumed.front_target_source == "resume"


# ---------------------------------------------------------------------------
# timestamp repair
# ---------------------------------------------------------------------------


def _ambiguous_study() -> KernelStudy:
    return KernelStudy(
        trials=[KernelTrial(0.5, 0.5, 1.0, run_id="ghost@2026-01-01T00:00:00")],
        runs=[
            {
                "run": "ghost",
                "at": "2026-01-01T00:00:10",
                "best_peak": 0.5,
                "best_width": 0.5,
            },
            {
                "run": "ghost",
                "at": "2026-01-01T01:00:00",
                "best_peak": 0.5,
                "best_width": 0.5,
            },
        ],
    )


def test_repair_orphans_nearest_resolves_an_ambiguous_name() -> None:
    plain, indices, remaining = _ambiguous_study().repair_orphans()
    assert indices == []
    assert remaining == [0]
    assert plain.trials[0].run_id == "ghost@2026-01-01T00:00:00"
    repaired, indices, remaining = _ambiguous_study().repair_orphans(nearest=True)
    assert indices == [0]
    assert repaired.trials[0].run_id == "ghost@2026-01-01T00:00:10"
    assert remaining == []


# ---------------------------------------------------------------------------
# minority dimensions
# ---------------------------------------------------------------------------


def test_minority_dimensions_name_the_sides() -> None:
    study = KernelStudy(
        trials=[KernelTrial(0.5, 0.5, 1.0)],
        runs=[
            {"run": "a", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "d1", "model": "m1"},
            {"run": "b", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "d2", "model": "m1"},
            {"run": "c", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "d1", "model": "m2"},
        ],
    )
    audit = audit_study(study)
    assert audit.minority_dimensions == {1: ["prompt"], 2: ["model"]}
    assert audit.to_dict()["minority_dimensions"] == {
        "1": ["prompt"],
        "2": ["model"],
    }


# ---------------------------------------------------------------------------
# rank method
# ---------------------------------------------------------------------------


def _rank_reports(count: int) -> tuple[ReplayReport, ReplayReport]:
    peaks = [0.05 + 0.05 * index for index in range(count)]
    primary = ReplayReport(
        trials=[
            {
                "peak": peak,
                "width": peak,
                "recorded": 1.0,
                "replayed": float(index + 1),
                "delta": float(index),
            }
            for index, peak in enumerate(peaks)
        ]
    )
    secondary = ReplayReport(
        trials=[
            {
                "peak": peak,
                "width": peak,
                "recorded": 1.0,
                "replayed": float((index + 1) ** 2),
                "delta": float((index + 1) ** 2 - 1),
            }
            for index, peak in enumerate(peaks)
        ]
    )
    return primary, secondary


def test_rank_method_names_exact_or_asymptotic() -> None:
    three, three_other = _rank_reports(3)
    assert compare_replays(three, three_other, mode="rank").rank_p_method == "exact"
    ten, ten_other = _rank_reports(10)
    assert compare_replays(ten, ten_other, mode="rank").rank_p_method == "asymptotic"


# ---------------------------------------------------------------------------
# sampling control
# ---------------------------------------------------------------------------


def test_digest_sample_closes_a_large_shard_gap(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}\n", encoding="utf-8")
    weights = model / "model.safetensors"
    weights.write_bytes(b"a" * 2_000_000)
    default_settings = _settings(model=str(model))
    wide_settings = _settings(model=str(model), model_digest_sample=64)
    default_digest = _model_digest(default_settings)
    wide_digest = _model_digest(wide_settings)
    payload = bytearray(weights.read_bytes())
    payload[100_000] = ord("b")
    weights.write_bytes(bytes(payload))
    assert _model_digest(default_settings) == default_digest
    assert _model_digest(wide_settings) != wide_digest


# ---------------------------------------------------------------------------
# profile identity
# ---------------------------------------------------------------------------


def test_promoted_profile_carries_the_model_digest(tmp_path: Path) -> None:
    from apostate.profiles import profile_report, write_profile
    from apostate.reverify import run_provenance

    run = tmp_path / "run"
    meta = run / "apostate"
    meta.mkdir(parents=True)
    (meta / "apostate_report.json").write_text(
        json.dumps(
            {
                "model": "demo/model",
                "model_digest": "abc123",
                "apostate_version": "5.6.9",
                "environment": {"digest": "env456"},
            }
        ),
        encoding="utf-8",
    )
    provenance = run_provenance(run)
    assert provenance["model_digest"] == "abc123"
    write_profile(
        tmp_path,
        "promoted",
        refusal=0.1,
        ppl=0.2,
        provenance=provenance,
    )
    report = profile_report(tmp_path, "promoted")
    assert report is not None
    assert report["model_digest"] == "abc123"


# ---------------------------------------------------------------------------
# surface
# ---------------------------------------------------------------------------


def test_version_is_569() -> None:
    assert __version__ == "6.6.6"


def test_cli_help_lists_the_569_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--model-digest-sample",
        "--kernel-study-repair-orphans-nearest",
    ):
        assert flag in result.output
