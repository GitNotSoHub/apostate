"""v5.6.7 sweep â€” local-residual uncertainty, whole-shard sampling, orphan
repair, per-dimension majority thresholds, exact rank significance, resume
targets, and manifest index selection.

Mechanisms under test:
1. ``_prediction_sigma`` combines leverage with a local residual.
2. Small shards hash whole; large shards still sample three regions.
3. ``repair_orphans`` reattaches an unambiguous name match.
4. Per-dimension share thresholds override the global threshold.
5. Rank mode reports an exact permutation p-value.
6. A resumed search inherits the study's coverage target.
7. The CLI selects a checkpoint manifest by index.
8. Help and version carry the new surface.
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
    _joint_fit,
    _prediction_sigma,
    compare_replays,
    refine_kernel,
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


# ---------------------------------------------------------------------------
# local-residual uncertainty
# ---------------------------------------------------------------------------


def test_prediction_sigma_uses_the_local_residual() -> None:
    points = [(p, w, (p - 0.5) ** 2 + (w - 0.55) ** 2) for p, w in _GRID]
    fit = _joint_fit(points, _PEAK_BOUNDS, _WIDTH_BOUNDS)
    assert fit is not None
    scored = [*points, (0.05, 0.95, 10.0)]
    near = _prediction_sigma(fit, scored, (0.05, 0.95))
    far = _prediction_sigma(fit, scored, (0.5, 0.55))
    assert near > 0.1
    assert far < near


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


def test_small_shards_hash_whole(tmp_path: Path) -> None:
    model, weights = _model_tree(tmp_path, 250_000)
    settings = _settings(model=str(model))
    baseline = _model_digest(settings)
    payload = bytearray(weights.read_bytes())
    payload[100_000] = ord("b")
    weights.write_bytes(bytes(payload))
    assert _model_digest(settings) != baseline


def test_large_shards_still_sample_three_regions(tmp_path: Path) -> None:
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


def test_repair_orphans_reattaches_an_unambiguous_name() -> None:
    study = KernelStudy(
        trials=[KernelTrial(0.5, 0.5, 1.0, run_id="ghost@old")],
        runs=[{"run": "ghost", "at": "new", "best_peak": 0.5, "best_width": 0.5}],
    )
    repaired, indices, remaining = study.repair_orphans()
    assert indices == [0]
    assert repaired.trials[0].run_id == "ghost@new"
    assert remaining == []


def test_repair_orphans_leaves_an_ambiguous_name_alone() -> None:
    study = KernelStudy(
        trials=[KernelTrial(0.5, 0.5, 1.0, run_id="ghost@old")],
        runs=[
            {"run": "ghost", "at": "a", "best_peak": 0.5, "best_width": 0.5},
            {"run": "ghost", "at": "b", "best_peak": 0.5, "best_width": 0.5},
        ],
    )
    repaired, indices, remaining = study.repair_orphans()
    assert indices == []
    assert repaired.trials[0].run_id == "ghost@old"
    assert remaining == [0]


# ---------------------------------------------------------------------------
# per-dimension shares
# ---------------------------------------------------------------------------


def _share_study() -> KernelStudy:
    return KernelStudy(
        runs=[
            {"run": "a", "prompt_digest": "d1", "model": "m1"},
            {"run": "b", "prompt_digest": "d1", "model": "m1"},
            {"run": "c", "prompt_digest": "d2", "model": "m1"},
        ]
    )


def test_per_dimension_thresholds_override_the_global() -> None:
    with pytest.raises(ValueError, match="prompt share"):
        _share_study().restrict_to_majority(minimum_prompt_share=0.8)
    restricted = _share_study().restrict_to_majority(minimum_model_share=0.8)
    assert [row["run"] for row in restricted.runs] == ["a", "b"]


# ---------------------------------------------------------------------------
# rank significance
# ---------------------------------------------------------------------------


def _rank_reports(count: int) -> tuple[ReplayReport, ReplayReport]:
    peaks = [0.05 + 0.1 * index for index in range(count)]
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


def test_rank_p_value_is_exact_for_small_samples() -> None:
    three, three_other = _rank_reports(3)
    small = compare_replays(three, three_other, mode="rank")
    assert small.rank_correlation == pytest.approx(1.0)
    # Two-sided: the reverse permutation also reaches |rho| = 1, so 2 / 6.
    assert small.rank_p_value == pytest.approx(1 / 3, abs=1e-6)
    assert small.rank_significant is False

    five, five_other = _rank_reports(5)
    large = compare_replays(five, five_other, mode="rank")
    assert large.rank_p_value == pytest.approx(1 / 60, abs=1e-6)
    assert large.rank_significant is True


# ---------------------------------------------------------------------------
# resume target
# ---------------------------------------------------------------------------


def test_resume_payload_carries_the_coverage_target() -> None:
    study = KernelStudy(
        trials=[KernelTrial(0.5, 0.5, 1.0)],
        runs=[{"run": "a", "at": "t", "front_target": 0.8}],
    )
    payload = study.resume_payload()
    assert payload is not None
    assert payload["front_target"] == pytest.approx(0.8)
    result = refine_kernel(lambda peak, width: 1.0, resume=payload, budget=1)
    assert result.front_target == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_selects_a_checkpoint_manifest_by_index(tmp_path: Path) -> None:
    from apostate.cli import cli

    root = tmp_path / "root"
    root.mkdir()
    study = root / "study.json"
    study.write_text('{"trials": []}\n', encoding="utf-8")
    model = tmp_path / "model"
    for name in ("run1", "run2"):
        candidate = model / name / "manifest.json"
        candidate.parent.mkdir(parents=True)
        candidate.write_text("{}\n", encoding="utf-8")
    gate = tmp_path / "gate.json"
    output = tmp_path / "models"
    output.mkdir()
    written = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(study),
            "--gate-manifest-model",
            str(model),
            "--gate-manifest-model-index",
            "1",
            "--gate-manifest-root",
            str(root),
            "--gate-manifest",
            str(gate),
            "--output-dir",
            str(output),
            "--json",
        ],
    )
    assert written.exit_code == 0, written.output
    stored = json.loads(gate.read_text(encoding="utf-8"))
    chosen = Path(stored["entries"]["checkpoint"]["path"])
    assert chosen.parent.name == "run2"


# ---------------------------------------------------------------------------
# surface
# ---------------------------------------------------------------------------


def test_version_is_567() -> None:
    assert __version__ == "6.6.6"


def test_cli_help_lists_the_567_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--kernel-study-restrict-min-prompt-share",
        "--kernel-study-restrict-min-model-share",
        "--kernel-study-repair-orphans",
        "--gate-manifest-model-index",
    ):
        assert flag in result.output
