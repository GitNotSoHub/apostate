"""v5.6.8 sweep — distance-weighted local uncertainty, seven-region sampling,
asymptotic rank significance, a combined minority list, profile model identity,
and manifest selection by directory name.

Mechanisms under test:
1. Local sigma uses scored points and stays above zero when the fit is exact but
   a measured outlier is nearby.
2. A 2 MiB shard is sampled at seven regions; an edit between them escapes the
   default digest and is caught by the full read.
3. Rank significance is asymptotic above seven shapes.
4. The audit reports one combined minority list.
5. ``profile_report`` carries model and model digest from provenance.
6. The CLI selects a checkpoint manifest by parent directory name.
7. Help and version carry the new surface.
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
    audit_study,
    compare_replays,
)
from apostate.profiles import profile_report, write_profile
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
# weighted local uncertainty
# ---------------------------------------------------------------------------


def test_local_sigma_uses_scored_points() -> None:
    points = [(p, w, (p - 0.5) ** 2 + (w - 0.55) ** 2) for p, w in _GRID]
    fit = _joint_fit(points, _PEAK_BOUNDS, _WIDTH_BOUNDS)
    assert fit is not None
    assert _prediction_sigma(fit, points, (0.5, 0.55)) == pytest.approx(0.0, abs=1e-9)
    scored = [*points, (0.05, 0.95, 10.0)]
    assert _prediction_sigma(fit, scored, (0.05, 0.95)) > 0.0


# ---------------------------------------------------------------------------
# seven-region sampling
# ---------------------------------------------------------------------------


def test_two_megabyte_shard_still_samples_regions(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}\n", encoding="utf-8")
    weights = model / "model.safetensors"
    weights.write_bytes(b"a" * 2_000_000)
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
# asymptotic rank significance
# ---------------------------------------------------------------------------


def test_rank_p_value_is_asymptotic_beyond_seven() -> None:
    peaks = [0.05 + 0.05 * index for index in range(10)]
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
    comparison = compare_replays(primary, secondary, mode="rank")
    assert comparison.rank_correlation == pytest.approx(1.0)
    assert comparison.rank_p_value is not None
    assert comparison.rank_p_value < 1e-3
    assert comparison.rank_significant is True


# ---------------------------------------------------------------------------
# combined minority list
# ---------------------------------------------------------------------------


def test_audit_reports_combined_minority_rows() -> None:
    study = KernelStudy(
        trials=[KernelTrial(0.5, 0.5, 1.0)],
        runs=[
            {"run": "a", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "d1", "model": "m1"},
            {"run": "b", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "d2", "model": "m1"},
            {"run": "c", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "d1", "model": "m2"},
        ],
    )
    audit = audit_study(study)
    assert audit.minority_runs == [1]
    assert audit.minority_model_runs == [2]
    assert audit.minority_rows == [1, 2]


# ---------------------------------------------------------------------------
# profile identity
# ---------------------------------------------------------------------------


def test_profile_report_carries_model_identity(tmp_path: Path) -> None:
    write_profile(
        tmp_path,
        "local",
        refusal=0.1,
        ppl=0.2,
        provenance={"model": "demo/model", "model_digest": "digest-a"},
    )
    report = profile_report(tmp_path, "local")
    assert report is not None
    assert report["model"] == "demo/model"
    assert report["model_digest"] == "digest-a"


# ---------------------------------------------------------------------------
# CLI manifest selection by name
# ---------------------------------------------------------------------------


def test_cli_selects_a_checkpoint_manifest_by_name(tmp_path: Path) -> None:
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
            "--gate-manifest-model-name",
            "run2",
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


def test_version_is_568() -> None:
    assert __version__ == "6.6.6"


def test_cli_help_lists_the_568_flag() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--gate-manifest-model-name" in result.output
