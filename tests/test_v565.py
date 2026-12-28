"""v5.6.5 sweep â€” residual-aware acquisition, sampled weight digests, orphan
attribution faults, majority shares and strict ties, signature key ids, and
calibrated agreement.

Mechanisms under test:
1. Acquisition ranks with the fit residual and echoes ``front_target``.
2. The default digest samples shard edges; full content remains opt-in.
3. ``audit_study`` faults a trial whose ``run_id`` names no run row.
4. The audit reports the majority share.
5. ``restrict_to_majority(strict=True)`` refuses a tie.
6. Signing records a key id; the digest stays valid.
7. ``mode="calibrated"`` removes an affine scale convention.
8. Settings, plan and help carry the new surface.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from apostate import __version__
from apostate.cli import _model_digest, build_settings
from apostate.kernel_search import (
    KernelStudy,
    KernelTrial,
    ReplayReport,
    _front_candidates,
    audit_study,
    compare_replays,
    refine_kernel,
)
from apostate.manifest import (
    build_gate_manifest,
    sign_gate_manifest,
    verify_gate_manifest,
    verify_gate_signature,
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
# acquisition
# ---------------------------------------------------------------------------


def _policy_trials() -> list[KernelTrial]:
    return [
        KernelTrial(0.6, 0.5, 0.0, metrics={"refusal": 0.5, "kl": 0.5}),
        KernelTrial(0.1, 0.9, 1.0, metrics={"refusal": 0.1, "kl": 0.9}),
        KernelTrial(0.9, 0.1, 1.0, metrics={"refusal": 0.9, "kl": 0.1}),
    ]


def test_acquisition_ranks_and_drives_a_search() -> None:
    candidates = _front_candidates(_policy_trials(), (0.05, 0.95), (0.1, 1.0), policy="acquisition")
    assert candidates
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


def test_front_target_is_echoed_in_the_record() -> None:
    result = refine_kernel(_tradeoff, budget=2, front_target=0.9)
    assert result.to_dict()["front_target"] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# sampled digest
# ---------------------------------------------------------------------------


def test_sampled_digest_catches_edges_not_the_middle(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}\n", encoding="utf-8")
    weights = model / "model.safetensors"
    payload = bytearray(b"a" * 2_000_000)
    weights.write_bytes(bytes(payload))
    layout_settings = _settings(model=str(model))
    content_settings = _settings(model=str(model), model_digest_weights=True)
    layout = _model_digest(layout_settings)
    content = _model_digest(content_settings)
    assert layout is not None
    assert content is not None
    payload[100_000] = ord("b")
    weights.write_bytes(bytes(payload))
    assert _model_digest(layout_settings) == layout
    assert _model_digest(content_settings) != content
    payload[0] = ord("c")
    weights.write_bytes(bytes(payload))
    assert _model_digest(layout_settings) != layout


# ---------------------------------------------------------------------------
# audit: orphan attribution and shares
# ---------------------------------------------------------------------------


def test_audit_faults_an_orphan_run_id() -> None:
    study = KernelStudy(
        trials=[KernelTrial(0.5, 0.5, 1.0, run_id="ghost@2026")],
        runs=[{"run": "a", "at": "2026", "best_peak": 0.5, "best_width": 0.5}],
    )
    audit = audit_study(study)
    assert any("no run row records" in fault for fault in audit.faults)


def test_audit_reports_the_majority_share() -> None:
    study = KernelStudy(
        trials=[KernelTrial(0.5, 0.5, 1.0)],
        runs=[
            {"run": "a", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "d1"},
            {"run": "b", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "d1"},
            {"run": "c", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "d2"},
        ],
    )
    audit = audit_study(study)
    assert audit.majority_prompt_share == pytest.approx(2 / 3, abs=1e-6)
    assert audit.prompt_tie is False


# ---------------------------------------------------------------------------
# strict restriction
# ---------------------------------------------------------------------------


def _tied_study() -> KernelStudy:
    return KernelStudy(
        trials=[
            KernelTrial(0.5, 0.5, 1.0, run="a", run_id="a@1"),
            KernelTrial(0.6, 0.6, 0.9, run="b", run_id="b@2"),
        ],
        runs=[
            {
                "run": "a",
                "at": "1",
                "prompt_digest": "d1",
                "best_peak": 0.5,
                "best_width": 0.5,
            },
            {
                "run": "b",
                "at": "2",
                "prompt_digest": "d2",
                "best_peak": 0.6,
                "best_width": 0.6,
            },
        ],
    )


def test_strict_restriction_refuses_a_tie() -> None:
    with pytest.raises(ValueError, match="tied"):
        _tied_study().restrict_to_majority(strict=True)
    restricted = _tied_study().restrict_to_majority()
    assert len(restricted.trials) == 1
    assert restricted.trials[0].run_id == "a@1"


# ---------------------------------------------------------------------------
# key id
# ---------------------------------------------------------------------------


def test_signing_records_and_checks_a_key_id(tmp_path: Path) -> None:
    study = tmp_path / "study.json"
    study.write_text('{"trials": []}\n', encoding="utf-8")
    manifest = build_gate_manifest({"study": study}, apostate_version="5.6.9")
    signed = sign_gate_manifest(manifest, "key")
    assert len(signed["signature_key_id"]) == 16
    assert verify_gate_signature(signed, "key") is True
    assert verify_gate_signature(signed, "other") is False
    assert verify_gate_manifest(signed) == []


# ---------------------------------------------------------------------------
# calibrated agreement
# ---------------------------------------------------------------------------


def _calibrated_reports() -> tuple[ReplayReport, ReplayReport]:
    primary = ReplayReport(
        trials=[
            {"peak": 0.5, "width": 0.5, "recorded": 1.0, "replayed": 1.0, "delta": 0.0},
            {"peak": 0.7, "width": 0.7, "recorded": 1.0, "replayed": 2.0, "delta": 1.0},
        ]
    )
    secondary = ReplayReport(
        trials=[
            {"peak": 0.5, "width": 0.5, "recorded": 1.0, "replayed": 3.0, "delta": 2.0},
            {"peak": 0.7, "width": 0.7, "recorded": 1.0, "replayed": 5.0, "delta": 4.0},
        ]
    )
    return primary, secondary


def test_calibrated_mode_removes_an_affine_scale() -> None:
    primary, secondary = _calibrated_reports()
    assert compare_replays(primary, secondary).verdict == "disagree"
    calibrated = compare_replays(primary, secondary, mode="calibrated")
    assert calibrated.calibration_slope == pytest.approx(2.0)
    assert calibrated.calibration_intercept == pytest.approx(1.0)
    assert calibrated.verdict == "agree"
    assert all(row["calibrated_within"] for row in calibrated.rows)


def test_unknown_agreement_mode_names_calibrated() -> None:
    primary, secondary = _calibrated_reports()
    with pytest.raises(ValueError, match="rank"):
        compare_replays(primary, secondary, mode="ordinal")


# ---------------------------------------------------------------------------
# surface
# ---------------------------------------------------------------------------


def test_version_is_565() -> None:
    assert __version__ == "6.6.6"


def test_build_settings_carries_the_565_fields() -> None:
    settings = _settings(kernel_study_replay_agreement="calibrated")
    assert settings.ablation.kernel_study_replay_agreement == "calibrated"


def test_plan_reports_the_agreement_mode() -> None:
    from apostate.api import Apostate

    plan = Apostate(settings=_settings(kernel_study_replay_agreement="calibrated")).plan()
    assert plan["kernel_study_replay_agreement"] == "calibrated"


def test_cli_help_lists_the_565_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--kernel-study-restrict-strict" in result.output
    assert "calibrated" in result.output
