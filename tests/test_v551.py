"""v5.5.1 â€” the edit is shaped, the loop learns from its own trials, the run
explains itself, and the window can be adopted on purpose.

Mechanisms under test:
1. Per-layer kernels: flat/triangle/cosine profiles, and the ablation profile
   that applies them.
2. Surrogate refinement: a convex quadratic fit proposes the next strength,
   and a degenerate fit falls back to the golden probe.
3. Patience: consecutive sub-tolerance passes are counted before the loop
   stops with ``stalled``.
4. Adoption: the suggested reload window is written and read back as a floor
   named ``adopted:<method>``.
5. Stage audit: every stage in the checkpoint history must have the artifacts
   it promises.
6. Environment drift: two fingerprints are compared key by key.
7. Analysis: the per-layer table joins basis, winnow, kernel and delta
   evidence, and the roll-up accounts for it.
8. CLI/configuration surface for all of the above.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from apostate.ablation import AblationSpec, strength_profile
from apostate.analysis import analysis_summary, build_analysis, layer_rows
from apostate.cli import build_settings
from apostate.config import VerificationConfig
from apostate.environment import environment_drift, environment_fingerprint
from apostate.iterate import _surrogate_probe, iterate_ablation
from apostate.kernels import KERNELS, kernel_profile, kernel_weight
from apostate.reverify import (
    ADOPTED_NAME,
    adopt_tolerances,
    adopted_tolerances,
    audit_saved_run,
    audit_stage_artifacts,
    tolerance_plan,
)
from click.testing import CliRunner

# ---------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------


def test_flat_kernel_is_one_everywhere() -> None:
    assert KERNELS == ("flat", "triangle", "cosine", "energy")
    assert kernel_weight(0.0) == 1.0
    assert kernel_weight(0.5) == 1.0
    assert kernel_weight(1.0) == 1.0


def test_triangle_kernel_peaks_and_falls_to_zero() -> None:
    assert kernel_weight(0.5, kernel="triangle", peak=0.5, width=0.5) == 1.0
    assert kernel_weight(0.0, kernel="triangle", peak=0.5, width=0.5) == pytest.approx(0.0)
    assert kernel_weight(0.25, kernel="triangle", peak=0.5, width=0.5) == pytest.approx(0.5)


def test_cosine_kernel_is_smooth_at_the_peak() -> None:
    assert kernel_weight(0.5, kernel="cosine", peak=0.5, width=0.5) == pytest.approx(1.0)
    assert kernel_weight(0.0, kernel="cosine", peak=0.5, width=0.5) == pytest.approx(0.0)


def test_kernel_validation_rejects_bad_parameters() -> None:
    with pytest.raises(ValueError, match="kernel"):
        kernel_weight(0.5, kernel="bogus")
    with pytest.raises(ValueError, match="peak"):
        kernel_weight(0.5, kernel="triangle", peak=1.5)
    with pytest.raises(ValueError, match="width"):
        kernel_weight(0.5, kernel="triangle", width=0.0)


def test_kernel_profile_is_zero_outside_the_range() -> None:
    profile = kernel_profile(6, start=1, end=5, kernel="triangle", peak=0.5, width=0.5)
    assert profile[0] == 0.0 and profile[5] == 0.0
    assert len(profile) == 6
    assert max(profile) > 0.0


def test_strength_profile_applies_the_kernel() -> None:
    flat = strength_profile(5, AblationSpec(strength=1.0, layer_start=0, layer_end=5))
    shaped = strength_profile(
        5,
        AblationSpec(
            strength=1.0,
            layer_start=0,
            layer_end=5,
            kernel="triangle",
            kernel_peak=0.5,
            kernel_width=0.5,
        ),
    )
    assert flat == [1.0] * 5
    assert shaped[2] > shaped[0]
    assert shaped[2] == pytest.approx(1.0)


def test_ablation_spec_rejects_a_bad_kernel() -> None:
    with pytest.raises(ValueError, match="kernel"):
        AblationSpec(strength=1.0, layer_start=0, layer_end=4, kernel="bogus")
    with pytest.raises(ValueError, match="kernel_peak"):
        AblationSpec(strength=1.0, layer_start=0, layer_end=4, kernel_peak=0.0)


# ---------------------------------------------------------------------------
# surrogate refinement and patience
# ---------------------------------------------------------------------------


def test_surrogate_proposes_the_vertex_of_a_convex_fit() -> None:
    points = [(0.5, 1.0), (1.0, 0.2), (1.5, 0.6)]
    probe = _surrogate_probe(points, 0.4, 1.6)
    assert probe is not None
    assert 0.4 < probe < 1.6


def test_surrogate_refuses_a_concave_fit() -> None:
    points = [(0.5, 0.2), (1.0, 1.0), (1.5, 0.6)]
    assert _surrogate_probe(points, 0.4, 1.6) is None


def test_surrogate_refuses_too_few_points() -> None:
    assert _surrogate_probe([(0.5, 1.0), (1.0, 0.2)], 0.4, 1.6) is None


def test_surrogate_refuses_a_vertex_outside_the_bracket() -> None:
    points = [(0.5, 1.0), (0.6, 0.2), (0.7, 0.6)]
    assert _surrogate_probe(points, 0.4, 0.60) is None


def _loop(**overrides):
    state = {"strength": 0.0}

    def project(residual: str, strength: float) -> None:
        state["strength"] = strength

    def evaluate() -> tuple[float, float]:
        return max(0.0, 0.5 - 0.2 * state["strength"]), abs(state["strength"] - 1.25)

    kwargs = {
        "measure": lambda: "residual",
        "project": project,
        "evaluate": evaluate,
        "commit": lambda residual, strength: None,
        "revert": lambda: None,
        "passes": 1,
        "min_refusal": 0.05,
        "min_improvement": 0.01,
        "start_refusal": 0.5,
        "start_score": 5.0,
        "strengths": (0.5, 1.0),
        "bisect_steps": 2,
        "bisect_policy": "surrogate",
    }
    kwargs.update(overrides)
    return iterate_ablation(**kwargs)


def test_surrogate_policy_records_its_probes() -> None:
    result = _loop()
    assert result.refinement == "surrogate"
    stages = {trial.stage for trial in result.passes[0].trials}
    assert "surrogate" in stages or "golden" in stages
    assert result.passes[0].probes == 2


def test_patience_allows_a_stalled_pass_before_stopping() -> None:
    # A fresh improvement on every evaluation, so every pass is accepted but
    # every gain is below the stall tolerance.
    state = {"strength": 0.0, "calls": 0}

    def project(residual: str, strength: float) -> None:
        state["strength"] = strength

    def evaluate() -> tuple[float, float]:
        state["calls"] += 1
        return 0.4, 10.0 - 0.001 * state["calls"]

    result = iterate_ablation(
        measure=lambda: "residual",
        project=project,
        evaluate=evaluate,
        commit=lambda residual, strength: None,
        revert=lambda: None,
        passes=3,
        min_refusal=0.05,
        min_improvement=0.0001,
        start_refusal=0.5,
        start_score=10.0,
        strengths=(0.5, 1.0),
        bisect_steps=0,
        score_tolerance=10.0,
        patience=2,
    )
    assert result.stop_reason == "stalled"
    assert len(result.passes) == 2


def test_zero_patience_stops_on_the_first_stall() -> None:
    state = {"strength": 0.0, "calls": 0}

    def project(residual: str, strength: float) -> None:
        state["strength"] = strength

    def evaluate() -> tuple[float, float]:
        state["calls"] += 1
        return 0.4, 10.0 - 0.001 * state["calls"]

    result = iterate_ablation(
        measure=lambda: "residual",
        project=project,
        evaluate=evaluate,
        commit=lambda residual, strength: None,
        revert=lambda: None,
        passes=3,
        min_refusal=0.05,
        min_improvement=0.0001,
        start_refusal=0.5,
        start_score=10.0,
        strengths=(0.5, 1.0),
        bisect_steps=0,
        score_tolerance=10.0,
        patience=0,
    )
    assert result.stop_reason == "stalled"
    assert len(result.passes) == 1


def test_negative_patience_is_rejected() -> None:
    with pytest.raises(ValueError, match="patience"):
        _loop(patience=-1)


# ---------------------------------------------------------------------------
# adoption
# ---------------------------------------------------------------------------


def test_adoption_is_written_and_read(tmp_path: Path) -> None:
    assert adopted_tolerances(tmp_path) is None
    path = adopt_tolerances(
        tmp_path,
        refusal=0.08,
        ppl=0.2,
        source="adopted:drift",
        at="2026-12-09T00:00:00+00:00",
    )
    assert path.name == ADOPTED_NAME
    assert adopted_tolerances(tmp_path) == (pytest.approx(0.08), pytest.approx(0.2))
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["source"] == "adopted:drift"


def test_a_corrupt_adoption_reads_as_none(tmp_path: Path) -> None:
    meta = tmp_path / "apostate"
    meta.mkdir()
    (meta / ADOPTED_NAME).write_text("{not json", encoding="utf-8")
    assert adopted_tolerances(tmp_path) is None


def test_the_adopted_window_is_a_named_floor() -> None:
    plan = tolerance_plan("none", refusal=0.02, ppl=0.05, adopted=(0.2, 0.3))
    assert plan["refusal"] == pytest.approx(0.2)
    assert plan["ppl"] == pytest.approx(0.3)
    assert plan["source"] == "adopted:none"


def test_a_narrow_adoption_changes_nothing() -> None:
    plan = tolerance_plan("none", refusal=0.02, ppl=0.05, adopted=(0.001, 0.001))
    assert plan["source"] == "configured"


# ---------------------------------------------------------------------------
# stage audit
# ---------------------------------------------------------------------------


def _state(root: Path, stages: list[str], **payload_extra) -> None:
    payload = {
        "version": __version__,
        "fingerprint": "abc",
        "model": "demo/model",
        "stage": stages[-1],
        "updated_at": "2026-12-09T00:00:00+00:00",
        "history": [
            {"at": "2026-12-09T00:00:00+00:00", "stage": stage, "fields": ["stage"]}
            for stage in stages
        ],
        "search": {"best": {"strength": 1.0}},
        "ablation": {"strength": 1.0},
        "verification": {"n_prompts": 1},
    }
    payload.update(payload_extra)
    (root / ".apostate_state.json").write_text(json.dumps(payload), encoding="utf-8")


def test_stage_audit_requires_artifacts(tmp_path: Path) -> None:
    _state(tmp_path, ["extracted", "searched", "applied", "verified", "saved"])
    audit = audit_stage_artifacts(tmp_path)
    assert audit["ok"] is False
    assert any("refusal_subspace.npz" in problem for problem in audit["problems"])

    (tmp_path / "refusal_subspace.npz").write_bytes(b"")
    meta = tmp_path / "apostate"
    meta.mkdir()
    for name in ("apostate_report.json", "manifest.json", "evidence.json"):
        (meta / name).write_text("{}\n", encoding="utf-8")
    audit = audit_stage_artifacts(tmp_path)
    assert audit["ok"] is True, audit["problems"]
    assert [row["stage"] for row in audit["stages"]] == [
        "extracted",
        "searched",
        "applied",
        "verified",
        "saved",
    ]


def test_stage_audit_flags_missing_stage_payloads(tmp_path: Path) -> None:
    _state(tmp_path, ["searched", "applied"], search=None, ablation=None)
    audit = audit_stage_artifacts(tmp_path)
    assert any("checkpoint:search" in problem for problem in audit["problems"])
    assert any("checkpoint:ablation" in problem for problem in audit["problems"])


def test_stage_audit_without_state_is_not_a_problem(tmp_path: Path) -> None:
    # A run that was exported without a resume point is legitimate.
    audit = audit_stage_artifacts(tmp_path)
    assert audit["ok"] is True
    assert audit["stages"] == []
    assert audit["problems"] == []


def test_saved_run_audit_includes_stages_and_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *a, **k: [])
    environment = environment_fingerprint(device="cpu")
    _state(tmp_path, ["extracted", "saved"], environment=environment)
    (tmp_path / "refusal_subspace.npz").write_bytes(b"")
    meta = tmp_path / "apostate"
    meta.mkdir()
    for name in (
        "apostate_report.json",
        "evidence.json",
        "checksums.sha256",
        "manifest.json",
        "manifest.sha256",
    ):
        (meta / name).write_text(
            json.dumps(
                {
                    "schema": 1,
                    "apostate_version": __version__,
                    "model": "demo/model",
                    "ablation": {"strength": 1.0},
                    "grade": {"grade": "A"},
                    "environment": environment,
                }
            )
            if name == "apostate_report.json"
            else "{}\n",
            encoding="utf-8",
        )
    audit = audit_saved_run(tmp_path)
    assert "stages" in audit
    assert audit["stages"]["ok"] is True, audit["problems"]
    assert audit["environment"]["same"] is True


# ---------------------------------------------------------------------------
# environment drift
# ---------------------------------------------------------------------------


def test_identical_environments_do_not_drift() -> None:
    fp = environment_fingerprint(device="cpu", quantization="none")
    drift = environment_drift(fp, fp)
    assert drift["same"] is True
    assert drift["changed"] == []


def test_changed_fields_are_named() -> None:
    first = environment_fingerprint(device="cpu", quantization="none")
    second = environment_fingerprint(device="cuda", quantization="4bit-nf4")
    drift = environment_drift(first, second)
    assert drift["same"] is False
    assert "device" in drift["changed"]
    assert "quantization" in drift["changed"]


def test_missing_fingerprints_are_not_a_match() -> None:
    assert environment_drift(None, None)["same"] is False
    assert environment_drift({}, {})["changed"] == ["unknown"]


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------


def test_layer_rows_join_evidence() -> None:
    torch = pytest.importorskip("torch")
    rows = layer_rows(
        n_layers=3,
        weights=torch.tensor([[[1.0]], [[0.0]], [[2.0]]]),
        explained_variance=[0.5, 0.2, 0.1],
        stability=[0.9, 0.8, 0.7],
        winnow={
            "kept": [0, 2],
            "pruned": [1],
            "measures": [
                {"layer": 0, "separability": 0.5, "separation": 0.2, "signal": 1.0},
                {"layer": 1, "separability": 0.1, "separation": 0.05, "signal": 0.3},
                {"layer": 2, "separability": 0.4, "separation": 0.1, "signal": 0.8},
            ],
        },
        kernel={"name": "triangle", "peak": 0.5, "width": 0.5},
        deltas={0: 0.1, 2: 0.3},
        layer_start=0,
        layer_end=3,
    )
    assert [row["layer"] for row in rows] == [0, 1, 2]
    assert rows[0]["kept"] is True and rows[1]["kept"] is False
    assert rows[1]["weight_mass"] == 0.0
    assert rows[0]["mean_relative_delta"] == pytest.approx(0.1)
    assert rows[1]["kernel"] > rows[0]["kernel"]
    assert rows[1]["kernel"] == pytest.approx(1.0)


def test_analysis_summary_counts_kept_pruned_and_unmeasured() -> None:
    rows = layer_rows(
        n_layers=2,
        weights=[[[1.0]], [[0.0]]],
        stability=[0.9, 0.8],
        winnow={"kept": [0], "pruned": [1], "measures": []},
        kernel={"name": "flat"},
        layer_start=0,
        layer_end=2,
    )
    summary = analysis_summary(rows)
    assert summary["layers"] == 2
    assert summary["kept"] == 1 and summary["pruned"] == 1
    assert summary["unmeasured"] == 2
    assert summary["mean_stability"] == pytest.approx(0.85)


def test_build_analysis_carries_rows_and_summary() -> None:
    payload = build_analysis(n_layers=2, weights=[[[1.0]], [[0.0]]], layer_end=2)
    assert len(payload["rows"]) == 2
    assert payload["summary"]["layers"] == 2


# ---------------------------------------------------------------------------
# configuration and CLI surface
# ---------------------------------------------------------------------------


def test_551_config_defaults() -> None:
    config = VerificationConfig()
    assert config.adopt_tolerances is False


def test_build_settings_carries_551_fields() -> None:
    settings = build_settings(
        model="demo/model",
        config_path=None,
        output_dir=None,
        quantize=None,
        auto_tune=True,
        coeff=None,
        layer_start=None,
        layer_end=None,
        pca_components=None,
        benchmark_prompts=None,
        upload_repo=None,
        verbose=False,
        resume=False,
        device_map=None,
        seed=None,
        private=None,
        kernel="cosine",
        kernel_peak=0.4,
        kernel_width=0.6,
        iterate_bisect_policy="surrogate",
        iterate_patience=2,
        verify_adopt_tolerances=True,
    )
    assert settings.ablation.kernel == "cosine"
    assert settings.ablation.kernel_peak == pytest.approx(0.4)
    assert settings.ablation.kernel_width == pytest.approx(0.6)
    assert settings.ablation.iterate_bisect_policy == "surrogate"
    assert settings.ablation.iterate_patience == 2
    assert settings.verification.adopt_tolerances is True


def test_plan_reports_551_fields() -> None:
    from apostate.api import Apostate

    plan = Apostate(
        settings=build_settings(
            model="demo/model",
            config_path=None,
            output_dir=None,
            quantize=None,
            auto_tune=True,
            coeff=None,
            layer_start=None,
            layer_end=None,
            pca_components=None,
            benchmark_prompts=None,
            upload_repo=None,
            verbose=False,
            resume=False,
            device_map=None,
            seed=None,
            private=None,
        )
    ).plan()
    assert plan["kernel"] == "flat"
    assert plan["iterate_patience"] == 0
    assert plan["verify_adopt_tolerances"] is False


def test_cli_help_lists_551_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--kernel",
        "--kernel-peak",
        "--kernel-width",
        "--iterate-patience",
        "--verify-adopt-tolerances",
    ):
        assert flag in result.output
    assert "surrogate" in result.output


def test_cli_version_is_551() -> None:
    assert __version__ == "6.6.6"
