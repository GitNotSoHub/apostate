"""v5.6.1 — the front proposal can explore instead of only approach, a study
binds the base model as well as the prompt set, the audit names runs that
disagree, and a gate manifest can be portable and checkpoint-aware.

Mechanisms under test:
1. ``_front_proposal`` honours its policy: nearest the incumbent versus
   farthest from measured shapes.
2. ``refine_kernel(front_policy=)`` accepts both policies and refuses others.
3. ``KernelStudy.conclude`` carries ``front_density``.
4. ``append_study``/``merge_studies`` bind the model; the record round-trips.
5. ``replay_study`` refuses a model mismatch, allows it on request, and reports
   one-sided claims as unknown.
6. ``audit_study`` faults run rows with different prompt sets and models.
7. Portable gate manifests refuse outside-root entries; checkpoint discovery
   binds the model manifest by role.
8. Version, settings, plan surface and CLI flags.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from apostate.cli import build_settings
from apostate.kernel_search import (
    KernelSearchResult,
    KernelStudy,
    KernelTrial,
    _front_proposal,
    append_study,
    audit_study,
    export_study,
    merge_studies,
    refine_kernel,
    replay_study,
)
from apostate.manifest import build_gate_manifest, verify_gate_manifest
from click.testing import CliRunner

_PEAK_BOUNDS = (0.05, 0.95)
_WIDTH_BOUNDS = (0.1, 1.0)


def _result(rows: list[tuple[float, float, float]]) -> KernelSearchResult:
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
    )


# ---------------------------------------------------------------------------
# front policy
# ---------------------------------------------------------------------------


def _policy_trials() -> list[KernelTrial]:
    return [
        KernelTrial(0.6, 0.5, 0.0, metrics={"refusal": 0.5, "kl": 0.5}),
        KernelTrial(0.1, 0.9, 1.0, metrics={"refusal": 0.1, "kl": 0.9}),
        KernelTrial(0.9, 0.1, 1.0, metrics={"refusal": 0.9, "kl": 0.1}),
    ]


def test_front_policy_incumbent_steps_nearest_the_incumbent() -> None:
    candidate = _front_proposal(_policy_trials(), _PEAK_BOUNDS, _WIDTH_BOUNDS, policy="incumbent")
    assert candidate == (pytest.approx(0.8), pytest.approx(0.2))


def test_front_policy_diverse_steps_farthest_from_measured() -> None:
    candidate = _front_proposal(_policy_trials(), _PEAK_BOUNDS, _WIDTH_BOUNDS, policy="diverse")
    assert candidate == (pytest.approx(0.2), pytest.approx(0.8))


def _tradeoff(peak: float, width: float) -> tuple[float, dict[str, float]]:
    score = (peak - 0.9) ** 2 + (width - 0.9) ** 2
    return score, {"refusal": float(peak), "kl": float(width)}


def test_refine_kernel_accepts_both_front_policies() -> None:
    for policy in ("incumbent", "diverse"):
        result = refine_kernel(
            _tradeoff,
            start_peak=0.5,
            start_width=0.5,
            peak_steps=2,
            width_steps=2,
            budget=40,
            propose="front",
            front_policy=policy,
        )
        assert any(trial.stage == "front" for trial in result.trials), policy


def test_refine_kernel_refuses_an_unknown_front_policy() -> None:
    with pytest.raises(ValueError, match="front_policy must be one of"):
        refine_kernel(_tradeoff, propose="front", front_policy="spiral")


# ---------------------------------------------------------------------------
# front density
# ---------------------------------------------------------------------------


def test_conclusion_reports_front_density() -> None:
    study = KernelStudy(
        trials=[
            KernelTrial(0.5, 0.5, 0.2, metrics={"refusal": 0.4, "kl": 0.1}),
            KernelTrial(0.6, 0.6, 0.1, metrics={"refusal": 0.5, "kl": 0.2}),
            KernelTrial(0.7, 0.7, 0.3, metrics={"refusal": 0.3, "kl": 0.05}),
        ]
    )
    conclusion = study.conclude()
    assert conclusion["front_size"] == 3
    assert conclusion["front_density"] == pytest.approx(1.0)


def test_conclusion_front_density_is_zero_without_metrics() -> None:
    conclusion = KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)]).conclude()
    assert conclusion["front_density"] == 0.0


# ---------------------------------------------------------------------------
# model binding
# ---------------------------------------------------------------------------


def test_append_study_binds_the_first_model(tmp_path: Path) -> None:
    path = tmp_path / "study.json"
    study = append_study(path, _result([(0.5, 0.5, 1.0)]), model="model-a")
    assert study.model == "model-a"
    assert study.runs[0]["model"] == "model-a"
    study = append_study(path, _result([(0.7, 0.7, 0.8)]), model="model-b")
    assert study.model == "model-a"
    assert study.runs[1]["model"] == "model-b"


def test_study_record_round_trips_the_model(tmp_path: Path) -> None:
    path = tmp_path / "study.json"
    append_study(path, _result([(0.5, 0.5, 1.0)]), model="model-a")
    restored = KernelStudy.from_dict(json.loads(path.read_text(encoding="utf-8")))
    assert restored.model == "model-a"


def test_merge_keeps_the_bases_model() -> None:
    base = KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)], model="model-a")
    incoming = KernelStudy(trials=[KernelTrial(0.7, 0.7, 0.8)], model="model-b")
    assert merge_studies(base, incoming).model == "model-a"
    assert merge_studies(KernelStudy(), incoming).model == "model-b"


# ---------------------------------------------------------------------------
# replay model gate
# ---------------------------------------------------------------------------


def _model_study() -> KernelStudy:
    return KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)], model="model-a")


def test_replay_refuses_a_model_mismatch_without_measuring() -> None:
    calls: list[float] = []

    def evaluate(peak: float, width: float) -> float:
        calls.append(peak)
        return 1.0

    report = replay_study(_model_study(), evaluate, model="model-b")
    assert report.verdict == "model-mismatch"
    assert report.model_match is False
    assert report.error is not None
    assert calls == []


def test_replay_measures_a_model_mismatch_when_allowed() -> None:
    report = replay_study(
        _model_study(),
        lambda peak, width: 1.0,
        model="model-b",
        allow_model_mismatch=True,
    )
    assert report.verdict == "match"
    assert report.model_match is False
    assert report.recorded_model == "model-a"
    assert report.current_model == "model-b"


def test_replay_matches_the_same_model() -> None:
    report = replay_study(_model_study(), lambda peak, width: 1.0, model="model-a")
    assert report.verdict == "match"
    assert report.model_match is True


def test_replay_with_one_sided_model_has_no_opinion() -> None:
    study = KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)])
    report = replay_study(study, lambda peak, width: 1.0, model="model-a")
    assert report.model_match is None
    assert report.verdict == "match"


# ---------------------------------------------------------------------------
# cross-row audit
# ---------------------------------------------------------------------------


def test_audit_faults_runs_on_different_prompt_sets_without_a_study_digest() -> None:
    study = KernelStudy(
        trials=[KernelTrial(0.5, 0.5, 1.0)],
        runs=[
            {"run": "a", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "d1"},
            {"run": "b", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "d2"},
        ],
    )
    audit = audit_study(study)
    assert any("different prompt sets" in fault for fault in audit.faults)


def test_audit_faults_runs_on_different_models() -> None:
    study = KernelStudy(
        trials=[KernelTrial(0.5, 0.5, 1.0)],
        runs=[
            {"run": "a", "best_peak": 0.5, "best_width": 0.5, "model": "m1"},
            {"run": "b", "best_peak": 0.5, "best_width": 0.5, "model": "m2"},
        ],
    )
    audit = audit_study(study)
    assert any("different models" in fault for fault in audit.faults)


# ---------------------------------------------------------------------------
# portable manifest
# ---------------------------------------------------------------------------


def _artifacts(root: Path) -> dict[str, Path]:
    study = root / "study.json"
    study.write_text('{"trials": []}\n', encoding="utf-8")
    return {"study": study}


def test_portable_manifest_has_no_absolute_entries(tmp_path: Path) -> None:
    manifest = build_gate_manifest(
        _artifacts(tmp_path), apostate_version="5.6.9", root=tmp_path, portable=True
    )
    assert manifest["portable"] is True
    assert manifest["outside_root"] == []
    assert manifest["entries"]["study"]["path"] == "study.json"
    assert verify_gate_manifest(manifest, root=tmp_path) == []


def test_portable_manifest_refuses_an_outside_entry(tmp_path: Path) -> None:
    entries = _artifacts(tmp_path)
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_text("weights\n", encoding="utf-8")
    entries["weights"] = outside
    with pytest.raises(ValueError, match="outside the manifest root"):
        build_gate_manifest(entries, apostate_version="5.6.9", root=tmp_path, portable=True)


def test_portable_manifest_needs_a_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs a root"):
        build_gate_manifest(_artifacts(tmp_path), apostate_version="5.6.9", portable=True)


# ---------------------------------------------------------------------------
# CLI composition
# ---------------------------------------------------------------------------


def test_cli_binds_the_checkpoint_manifest(tmp_path: Path) -> None:
    bundle = export_study(tmp_path / "study.json", KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)]))
    model_dir = tmp_path / "model"
    (model_dir / "apostate").mkdir(parents=True)
    (model_dir / "apostate" / "manifest.json").write_text("{}\n", encoding="utf-8")
    gate = tmp_path / "gate.json"
    root = tmp_path / "models"
    root.mkdir()
    from apostate.cli import cli

    written = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(bundle),
            "--gate-manifest-model",
            str(model_dir),
            "--gate-manifest-root",
            str(tmp_path),
            "--gate-manifest",
            str(gate),
            "--output-dir",
            str(root),
            "--json",
        ],
    )
    assert written.exit_code == 0, written.output
    payload = json.loads(written.output)["gate_manifest"]
    assert "checkpoint" in payload["entries"]
    verified = CliRunner().invoke(
        cli,
        [
            "--verify-gate-manifest",
            str(gate),
            "--gate-manifest-root",
            str(tmp_path),
            "--output-dir",
            str(root),
            "--json",
        ],
    )
    assert verified.exit_code == 0, verified.output


def test_cli_refuses_a_missing_checkpoint_manifest(tmp_path: Path) -> None:
    bundle = export_study(tmp_path / "study.json", KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)]))
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    root = tmp_path / "models"
    root.mkdir()
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(bundle),
            "--gate-manifest-model",
            str(model_dir),
            "--gate-manifest",
            str(tmp_path / "gate.json"),
            "--output-dir",
            str(root),
            "--json",
        ],
    )
    assert result.exit_code != 0
    assert "no checkpoint manifest" in result.output


def test_cli_portable_manifest_refuses_an_outside_artifact(tmp_path: Path) -> None:
    bundle = export_study(tmp_path / "study.json", KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)]))
    root = tmp_path / "root"
    root.mkdir()
    output = tmp_path / "models"
    output.mkdir()
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(bundle),
            "--gate-manifest-root",
            str(root),
            "--gate-manifest-portable",
            "--gate-manifest",
            str(tmp_path / "gate.json"),
            "--output-dir",
            str(output),
            "--json",
        ],
    )
    assert result.exit_code != 0
    assert "outside the manifest root" in result.output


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


def test_version_is_561() -> None:
    assert __version__ == "6.6.6"


def test_build_settings_carries_the_561_fields() -> None:
    settings = _settings(
        kernel_search_front_policy="diverse",
        kernel_study_replay_allow_model_mismatch=True,
    )
    assert settings.ablation.kernel_search_front_policy == "diverse"
    assert settings.ablation.kernel_study_replay_allow_model_mismatch is True


def test_build_settings_refuses_an_unknown_front_policy() -> None:
    import click

    with pytest.raises(click.UsageError, match="invalid configuration"):
        _settings(kernel_search_front_policy="spiral")


def test_plan_reports_the_561_fields() -> None:
    from apostate.api import Apostate

    plan = Apostate(
        settings=_settings(
            kernel_search_front_policy="diverse",
            kernel_study_replay_allow_model_mismatch=True,
        )
    ).plan()
    assert plan["kernel_search_front_policy"] == "diverse"
    assert plan["kernel_study_replay_allow_model_mismatch"] is True


def test_cli_help_lists_the_561_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--kernel-search-front-policy",
        "--kernel-study-replay-allow-model-mismatch",
        "--gate-manifest-model",
        "--gate-manifest-portable",
    ):
        assert flag in result.output
