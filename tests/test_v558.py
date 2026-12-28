"""v5.5.8 — trials carry the components behind their score, a study exports its
Pareto front, replay refuses a different question, an independent scorer
re-measures the same shapes, and the artifact checks collapse into one verdict.

Mechanisms under test:
1. ``KernelTrial.metrics`` serialises and ``refine_kernel`` records both the
   bare-score and ``(score, metrics)`` evaluator forms.
2. ``pareto_front`` keeps the non-dominated shapes and refuses to guess a
   missing component.
3. ``KernelStudy.conclude`` carries ``front`` and ``front_keys``; the bundle is
   schema 3 and adds ``prompt_digest``.
4. ``append_study`` records the prompt digest at study and run level; merge
   keeps the base's question.
5. ``replay_study`` matches, refuses or allows a prompt-set mismatch.
6. ``compare_replays`` reports agreement across two scorers.
7. ``StudyAudit`` counts metric-carrying trials and faults a non-finite metric.
8. Preflight composes audit and profile checks under one verdict.
9. Version, settings, plan surface and CLI flags.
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
    ReplayReport,
    append_study,
    audit_study,
    compare_replays,
    export_study,
    import_study,
    merge_studies,
    pareto_front,
    refine_kernel,
    replay_study,
)
from click.testing import CliRunner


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
# trials carry their components
# ---------------------------------------------------------------------------


def test_trial_serialises_metrics_only_when_present() -> None:
    plain = KernelTrial(0.5, 0.5, 1.0).to_dict()
    assert "metrics" not in plain
    measured = KernelTrial(0.5, 0.5, 1.0, metrics={"kl": 0.2, "refusal": 0.1}).to_dict()
    assert measured["metrics"] == {"kl": 0.2, "refusal": 0.1}


def test_refine_kernel_records_metrics_from_a_tuple_evaluator() -> None:
    def evaluate(peak: float, width: float) -> tuple[float, dict[str, float]]:
        return (peak - 0.6) ** 2 + (width - 0.5) ** 2, {
            "refusal": float(peak),
            "kl": 1.0 - float(width),
        }

    result = refine_kernel(
        evaluate,
        start_peak=0.5,
        start_width=0.5,
        peak_steps=2,
        width_steps=2,
        budget=8,
    )
    assert result.trials
    assert all(trial.metrics for trial in result.trials)
    assert result.trials[0].metrics.keys() == {"refusal", "kl"}
    assert result.to_dict()["trials"][0]["metrics"]["refusal"] == pytest.approx(0.5)


def test_refine_kernel_still_accepts_a_bare_score() -> None:
    result = refine_kernel(
        lambda peak, width: (peak - 0.6) ** 2,
        start_peak=0.5,
        start_width=0.5,
        budget=3,
    )
    assert result.trials
    assert all(not trial.metrics for trial in result.trials)
    assert result.best_score < result.start_score


# ---------------------------------------------------------------------------
# pareto front
# ---------------------------------------------------------------------------


def _front_trials() -> list[KernelTrial]:
    return [
        KernelTrial(0.5, 0.5, 0.20, metrics={"refusal": 0.40, "kl": 0.10}),
        KernelTrial(0.6, 0.6, 0.10, metrics={"refusal": 0.50, "kl": 0.20}),
        KernelTrial(0.7, 0.7, 0.30, metrics={"refusal": 0.30, "kl": 0.05}),
        KernelTrial(0.4, 0.4, 0.35, metrics={"refusal": 0.60, "kl": 0.30}),
        KernelTrial(0.8, 0.8, 0.05, metrics={"refusal": 0.10}),
    ]


def test_pareto_front_keeps_only_non_dominated_shapes() -> None:
    front = pareto_front(_front_trials())
    assert [(trial.peak, trial.width) for trial in front] == [(0.6, 0.6), (0.5, 0.5), (0.7, 0.7)]


def test_pareto_front_excludes_a_trial_missing_a_component() -> None:
    front = pareto_front(_front_trials())
    assert all("refusal" in trial.metrics and "kl" in trial.metrics for trial in front)


def test_pareto_front_dedupes_a_shape_and_keeps_its_best_score() -> None:
    trials = [
        KernelTrial(0.5, 0.5, 0.9, metrics={"refusal": 0.4, "kl": 0.1}),
        KernelTrial(0.5, 0.5, 0.2, metrics={"refusal": 0.4, "kl": 0.1}),
    ]
    front = pareto_front(trials)
    assert len(front) == 1
    assert front[0].score == pytest.approx(0.2)


def test_pareto_front_needs_keys() -> None:
    assert pareto_front(_front_trials(), keys=()) == []


def test_conclusion_reports_the_front_and_its_keys() -> None:
    study = KernelStudy(trials=_front_trials()[:4])
    conclusion = study.conclude()
    assert conclusion["front_keys"] == ["kl", "refusal"]
    assert len(conclusion["front"]) == 3
    assert conclusion["front"][0]["score"] == pytest.approx(0.10)


def test_conclusion_of_a_study_without_metrics_has_an_empty_front() -> None:
    study = KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0), KernelTrial(0.6, 0.6, 0.9)])
    conclusion = study.conclude()
    assert conclusion["front"] == []
    assert conclusion["front_keys"] == []


# ---------------------------------------------------------------------------
# schema 3, prompt digest
# ---------------------------------------------------------------------------


def test_bundle_is_schema_three_and_carries_the_digest(tmp_path: Path) -> None:
    study = KernelStudy(trials=_front_trials(), prompt_digest="prompts-a")
    path = export_study(tmp_path / "bundle.json", study)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == 3
    assert payload["study"]["prompt_digest"] == "prompts-a"
    assert payload["conclusion"]["front"]


def test_bundle_round_trips_the_digest_and_metrics(tmp_path: Path) -> None:
    study = KernelStudy(trials=_front_trials(), prompt_digest="prompts-a")
    path = export_study(tmp_path / "bundle.json", study)
    restored = import_study(path)
    assert restored is not None
    assert restored.prompt_digest == "prompts-a"
    assert restored.trials[0].metrics == {"refusal": 0.40, "kl": 0.10}


def test_schema_two_study_still_reads() -> None:
    payload = {
        "schema": 2,
        "hypothesis": "old",
        "trials": [{"peak": 0.5, "width": 0.5, "score": 1.0, "stage": "start"}],
        "runs": [],
    }
    study = KernelStudy.from_dict(payload)
    assert study.hypothesis == "old"
    assert study.prompt_digest is None
    assert study.trials[0].metrics == {}


def test_append_study_records_the_prompt_digest(tmp_path: Path) -> None:
    path = tmp_path / "study.json"
    study = append_study(path, _result([(0.5, 0.5, 1.0)]), prompt_digest="prompts-a")
    assert study.prompt_digest == "prompts-a"
    assert study.runs[0]["prompt_digest"] == "prompts-a"
    study = append_study(path, _result([(0.7, 0.7, 0.8)]), prompt_digest="prompts-b")
    assert study.prompt_digest == "prompts-a"
    assert study.runs[1]["prompt_digest"] == "prompts-b"


def test_merge_keeps_the_bases_question() -> None:
    base = KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)], prompt_digest="prompts-a")
    incoming = KernelStudy(trials=[KernelTrial(0.7, 0.7, 0.8)], prompt_digest="prompts-b")
    merged = merge_studies(base, incoming)
    assert merged.prompt_digest == "prompts-a"
    empty = merge_studies(KernelStudy(), incoming)
    assert empty.prompt_digest == "prompts-b"


# ---------------------------------------------------------------------------
# prompt gate and floor
# ---------------------------------------------------------------------------


def _one_shape() -> KernelStudy:
    return KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)], prompt_digest="prompts-a")


def test_replay_records_a_matching_question() -> None:
    report = replay_study(_one_shape(), lambda peak, width: 1.0, prompt_digest="prompts-a")
    assert report.verdict == "match"
    assert report.prompt_match is True
    assert report.recorded_prompt_digest == "prompts-a"
    assert report.current_prompt_digest == "prompts-a"


def test_replay_refuses_a_different_question_without_measuring() -> None:
    calls: list[float] = []

    def evaluate(peak: float, width: float) -> float:
        calls.append(peak)
        return 1.0

    report = replay_study(_one_shape(), evaluate, prompt_digest="prompts-b")
    assert report.verdict == "prompt-mismatch"
    assert report.prompt_match is False
    assert report.error is not None
    assert calls == []
    assert report.total == 0


def test_replay_measures_across_a_mismatch_when_allowed() -> None:
    report = replay_study(
        _one_shape(),
        lambda peak, width: 1.0,
        prompt_digest="prompts-b",
        allow_prompt_mismatch=True,
    )
    assert report.verdict == "match"
    assert report.prompt_match is False
    assert report.total == 1


def test_replay_with_one_sided_digest_has_no_opinion() -> None:
    study = KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)])
    report = replay_study(study, lambda peak, width: 1.0, prompt_digest="prompts-a")
    assert report.prompt_match is None
    assert report.verdict == "match"


def test_replay_floor_is_configurable() -> None:
    study = KernelStudy(trials=[KernelTrial(0.5, 0.5, 0.001)])
    strict = replay_study(study, lambda peak, width: 0.002, tolerance=0.0, absolute_floor=0.0)
    assert strict.verdict == "drift"
    loose = replay_study(study, lambda peak, width: 0.002, tolerance=0.0, absolute_floor=0.005)
    assert loose.verdict == "match"


# ---------------------------------------------------------------------------
# independent scorer agreement
# ---------------------------------------------------------------------------


def _agreement_study() -> KernelStudy:
    return KernelStudy(
        trials=[KernelTrial(0.5, 0.5, 1.0), KernelTrial(0.7, 0.7, 0.5)],
        prompt_digest="prompts-a",
    )


def test_two_scorers_that_move_together_agree() -> None:
    study = _agreement_study()
    primary = replay_study(study, lambda peak, width: 1.2 if peak == 0.5 else 0.6)
    secondary = replay_study(study, lambda peak, width: 1.21 if peak == 0.5 else 0.61)
    comparison = compare_replays(primary, secondary)
    assert comparison.verdict == "agree"
    assert comparison.shared == 2
    assert comparison.agree == 2
    assert comparison.max_spread == pytest.approx(0.01, abs=1e-9)


def test_two_scorers_that_move_apart_disagree() -> None:
    study = _agreement_study()
    primary = replay_study(study, lambda peak, width: 1.2 if peak == 0.5 else 0.6)
    secondary = replay_study(study, lambda peak, width: 1.8 if peak == 0.5 else 0.6)
    comparison = compare_replays(primary, secondary)
    assert comparison.verdict == "disagree"
    assert comparison.agree == 1
    assert comparison.max_spread == pytest.approx(0.6, abs=1e-9)


def test_comparison_of_disjoint_shapes_is_empty() -> None:
    primary = ReplayReport(
        trials=[{"peak": 0.5, "width": 0.5, "recorded": 1.0, "delta": 0.1, "within": True}]
    )
    secondary = ReplayReport(
        trials=[{"peak": 0.9, "width": 0.9, "recorded": 1.0, "delta": 0.1, "within": True}]
    )
    comparison = compare_replays(primary, secondary)
    assert comparison.verdict == "empty"
    assert comparison.shared == 0


def test_comparison_refuses_negative_arguments() -> None:
    report = ReplayReport()
    with pytest.raises(ValueError, match="non-negative"):
        compare_replays(report, report, tolerance=-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        compare_replays(report, report, absolute_floor=-1.0)


# ---------------------------------------------------------------------------
# audit metrics
# ---------------------------------------------------------------------------


def test_audit_counts_metric_carrying_trials() -> None:
    study = KernelStudy(
        trials=[
            KernelTrial(0.5, 0.5, 1.0, metrics={"refusal": 0.2}),
            KernelTrial(0.6, 0.6, 0.9),
        ]
    )
    audit = audit_study(study)
    assert audit.with_metrics == 1
    assert audit.ok is True
    assert audit.to_dict()["with_metrics"] == 1


def test_audit_faults_a_non_finite_metric() -> None:
    study = KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0, metrics={"kl": float("nan")})])
    audit = audit_study(study)
    assert audit.ok is False
    assert any("not finite" in fault for fault in audit.faults)


def test_audit_still_faults_a_non_finite_score() -> None:
    study = KernelStudy(trials=[KernelTrial(0.5, 0.5, float("inf"))])
    assert audit_study(study).ok is False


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


def test_version_is_558() -> None:
    assert __version__ == "6.6.6"


def test_build_settings_carries_the_558_fields() -> None:
    settings = _settings(
        kernel_study_replay_floor=0.01,
        kernel_study_replay_scorer="refusal",
        kernel_study_replay_allow_prompt_mismatch=True,
    )
    assert settings.ablation.kernel_study_replay_floor == pytest.approx(0.01)
    assert settings.ablation.kernel_study_replay_scorer == "refusal"
    assert settings.ablation.kernel_study_replay_allow_prompt_mismatch is True


def test_plan_reports_the_558_fields() -> None:
    from apostate.api import Apostate

    plan = Apostate(settings=_settings(kernel_study_replay_floor=0.02)).plan()
    assert plan["kernel_study_replay_floor"] == pytest.approx(0.02)
    assert plan["kernel_study_replay_scorer"] is None
    assert plan["kernel_study_replay_allow_prompt_mismatch"] is False


def test_cli_help_lists_the_558_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--kernel-study-replay-floor",
        "--kernel-study-replay-scorer",
        "--kernel-study-replay-allow-prompt-mismatch",
        "--preflight",
        "--preflight-lenient",
    ):
        assert flag in result.output


def test_cli_preflight_passes_a_clean_bundle(tmp_path: Path) -> None:
    bundle = export_study(tmp_path / "clean.json", KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)]))
    root = tmp_path / "models"
    root.mkdir()
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(bundle),
            "--preflight",
            "--output-dir",
            str(root),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["preflight"]["verdict"] == "pass"
    assert payload["preflight"]["checks"] == {"study_audit": True}


def test_cli_preflight_fails_a_faulted_bundle(tmp_path: Path) -> None:
    bundle = export_study(
        tmp_path / "faulted.json", KernelStudy(trials=[KernelTrial(1.5, 0.5, 1.0)])
    )
    root = tmp_path / "models"
    root.mkdir()
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(bundle),
            "--preflight",
            "--output-dir",
            str(root),
            "--json",
        ],
    )
    assert result.exit_code != 0
    assert "preflight failed" in result.output


def test_cli_preflight_lenient_reports_without_failing(tmp_path: Path) -> None:
    bundle = export_study(
        tmp_path / "faulted.json", KernelStudy(trials=[KernelTrial(1.5, 0.5, 1.0)])
    )
    root = tmp_path / "models"
    root.mkdir()
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(bundle),
            "--preflight",
            "--preflight-lenient",
            "--output-dir",
            str(root),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["preflight"]["verdict"] == "fail"
    assert payload["preflight"]["failed"] == ["study_audit"]
