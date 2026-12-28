"""v5.6.2 — front acquisition in batches, model identity by digest, the audit's
majority question, manifest discovery across layouts, and gate bundles.

Mechanisms under test:
1. ``_front_candidates`` ranks candidates under both policies; the wrapper
   returns the first.
2. ``refine_kernel(front_batch=)`` measures more than one front candidate per
   pass and refuses a batch outside 1..16.
3. ``KernelSearchResult.to_dict`` carries ``front_size`` and ``front_density``.
4. The study model digest round-trips and decides replay identity ahead of the
   id string.
5. ``audit_study`` names the majority prompt set/model and the outliers.
6. ``find_manifest`` finds the three layouts; ``bundle_gate_manifest`` copies a
   portable manifest's artifacts and verifies in place.
7. The CLI writes a bundle and discovers a checkpoint in a nested layout.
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
    _front_candidates,
    _front_proposal,
    append_study,
    audit_study,
    export_study,
    merge_studies,
    refine_kernel,
    replay_study,
)
from apostate.manifest import (
    build_gate_manifest,
    bundle_gate_manifest,
    find_manifest,
    load_gate_manifest,
    verify_gate_manifest,
)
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


def _tradeoff(peak: float, width: float) -> tuple[float, dict[str, float]]:
    score = (peak - 0.9) ** 2 + (width - 0.9) ** 2
    return score, {"refusal": float(peak), "kl": float(width)}


# ---------------------------------------------------------------------------
# front candidates and batching
# ---------------------------------------------------------------------------


def _policy_trials() -> list[KernelTrial]:
    return [
        KernelTrial(0.6, 0.5, 0.0, metrics={"refusal": 0.5, "kl": 0.5}),
        KernelTrial(0.1, 0.9, 1.0, metrics={"refusal": 0.1, "kl": 0.9}),
        KernelTrial(0.9, 0.1, 1.0, metrics={"refusal": 0.9, "kl": 0.1}),
    ]


def test_front_candidates_rank_under_each_policy() -> None:
    incumbent = _front_candidates(_policy_trials(), _PEAK_BOUNDS, _WIDTH_BOUNDS, policy="incumbent")
    diverse = _front_candidates(_policy_trials(), _PEAK_BOUNDS, _WIDTH_BOUNDS, policy="diverse")
    assert incumbent[0] == (pytest.approx(0.8), pytest.approx(0.2))
    assert diverse[0] == (pytest.approx(0.2), pytest.approx(0.8))
    assert len(incumbent) == len(diverse) == 2


def test_front_proposal_is_the_first_candidate() -> None:
    candidates = _front_candidates(
        _policy_trials(), _PEAK_BOUNDS, _WIDTH_BOUNDS, policy="incumbent"
    )
    assert (
        _front_proposal(_policy_trials(), _PEAK_BOUNDS, _WIDTH_BOUNDS, policy="incumbent")
        == candidates[0]
    )


def test_front_candidates_of_a_metricless_study_are_empty() -> None:
    trials = [KernelTrial(0.5, 0.5, 1.0)]
    assert _front_candidates(trials, _PEAK_BOUNDS, _WIDTH_BOUNDS) == []


def test_refine_kernel_measures_a_front_batch() -> None:
    result = refine_kernel(
        _tradeoff,
        start_peak=0.5,
        start_width=0.5,
        peak_steps=2,
        width_steps=2,
        budget=40,
        propose="front",
        front_policy="diverse",
        front_batch=2,
    )
    front_trials = [trial for trial in result.trials if trial.stage == "front"]
    assert len(front_trials) >= 2, [trial.stage for trial in result.trials]


def test_refine_kernel_refuses_a_bad_front_batch() -> None:
    with pytest.raises(ValueError, match="front_batch must be between 1 and 16"):
        refine_kernel(_tradeoff, propose="front", front_batch=0)
    with pytest.raises(ValueError, match="front_batch must be between 1 and 16"):
        refine_kernel(_tradeoff, propose="front", front_batch=17)


def test_search_record_reports_front_size_and_density() -> None:
    result = refine_kernel(
        _tradeoff,
        start_peak=0.5,
        start_width=0.5,
        budget=12,
        propose="grid",
    )
    payload = result.to_dict()
    assert payload["front_size"] > 0
    assert payload["front_density"] > 0.0


def test_search_record_without_metrics_has_no_front() -> None:
    result = refine_kernel(lambda peak, width: (peak - 0.5) ** 2, budget=4)
    payload = result.to_dict()
    assert payload["front_size"] == 0
    assert payload["front_density"] == 0.0


# ---------------------------------------------------------------------------
# model digest
# ---------------------------------------------------------------------------


def test_append_study_binds_the_first_model_digest(tmp_path: Path) -> None:
    path = tmp_path / "study.json"
    study = append_study(path, _result([(0.5, 0.5, 1.0)]), model_digest="d1")
    assert study.model_digest == "d1"
    assert study.runs[0]["model_digest"] == "d1"
    study = append_study(path, _result([(0.7, 0.7, 0.8)]), model_digest="d2")
    assert study.model_digest == "d1"
    assert study.runs[1]["model_digest"] == "d2"


def test_study_round_trips_the_model_digest(tmp_path: Path) -> None:
    path = tmp_path / "study.json"
    append_study(path, _result([(0.5, 0.5, 1.0)]), model_digest="d1")
    restored = KernelStudy.from_dict(json.loads(path.read_text(encoding="utf-8")))
    assert restored.model_digest == "d1"


def test_merge_keeps_the_bases_model_digest() -> None:
    base = KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)], model_digest="d1")
    incoming = KernelStudy(trials=[KernelTrial(0.7, 0.7, 0.8)], model_digest="d2")
    assert merge_studies(base, incoming).model_digest == "d1"
    assert merge_studies(KernelStudy(), incoming).model_digest == "d2"


def test_replay_digest_outranks_an_alias_id() -> None:
    study = KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)], model="alias-a", model_digest="d1")
    report = replay_study(study, lambda peak, width: 1.0, model="alias-b", model_digest="d1")
    assert report.verdict == "match"
    assert report.model_match is True
    assert report.model_digest_match is True


def test_replay_refuses_a_digest_mismatch() -> None:
    study = KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)], model="model-a", model_digest="d1")
    calls: list[float] = []

    def evaluate(peak: float, width: float) -> float:
        calls.append(peak)
        return 1.0

    report = replay_study(study, evaluate, model="model-a", model_digest="d2")
    assert report.verdict == "model-mismatch"
    assert report.model_digest_match is False
    assert calls == []


def test_replay_allows_a_digest_mismatch_on_request() -> None:
    study = KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)], model="model-a", model_digest="d1")
    report = replay_study(
        study,
        lambda peak, width: 1.0,
        model="model-a",
        model_digest="d2",
        allow_model_mismatch=True,
    )
    assert report.verdict == "match"
    assert report.model_digest_match is False


# ---------------------------------------------------------------------------
# audit majority
# ---------------------------------------------------------------------------


def test_audit_names_the_majority_question_and_its_outliers() -> None:
    study = KernelStudy(
        trials=[KernelTrial(0.5, 0.5, 1.0)],
        runs=[
            {"run": "a", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "d1", "model": "m1"},
            {"run": "b", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "d1", "model": "m1"},
            {"run": "c", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "d2", "model": "m2"},
        ],
    )
    audit = audit_study(study)
    assert audit.majority_prompt_digest == "d1"
    assert audit.minority_runs == [2]
    assert audit.majority_model == "m1"
    assert audit.minority_model_runs == [2]
    payload = audit.to_dict()
    assert payload["majority_prompt_digest"] == "d1"
    assert payload["minority_model_runs"] == [2]


# ---------------------------------------------------------------------------
# manifest discovery and bundles
# ---------------------------------------------------------------------------


def test_find_manifest_finds_the_metadata_layout(tmp_path: Path) -> None:
    target = tmp_path / "apostate" / "manifest.json"
    target.parent.mkdir()
    target.write_text("{}\n", encoding="utf-8")
    assert find_manifest(tmp_path) == target


def test_find_manifest_finds_the_root_layout(tmp_path: Path) -> None:
    target = tmp_path / "manifest.json"
    target.write_text("{}\n", encoding="utf-8")
    assert find_manifest(tmp_path) == target


def test_find_manifest_finds_the_archive_layout(tmp_path: Path) -> None:
    target = tmp_path / "run" / "manifest.json"
    target.parent.mkdir()
    target.write_text("{}\n", encoding="utf-8")
    assert find_manifest(tmp_path) == target


def test_find_manifest_returns_none_when_absent(tmp_path: Path) -> None:
    assert find_manifest(tmp_path) is None


def test_bundle_copies_a_portable_manifest(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    study = root / "study.json"
    study.write_text('{"trials": []}\n', encoding="utf-8")
    manifest = build_gate_manifest(
        {"study": study}, apostate_version="5.6.9", root=root, portable=True
    )
    target = tmp_path / "bundle"
    written = bundle_gate_manifest(target, manifest, root)
    assert written == target / "manifest.json"
    assert (target / "study.json").is_file()
    loaded = load_gate_manifest(written)
    assert loaded is not None
    assert verify_gate_manifest(loaded, root=target) == []


def test_bundle_refuses_a_non_portable_manifest(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    study = root / "study.json"
    study.write_text('{"trials": []}\n', encoding="utf-8")
    manifest = build_gate_manifest({"study": study}, apostate_version="5.6.9")
    with pytest.raises(ValueError, match="portable"):
        bundle_gate_manifest(tmp_path / "bundle", manifest, root)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_writes_a_gate_bundle(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    bundle = export_study(root / "study.json", KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)]))
    target = tmp_path / "bundle"
    output = tmp_path / "models"
    output.mkdir()
    from apostate.cli import cli

    written = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(bundle),
            "--gate-manifest-root",
            str(root),
            "--gate-bundle",
            str(target),
            "--output-dir",
            str(output),
            "--json",
        ],
    )
    assert written.exit_code == 0, written.output
    payload = json.loads(written.output)
    assert payload["gate_bundle"]["path"] == str(target / "manifest.json")
    assert (target / "study.json").is_file()
    verified = CliRunner().invoke(
        cli,
        [
            "--verify-gate-manifest",
            str(target / "manifest.json"),
            "--gate-manifest-root",
            str(target),
            "--output-dir",
            str(output),
            "--json",
        ],
    )
    assert verified.exit_code == 0, verified.output
    assert json.loads(verified.output)["gate_verify"]["ok"] is True


def test_cli_discovers_a_nested_checkpoint_manifest(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    bundle = export_study(root / "study.json", KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)]))
    model_dir = tmp_path / "model"
    nested = model_dir / "run"
    nested.mkdir(parents=True)
    (nested / "manifest.json").write_text("{}\n", encoding="utf-8")
    gate = tmp_path / "gate.json"
    output = tmp_path / "models"
    output.mkdir()
    from apostate.cli import cli

    written = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(bundle),
            "--gate-manifest-model",
            str(model_dir),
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
    payload = json.loads(written.output)["gate_manifest"]
    assert "checkpoint" in payload["entries"]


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


def test_version_is_562() -> None:
    assert __version__ == "6.6.6"


def test_build_settings_carries_the_562_fields() -> None:
    settings = _settings(kernel_search_front_batch=3)
    assert settings.ablation.kernel_search_front_batch == 3


def test_build_settings_refuses_a_bad_front_batch() -> None:
    import click

    with pytest.raises(click.UsageError, match="invalid configuration"):
        _settings(kernel_search_front_batch=0)


def test_plan_reports_the_front_batch() -> None:
    from apostate.api import Apostate

    plan = Apostate(settings=_settings(kernel_search_front_batch=3)).plan()
    assert plan["kernel_search_front_batch"] == 3


def test_cli_help_lists_the_562_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in ("--kernel-search-front-batch", "--gate-bundle"):
        assert flag in result.output
