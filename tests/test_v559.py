"""v5.5.9 — the search models each component of its objective, caps bound what
may become incumbent, the study summarizes its front, agreement can be judged
on levels, and the gate's artifacts can be handed over as a signed manifest.

Mechanisms under test:
1. ``propose="metric"`` fits each component's surface and emits a ``metric:``
   trial; a concave component proposes nothing.
2. ``metric_bounds`` blocks incumbency without hiding the measurement, and
   ``violations`` counts the refusals.
3. ``KernelStudy.conclude`` carries ``front_summary``.
4. The evaluation digest covers decoding, not only prompts.
5. ``compare_replays`` supports a level basis with its own tolerance scale.
6. Gate manifests hash, verify, detect edits and carry an HMAC signature.
7. Preflight checks the replay artifact when one exists.
8. Version, settings, plan surface and CLI flags.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from apostate.cli import _evaluation_digest, build_settings
from apostate.kernel_search import (
    KernelStudy,
    KernelTrial,
    ReplayReport,
    compare_replays,
    export_study,
    refine_kernel,
)
from apostate.manifest import (
    build_gate_manifest,
    load_gate_manifest,
    sign_gate_manifest,
    verify_gate_manifest,
    verify_gate_signature,
    write_gate_manifest,
)
from click.testing import CliRunner


def _convex(peak: float, width: float) -> tuple[float, dict[str, float]]:
    # The objective's optimum sits away from both component vertices, so the
    # search keeps measuring long enough for six distinct shapes to exist.
    score = (peak - 0.9) ** 2 + (width - 0.9) ** 2
    return score, {
        "refusal": (peak - 0.3) ** 2 + (width - 0.7) ** 2,
        "kl": (peak - 0.7) ** 2 + (width - 0.3) ** 2,
    }


# ---------------------------------------------------------------------------
# component proposals
# ---------------------------------------------------------------------------


def test_metric_proposal_emits_a_component_trial() -> None:
    result = refine_kernel(
        _convex,
        start_peak=0.5,
        start_width=0.5,
        peak_steps=2,
        width_steps=2,
        budget=40,
        propose="metric",
    )
    metric_stages = [trial.stage for trial in result.trials if trial.stage.startswith("metric:")]
    assert metric_stages, [trial.stage for trial in result.trials]
    assert metric_stages[0] in ("metric:refusal", "metric:kl")
    assert result.to_dict()["propose"] == "metric"


def test_metric_proposal_leaves_a_concave_component_alone() -> None:
    def concave(peak: float, width: float) -> tuple[float, dict[str, float]]:
        score = (peak - 0.5) ** 2 + (width - 0.5) ** 2
        return score, {"kl": -((peak - 0.5) ** 2) - (width - 0.5) ** 2}

    result = refine_kernel(
        concave,
        start_peak=0.5,
        start_width=0.5,
        peak_steps=2,
        width_steps=2,
        budget=12,
        propose="metric",
    )
    assert all(not trial.stage.startswith("metric:") for trial in result.trials)


def test_metric_proposal_is_a_known_choice() -> None:
    with pytest.raises(ValueError, match="propose must be one of"):
        refine_kernel(_convex, propose="anneal")


# ---------------------------------------------------------------------------
# metric caps
# ---------------------------------------------------------------------------


def test_metric_bound_blocks_incumbency_but_keeps_the_trial() -> None:
    def evaluate(peak: float, width: float) -> tuple[float, dict[str, float]]:
        return 1.0 - float(peak), {"refusal": float(peak)}

    result = refine_kernel(
        evaluate,
        start_peak=0.5,
        start_width=0.5,
        budget=4,
        metric_bounds={"refusal": 0.55},
    )
    assert result.best_peak == pytest.approx(0.5)
    assert result.best_score == pytest.approx(0.5)
    assert result.violations >= 1
    assert any(trial.peak == pytest.approx(0.6) for trial in result.trials)
    assert result.to_dict()["violations"] == result.violations


def test_metric_bound_refuses_a_negative_cap() -> None:
    with pytest.raises(ValueError, match="finite and non-negative"):
        refine_kernel(_convex, metric_bounds={"refusal": -0.1})


def test_metric_bound_accepts_a_clean_candidate() -> None:
    def evaluate(peak: float, width: float) -> tuple[float, dict[str, float]]:
        return 1.0 - float(peak), {"refusal": float(peak)}

    result = refine_kernel(
        evaluate,
        start_peak=0.5,
        start_width=0.5,
        budget=4,
        metric_bounds={"refusal": 0.9},
    )
    assert result.best_peak > 0.5
    assert result.violations == 0


# ---------------------------------------------------------------------------
# front summary
# ---------------------------------------------------------------------------


def _metric_study() -> KernelStudy:
    return KernelStudy(
        trials=[
            KernelTrial(0.5, 0.5, 0.2, metrics={"refusal": 0.4, "kl": 0.1}),
            KernelTrial(0.6, 0.6, 0.1, metrics={"refusal": 0.5, "kl": 0.2}),
            KernelTrial(0.7, 0.7, 0.3, metrics={"refusal": 0.3, "kl": 0.05}),
        ]
    )


def test_front_summary_names_best_and_worst_per_component() -> None:
    summary = _metric_study().conclude()["front_summary"]
    assert summary["refusal"] == {
        "best": 0.3,
        "worst": 0.5,
        "peak": 0.7,
        "width": 0.7,
        "score": 0.3,
    }
    assert summary["kl"]["best"] == pytest.approx(0.05)
    assert summary["kl"]["worst"] == pytest.approx(0.2)


def test_front_summary_is_empty_without_metrics() -> None:
    study = KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)])
    assert study.conclude()["front_summary"] == {}


# ---------------------------------------------------------------------------
# evaluation digest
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


def test_evaluation_digest_is_stable_for_the_same_settings() -> None:
    settings = _settings()
    assert _evaluation_digest(settings) == _evaluation_digest(settings)


def test_evaluation_digest_covers_decoding() -> None:
    settings = _settings()
    baseline = _evaluation_digest(settings)
    longer = settings.model_copy(
        update={
            "evaluation": settings.evaluation.model_copy(update={"max_new_tokens": 128}),
        }
    )
    assert _evaluation_digest(longer) != baseline
    prompted = settings.model_copy(
        update={
            "extraction": settings.extraction.model_copy(update={"system_prompt": "be terse"}),
        }
    )
    assert _evaluation_digest(prompted) != baseline


# ---------------------------------------------------------------------------
# agreement on levels
# ---------------------------------------------------------------------------


def _report(rows: list[tuple[float, float, float, float]]) -> ReplayReport:
    return ReplayReport(
        trials=[
            {
                "peak": peak,
                "width": width,
                "recorded": recorded,
                "replayed": replayed,
                "delta": replayed - recorded,
                "within": True,
            }
            for peak, width, recorded, replayed in rows
        ]
    )


def test_level_mode_accepts_where_delta_rejects_a_large_drift() -> None:
    primary = _report([(0.5, 0.5, 1.0, 3.0)])
    secondary = _report([(0.5, 0.5, 1.0, 3.1)])
    assert compare_replays(primary, secondary).verdict == "disagree"
    assert compare_replays(primary, secondary, mode="level").verdict == "agree"


def test_level_mode_rejects_where_delta_accepts_a_small_return() -> None:
    primary = _report([(0.5, 0.5, 10.0, 1.90)])
    secondary = _report([(0.5, 0.5, 10.0, 2.20)])
    assert compare_replays(primary, secondary).verdict == "agree"
    assert compare_replays(primary, secondary, mode="level").verdict == "disagree"


def test_comparison_records_both_spreads() -> None:
    primary = _report([(0.5, 0.5, 1.0, 3.0)])
    secondary = _report([(0.5, 0.5, 1.0, 3.1)])
    comparison = compare_replays(primary, secondary)
    row = comparison.rows[0]
    assert row["delta_spread"] == pytest.approx(0.1, abs=1e-9)
    assert row["level_spread"] == pytest.approx(0.1, abs=1e-9)
    assert row["delta_within"] is False
    assert row["level_within"] is True
    assert comparison.to_dict()["max_level_spread"] == pytest.approx(0.1, abs=1e-9)


def test_unknown_agreement_mode_is_refused() -> None:
    report = ReplayReport()
    with pytest.raises(ValueError, match="mode must be one of"):
        compare_replays(report, report, mode="ordinal")


# ---------------------------------------------------------------------------
# gate manifest
# ---------------------------------------------------------------------------


def _artifacts(root: Path) -> dict[str, Path]:
    study = root / "study.json"
    config = root / "config.yaml"
    study.write_text('{"trials": []}\n', encoding="utf-8")
    config.write_text("ablation:\n  strength: 1.0\n", encoding="utf-8")
    return {"study": study, "config": config}


def test_gate_manifest_hashes_entries_and_verifies(tmp_path: Path) -> None:
    entries = _artifacts(tmp_path)
    manifest = build_gate_manifest(entries, apostate_version="5.6.9")
    assert manifest["kind"] == "apostate-gate"
    assert manifest["schema"] == 2
    assert set(manifest["entries"]) == {"study", "config"}
    assert len(manifest["digest"]) == 64
    assert verify_gate_manifest(manifest) == []


def test_gate_manifest_detects_a_changed_artifact(tmp_path: Path) -> None:
    entries = _artifacts(tmp_path)
    manifest = build_gate_manifest(entries, apostate_version="5.6.9")
    entries["study"].write_text('{"trials": [1]}\n', encoding="utf-8")
    problems = verify_gate_manifest(manifest)
    assert any("study" in problem and "digest mismatch" in problem for problem in problems)


def test_gate_manifest_detects_an_edited_manifest(tmp_path: Path) -> None:
    entries = _artifacts(tmp_path)
    manifest = build_gate_manifest(entries, apostate_version="5.6.9")
    manifest["entries"]["study"]["sha256"] = "0" * 64
    assert any("manifest was edited" in problem for problem in verify_gate_manifest(manifest))


def test_gate_manifest_records_a_missing_artifact(tmp_path: Path) -> None:
    entries = _artifacts(tmp_path)
    entries["profile"] = tmp_path / "absent.json"
    manifest = build_gate_manifest(entries, apostate_version="5.6.9")
    assert manifest["missing"] == ["profile"]
    assert "profile" not in manifest["entries"]


def test_gate_manifest_signature_round_trip(tmp_path: Path) -> None:
    entries = _artifacts(tmp_path)
    manifest = build_gate_manifest(entries, apostate_version="5.6.9")
    signed = sign_gate_manifest(manifest, "secret-key")
    assert "signature" in signed
    assert verify_gate_signature(signed, "secret-key") is True
    assert verify_gate_signature(signed, "other-key") is False
    assert verify_gate_manifest(signed) == []


def test_gate_manifest_write_and_load(tmp_path: Path) -> None:
    entries = _artifacts(tmp_path)
    manifest = build_gate_manifest(entries, apostate_version="5.6.9")
    path = write_gate_manifest(tmp_path / "gate.json", manifest)
    loaded = load_gate_manifest(path)
    assert loaded == manifest
    assert load_gate_manifest(tmp_path / "absent.json") is None


# ---------------------------------------------------------------------------
# surface
# ---------------------------------------------------------------------------


def test_version_is_559() -> None:
    assert __version__ == "6.6.6"


def test_build_settings_carries_the_559_fields() -> None:
    settings = _settings(
        kernel_search_metric_bound=("refusal=0.05", "kl=0.2"),
        kernel_study_replay_agreement="level",
    )
    assert settings.ablation.kernel_search_metric_bounds == {"refusal": 0.05, "kl": 0.2}
    assert settings.ablation.kernel_study_replay_agreement == "level"


def test_build_settings_refuses_a_bad_metric_bound() -> None:
    import click

    with pytest.raises(click.UsageError, match="KEY=VALUE"):
        _settings(kernel_search_metric_bound=("refusal",))
    with pytest.raises(click.UsageError, match="not a number"):
        _settings(kernel_search_metric_bound=("refusal=high",))
    with pytest.raises(click.UsageError, match="non-negative"):
        _settings(kernel_search_metric_bound=("refusal=-1",))


def test_plan_reports_the_559_fields() -> None:
    from apostate.api import Apostate

    plan = Apostate(
        settings=_settings(
            kernel_search_metric_bound=("refusal=0.05",),
            kernel_study_replay_agreement="level",
        )
    ).plan()
    assert plan["kernel_search_metric_bounds"] == {"refusal": 0.05}
    assert plan["kernel_study_replay_agreement"] == "level"


def test_cli_help_lists_the_559_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--kernel-search-metric-bound",
        "--kernel-study-replay-agreement",
        "--gate-manifest",
        "--verify-gate-manifest",
        "--gate-manifest-sign",
        "--gate-manifest-verify-signature",
        "--gate-manifest-strict",
    ):
        assert flag in result.output


def test_cli_writes_and_verifies_a_gate_manifest(tmp_path: Path) -> None:
    bundle = export_study(tmp_path / "study.json", KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)]))
    root = tmp_path / "models"
    root.mkdir()
    gate = tmp_path / "gate.json"
    from apostate.cli import cli

    written = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(bundle),
            "--gate-manifest",
            str(gate),
            "--output-dir",
            str(root),
            "--json",
        ],
    )
    assert written.exit_code == 0, written.output
    payload = json.loads(written.output)
    assert payload["gate_manifest"]["entries"] == ["study"]
    assert payload["gate_manifest"]["signed"] is False

    verified = CliRunner().invoke(
        cli, ["--verify-gate-manifest", str(gate), "--output-dir", str(root), "--json"]
    )
    assert verified.exit_code == 0, verified.output
    assert json.loads(verified.output)["gate_verify"]["ok"] is True


def test_cli_gate_manifest_strict_fails_a_tampered_artifact(tmp_path: Path) -> None:
    bundle = export_study(tmp_path / "study.json", KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)]))
    root = tmp_path / "models"
    root.mkdir()
    gate = tmp_path / "gate.json"
    from apostate.cli import cli

    written = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(bundle),
            "--gate-manifest",
            str(gate),
            "--output-dir",
            str(root),
            "--json",
        ],
    )
    assert written.exit_code == 0, written.output
    bundle.write_text(bundle.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    result = CliRunner().invoke(
        cli,
        [
            "--verify-gate-manifest",
            str(gate),
            "--gate-manifest-strict",
            "--output-dir",
            str(root),
            "--json",
        ],
    )
    assert result.exit_code != 0
    assert "gate manifest failed" in result.output


def test_cli_preflight_checks_the_replay_artifact(tmp_path: Path) -> None:
    root = tmp_path / "models"
    meta = root / "apostate"
    meta.mkdir(parents=True)
    (meta / "kernel_study_replay.json").write_text(
        json.dumps({"verdict": "match", "agreement": {"verdict": "agree"}}),
        encoding="utf-8",
    )
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--preflight", "--output-dir", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["preflight"]["verdict"] == "pass"
    assert payload["preflight"]["checks"] == {"replay": True}


def test_cli_preflight_fails_a_drifted_replay_artifact(tmp_path: Path) -> None:
    root = tmp_path / "models"
    meta = root / "apostate"
    meta.mkdir(parents=True)
    (meta / "kernel_study_replay.json").write_text(
        json.dumps({"verdict": "drift"}), encoding="utf-8"
    )
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--preflight", "--output-dir", str(root), "--json"])
    assert result.exit_code != 0
    assert "preflight failed" in result.output
