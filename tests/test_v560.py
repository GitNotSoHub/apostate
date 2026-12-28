"""v5.6.0 — the search can step from a front shape toward the incumbent, a gate
manifest can be stored root-relative and composed with the checkpoint, the
audit names a mixed-question run, and the evaluation digest binds the component
definitions behind the scores.

Mechanisms under test:
1. ``propose="front"`` emits a ``front`` trial; a study without metrics
   proposes nothing.
2. The conclusion carries ``front_size`` and ``front_score_span``.
3. ``audit_study`` faults a run row measured on a different prompt set.
4. The evaluation digest is versioned ``v2`` and covers KL/PPL definitions.
5. Gate manifest schema 2 stores root-relative paths, verifies after a copy,
   and still reads schema 1.
6. ``--gate-manifest-include`` composes the checkpoint into the bundle.
7. The propose literal admits ``metric`` and ``front``.
8. Version, settings, plan surface and CLI flags.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from apostate import __version__
from apostate.cli import _evaluation_digest, build_settings
from apostate.kernel_search import (
    KernelStudy,
    KernelTrial,
    audit_study,
    export_study,
    refine_kernel,
)
from apostate.manifest import (
    _canonical,
    build_gate_manifest,
    verify_gate_manifest,
)
from click.testing import CliRunner

# ---------------------------------------------------------------------------
# front-guided proposal
# ---------------------------------------------------------------------------


def _tradeoff(peak: float, width: float) -> tuple[float, dict[str, float]]:
    # The objective likes the high corner; the components like the low one —
    # a real trade-off whose front does not collapse onto the incumbent.
    score = (peak - 0.9) ** 2 + (width - 0.9) ** 2
    return score, {"refusal": float(peak), "kl": float(width)}


def test_front_proposal_emits_a_front_trial() -> None:
    result = refine_kernel(
        _tradeoff,
        start_peak=0.5,
        start_width=0.5,
        peak_steps=2,
        width_steps=2,
        budget=40,
        propose="front",
    )
    assert any(trial.stage == "front" for trial in result.trials), [
        trial.stage for trial in result.trials
    ]
    assert result.to_dict()["propose"] == "front"


def test_front_proposal_needs_components() -> None:
    result = refine_kernel(
        lambda peak, width: (peak - 0.5) ** 2 + (width - 0.5) ** 2,
        start_peak=0.5,
        start_width=0.5,
        budget=6,
        propose="front",
    )
    assert all(trial.stage != "front" for trial in result.trials)


def test_front_choice_is_known() -> None:
    with pytest.raises(ValueError, match="propose must be one of"):
        refine_kernel(_tradeoff, propose="anneal")


# ---------------------------------------------------------------------------
# conclusion span
# ---------------------------------------------------------------------------


def _metric_study() -> KernelStudy:
    return KernelStudy(
        trials=[
            KernelTrial(0.5, 0.5, 0.2, metrics={"refusal": 0.4, "kl": 0.1}),
            KernelTrial(0.6, 0.6, 0.1, metrics={"refusal": 0.5, "kl": 0.2}),
            KernelTrial(0.7, 0.7, 0.3, metrics={"refusal": 0.3, "kl": 0.05}),
        ]
    )


def test_conclusion_reports_front_size_and_span() -> None:
    conclusion = _metric_study().conclude()
    assert conclusion["front_size"] == 3
    assert conclusion["front_score_span"] == pytest.approx(0.2, abs=1e-9)


def test_conclusion_of_a_study_without_metrics_has_no_front() -> None:
    conclusion = KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)]).conclude()
    assert conclusion["front_size"] == 0
    assert conclusion["front_score_span"] is None


# ---------------------------------------------------------------------------
# mixed-question audit
# ---------------------------------------------------------------------------


def test_audit_faults_a_run_measured_on_another_prompt_set() -> None:
    study = KernelStudy(
        trials=[KernelTrial(0.5, 0.5, 1.0)],
        runs=[{"run": "a", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "digest-b"}],
        prompt_digest="digest-a",
    )
    audit = audit_study(study)
    assert audit.ok is False
    assert any("prompt set" in fault for fault in audit.faults)


def test_audit_accepts_rows_on_the_study_question() -> None:
    study = KernelStudy(
        trials=[KernelTrial(0.5, 0.5, 1.0)],
        runs=[{"run": "a", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "digest-a"}],
        prompt_digest="digest-a",
    )
    assert audit_study(study).ok is True


# ---------------------------------------------------------------------------
# evaluation digest v2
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


def test_evaluation_digest_is_versioned_and_stable() -> None:
    settings = _settings()
    digest = _evaluation_digest(settings)
    assert digest.startswith("v3:")
    assert _evaluation_digest(settings) == digest


def test_evaluation_digest_covers_the_kl_window() -> None:
    settings = _settings()
    baseline = _evaluation_digest(settings)
    changed = settings.model_copy(
        update={"evaluation": settings.evaluation.model_copy(update={"kl_top_k": 32})}
    )
    assert _evaluation_digest(changed) != baseline


def test_evaluation_digest_covers_the_ppl_window() -> None:
    settings = _settings()
    baseline = _evaluation_digest(settings)
    changed = settings.model_copy(
        update={"evaluation": settings.evaluation.model_copy(update={"ppl_max_length": 128})}
    )
    assert _evaluation_digest(changed) != baseline


# ---------------------------------------------------------------------------
# manifest root and composition
# ---------------------------------------------------------------------------


def _artifacts(root: Path) -> dict[str, Path]:
    study = root / "study.json"
    config = root / "config.yaml"
    study.write_text('{"trials": []}\n', encoding="utf-8")
    config.write_text("ablation:\n  strength: 1.0\n", encoding="utf-8")
    return {"study": study, "config": config}


def test_manifest_stores_root_relative_paths(tmp_path: Path) -> None:
    entries = _artifacts(tmp_path)
    manifest = build_gate_manifest(entries, apostate_version="5.6.9", root=tmp_path)
    assert manifest["schema"] == 2
    assert manifest["root"] == str(tmp_path.resolve())
    assert manifest["entries"]["study"]["path"] == "study.json"
    assert manifest["outside_root"] == []
    assert verify_gate_manifest(manifest) == []


def test_manifest_verifies_after_a_copy(tmp_path: Path) -> None:
    entries = _artifacts(tmp_path)
    manifest = build_gate_manifest(entries, apostate_version="5.6.9", root=tmp_path)
    copied = tmp_path / "copy"
    shutil.copytree(tmp_path, copied)
    assert verify_gate_manifest(manifest, root=copied) == []
    (copied / "study.json").write_text('{"trials": [1]}\n', encoding="utf-8")
    problems = verify_gate_manifest(manifest, root=copied)
    assert any("study" in problem and "digest mismatch" in problem for problem in problems)


def test_manifest_names_files_outside_the_root(tmp_path: Path) -> None:
    entries = _artifacts(tmp_path)
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("weights\n", encoding="utf-8")
    entries["weights"] = outside
    manifest = build_gate_manifest(entries, apostate_version="5.6.9", root=tmp_path)
    assert manifest["outside_root"] == ["weights"]
    assert Path(manifest["entries"]["weights"]["path"]).is_absolute()
    assert verify_gate_manifest(manifest) == []


def test_manifest_schema_one_still_verifies(tmp_path: Path) -> None:
    entries = _artifacts(tmp_path)
    legacy = build_gate_manifest(entries, apostate_version="5.6.9")
    legacy["schema"] = 1
    payload = {name: value for name, value in legacy.items() if name not in ("digest", "signature")}
    legacy["digest"] = hashlib.sha256(_canonical(payload)).hexdigest()
    assert verify_gate_manifest(legacy) == []


def test_manifest_rejects_an_unknown_schema(tmp_path: Path) -> None:
    entries = _artifacts(tmp_path)
    manifest = build_gate_manifest(entries, apostate_version="5.6.9")
    manifest["schema"] = 99
    payload = {
        name: value for name, value in manifest.items() if name not in ("digest", "signature")
    }
    manifest["digest"] = hashlib.sha256(_canonical(payload)).hexdigest()
    assert any("unsupported" in problem for problem in verify_gate_manifest(manifest))


# ---------------------------------------------------------------------------
# CLI composition
# ---------------------------------------------------------------------------


def test_cli_composes_the_checkpoint_into_the_manifest(tmp_path: Path) -> None:
    bundle = export_study(tmp_path / "study.json", KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)]))
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text('{"manifest_version": 1}\n', encoding="utf-8")
    gate = tmp_path / "gate.json"
    root = tmp_path / "models"
    root.mkdir()
    from apostate.cli import cli

    written = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(bundle),
            "--gate-manifest-include",
            f"checkpoint={checkpoint}",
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
    assert payload["entries"] == ["checkpoint", "study"]
    assert payload["root"] == str(tmp_path.resolve())
    stored = json.loads(gate.read_text(encoding="utf-8"))
    assert stored["entries"]["checkpoint"]["path"] == "checkpoint.json"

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
    assert json.loads(verified.output)["gate_verify"]["ok"] is True


def test_cli_strict_verification_fails_an_edited_composed_artifact(tmp_path: Path) -> None:
    bundle = export_study(tmp_path / "study.json", KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)]))
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text('{"manifest_version": 1}\n', encoding="utf-8")
    gate = tmp_path / "gate.json"
    root = tmp_path / "models"
    root.mkdir()
    from apostate.cli import cli

    written = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(bundle),
            "--gate-manifest-include",
            f"checkpoint={checkpoint}",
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
    checkpoint.write_text('{"manifest_version": 2}\n', encoding="utf-8")
    result = CliRunner().invoke(
        cli,
        [
            "--verify-gate-manifest",
            str(gate),
            "--gate-manifest-root",
            str(tmp_path),
            "--gate-manifest-strict",
            "--output-dir",
            str(root),
            "--json",
        ],
    )
    assert result.exit_code != 0
    assert "gate manifest failed" in result.output


def test_cli_refuses_a_bad_include() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        ["--gate-manifest-include", "checkpoint", "--gate-manifest", "gate.json"],
    )
    assert result.exit_code != 0
    assert "ROLE=PATH" in result.output


# ---------------------------------------------------------------------------
# surface
# ---------------------------------------------------------------------------


def test_version_is_560() -> None:
    assert __version__ == "6.6.6"


def test_build_settings_admits_metric_and_front() -> None:
    assert _settings(kernel_search_propose="metric").ablation.kernel_search_propose == "metric"
    assert _settings(kernel_search_propose="front").ablation.kernel_search_propose == "front"


def test_build_settings_refuses_an_unknown_proposal() -> None:
    import click

    with pytest.raises(click.UsageError, match="invalid configuration"):
        _settings(kernel_search_propose="anneal")


def test_plan_reports_the_front_choice() -> None:
    from apostate.api import Apostate

    plan = Apostate(settings=_settings(kernel_search_propose="front")).plan()
    assert plan["kernel_search_propose"] == "front"


def test_cli_help_lists_the_560_surface() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in ("--gate-manifest-root", "--gate-manifest-include"):
        assert flag in result.output
    assert "front" in result.output
