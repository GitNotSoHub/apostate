"""v5.6.4 sweep â€” acquisition front ranking, opt-in weight hashing, exact run
identity, deterministic majority ties, bundle sidecars, custom metadata, and
affine calibration diagnostics.

Mechanisms under test:
1. ``front_policy="acquisition"`` ranks candidates and drives a search.
2. ``model.digest_weights`` hashes weight content; layout stays stable.
3. ``run_id`` distinguishes duplicate run names; restriction uses it.
4. Study schema 5; a newer schema is refused.
5. Audit ties are named and resolved lexicographically.
6. Bundles write ``manifest.sha256``; ``verify_bundle_digest`` checks it.
7. ``--gate-manifest-model-metadata`` finds a custom layout.
8. Calibration slope/intercept recover an affine relation.
9. Settings, plan and help carry the new surface.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from apostate.cli import _model_digest, build_settings
from apostate.kernel_search import (
    KernelSearchResult,
    KernelStudy,
    KernelTrial,
    ReplayReport,
    _front_candidates,
    append_study,
    audit_study,
    compare_replays,
    export_study,
    refine_kernel,
)
from apostate.manifest import (
    build_gate_manifest,
    bundle_gate_manifest,
    verify_bundle_digest,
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


def _tradeoff(peak: float, width: float) -> tuple[float, dict[str, float]]:
    score = (peak - 0.9) ** 2 + (width - 0.9) ** 2
    return score, {"refusal": float(peak), "kl": float(width)}


# ---------------------------------------------------------------------------
# acquisition policy
# ---------------------------------------------------------------------------


def _policy_trials() -> list[KernelTrial]:
    return [
        KernelTrial(0.6, 0.5, 0.0, metrics={"refusal": 0.5, "kl": 0.5}),
        KernelTrial(0.1, 0.9, 1.0, metrics={"refusal": 0.1, "kl": 0.9}),
        KernelTrial(0.9, 0.1, 1.0, metrics={"refusal": 0.9, "kl": 0.1}),
    ]


def test_acquisition_policy_ranks_candidates() -> None:
    candidates = _front_candidates(_policy_trials(), (0.05, 0.95), (0.1, 1.0), policy="acquisition")
    assert candidates
    assert all(0.05 <= peak <= 0.95 for peak, _ in candidates)
    assert all(0.1 <= width <= 1.0 for _, width in candidates)


def test_acquisition_policy_drives_a_search() -> None:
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


def test_unknown_front_policy_names_the_choices() -> None:
    with pytest.raises(ValueError, match="acquisition"):
        refine_kernel(_tradeoff, propose="front", front_policy="spiral")


# ---------------------------------------------------------------------------
# content hashing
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


def test_weight_content_hashing_is_opt_in(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}\n", encoding="utf-8")
    weights = model / "model.safetensors"
    payload = bytearray(b"a" * 2_000_000)
    weights.write_bytes(bytes(payload))
    layout = _model_digest(_settings(model=str(model)))
    content = _model_digest(_settings(model=str(model), model_digest_weights=True))
    assert layout is not None
    assert content is not None
    payload[100_000] = ord("b")
    weights.write_bytes(bytes(payload))
    assert _model_digest(_settings(model=str(model))) == layout
    assert _model_digest(_settings(model=str(model), model_digest_weights=True)) != content


# ---------------------------------------------------------------------------
# run identity and restriction
# ---------------------------------------------------------------------------


def test_duplicate_run_names_are_separated_by_run_id(tmp_path: Path) -> None:
    path = tmp_path / "study.json"
    append_study(path, _result([(0.5, 0.5, 1.0)]), run="demo", prompt_digest="d1")
    append_study(path, _result([(0.6, 0.6, 0.9)]), run="demo", prompt_digest="d2")
    study = KernelStudy.from_dict(json.loads(path.read_text(encoding="utf-8")))
    assert study.trials[0].run_id is not None
    assert study.trials[0].run_id != study.trials[1].run_id
    restricted = study.restrict_to_majority()
    # Two questions tie; the lexicographic majority is d1, so its trial stays.
    assert len(restricted.trials) == 1
    assert restricted.trials[0].run_id == study.trials[0].run_id


def test_study_schema_is_five() -> None:
    payload = KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)]).to_dict()
    assert payload["schema"] == 5


def test_a_newer_study_schema_is_refused() -> None:
    with pytest.raises(ValueError, match="newer than this build"):
        KernelStudy.from_dict({"schema": 6, "trials": []})
    assert KernelStudy.from_dict({"schema": 4, "trials": []}).trials == []


# ---------------------------------------------------------------------------
# audit ties
# ---------------------------------------------------------------------------


def test_audit_names_a_tie_and_resolves_it_lexicographically() -> None:
    study = KernelStudy(
        trials=[KernelTrial(0.5, 0.5, 1.0)],
        runs=[
            {"run": "a", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "d2", "model": "m2"},
            {"run": "b", "best_peak": 0.5, "best_width": 0.5, "prompt_digest": "d1", "model": "m1"},
        ],
    )
    audit = audit_study(study)
    assert audit.prompt_tie is True
    assert audit.model_tie is True
    assert audit.majority_prompt_digest == "d1"
    assert audit.majority_model == "m1"


# ---------------------------------------------------------------------------
# bundle sidecar and calibration
# ---------------------------------------------------------------------------


def test_bundle_writes_and_verifies_its_sidecar(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    study = root / "study.json"
    study.write_text('{"trials": []}\n', encoding="utf-8")
    manifest = build_gate_manifest(
        {"study": study}, apostate_version="5.6.9", root=root, portable=True
    )
    target = tmp_path / "bundle"
    path = bundle_gate_manifest(target, manifest, root)
    assert (target / "manifest.sha256").is_file()
    assert verify_bundle_digest(path) == []
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert verify_bundle_digest(path) == ["manifest.sha256 does not match manifest.json"]


def test_calibration_recovers_an_affine_relation() -> None:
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
    comparison = compare_replays(primary, secondary)
    assert comparison.calibration_slope == pytest.approx(2.0)
    assert comparison.calibration_intercept == pytest.approx(1.0)
    assert comparison.to_dict()["calibration_slope"] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_uses_a_custom_metadata_directory(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    study = export_study(root / "study.json", KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)]))
    model = tmp_path / "model"
    metadata = model / "runmeta"
    metadata.mkdir(parents=True)
    (metadata / "manifest.json").write_text("{}\n", encoding="utf-8")
    gate = tmp_path / "gate.json"
    output = tmp_path / "models"
    output.mkdir()
    from apostate.cli import cli

    written = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(study),
            "--gate-manifest-model",
            str(model),
            "--gate-manifest-model-metadata",
            "runmeta",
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


def test_version_is_564() -> None:
    assert __version__ == "6.6.6"


def test_build_settings_carries_the_564_fields() -> None:
    settings = _settings(kernel_search_front_policy="acquisition", model_digest_weights=True)
    assert settings.ablation.kernel_search_front_policy == "acquisition"
    assert settings.model.digest_weights is True


def test_plan_reports_the_564_fields() -> None:
    from apostate.api import Apostate

    plan = Apostate(
        settings=_settings(kernel_search_front_policy="acquisition", model_digest_weights=True)
    ).plan()
    assert plan["kernel_search_front_policy"] == "acquisition"
    assert plan["model_digest_weights"] is True


def test_cli_help_lists_the_564_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in ("--model-digest-weights", "--gate-manifest-model-metadata"):
        assert flag in result.output
    assert "acquisition" in result.output
