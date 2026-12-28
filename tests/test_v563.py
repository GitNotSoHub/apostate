"""v5.6.3 — the full sweep: density stops the search, trials carry their run so
a mixed study can be restricted, schema 5 refuses a newer record, partial model
identity can be refused, bundles localize themselves, discovery names ambiguity,
and the level comparison reports its scale ratio.

Mechanisms under test:
1. ``front_target`` stops with ``front-covered``; invalid targets are refused.
2. ``KernelTrial.run`` round-trips and ``append_study`` tags new trials.
3. ``restrict_to_majority`` keeps the majority question and its trials.
4. Study schema 5; a newer schema is refused.
5. A partial model identity is named, and ``require_digest`` refuses it.
6. ``compare_replays`` reports ``level_ratio``.
7. ``find_manifests`` enumerates; the CLI refuses ambiguity.
8. Bundles rewrite their root and verify in place; signatures survive re-signing.
9. The CLI restricts a study; settings, plan and help carry the new surface.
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
    append_study,
    compare_replays,
    export_study,
    refine_kernel,
    replay_study,
)
from apostate.manifest import (
    build_gate_manifest,
    bundle_gate_manifest,
    find_manifest,
    find_manifests,
    load_gate_manifest,
    sign_gate_manifest,
    verify_gate_manifest,
    verify_gate_signature,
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
# density-aware stopping
# ---------------------------------------------------------------------------


def _flat_tradeoff(peak: float, width: float) -> tuple[float, dict[str, float]]:
    # A constant score with a pure refusal/KL trade-off: every measured shape is
    # on the front, and no pass can gain.
    return 1.0, {"refusal": float(peak), "kl": 1.0 - float(peak)}


def test_front_target_stops_a_covered_search() -> None:
    result = refine_kernel(
        _flat_tradeoff,
        start_peak=0.5,
        start_width=0.5,
        peak_steps=2,
        width_steps=2,
        budget=40,
        propose="front",
        front_target=1.0,
    )
    assert result.stop_reason == "front-covered"
    assert result.evaluations < 40
    assert result.to_dict()["front_density"] == pytest.approx(1.0)


def test_front_target_is_validated() -> None:
    with pytest.raises(ValueError, match="front_target must be in"):
        refine_kernel(_flat_tradeoff, front_target=0.0)
    with pytest.raises(ValueError, match="front_target must be in"):
        refine_kernel(_flat_tradeoff, front_target=1.5)


# ---------------------------------------------------------------------------
# run identity and restriction
# ---------------------------------------------------------------------------


def test_append_study_tags_trials_with_their_run(tmp_path: Path) -> None:
    path = tmp_path / "study.json"
    append_study(path, _result([(0.5, 0.5, 1.0)]), run="a")
    study = KernelStudy.from_dict(json.loads(path.read_text(encoding="utf-8")))
    assert study.trials[0].run == "a"
    assert study.to_dict()["trials"][0]["run"] == "a"


def test_restrict_to_majority_drops_minority_runs_and_trials(tmp_path: Path) -> None:
    path = tmp_path / "study.json"
    append_study(
        path,
        _result([(0.5, 0.5, 1.0)]),
        run="a",
        prompt_digest="d1",
        model="m1",
    )
    append_study(
        path,
        _result([(0.6, 0.6, 0.9)]),
        run="b",
        prompt_digest="d1",
        model="m1",
    )
    append_study(
        path,
        _result([(0.7, 0.7, 0.8)]),
        run="c",
        prompt_digest="d2",
        model="m1",
    )
    study = KernelStudy.from_dict(json.loads(path.read_text(encoding="utf-8")))
    restricted = study.restrict_to_majority()
    assert [row["run"] for row in restricted.runs] == ["a", "b"]
    assert [trial.run for trial in restricted.trials] == ["a", "b"]
    assert len(study.trials) == 3


# ---------------------------------------------------------------------------
# schema 4
# ---------------------------------------------------------------------------


def test_study_schema_is_four() -> None:
    payload = KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)]).to_dict()
    assert payload["schema"] == 5


def test_a_newer_study_schema_is_refused() -> None:
    with pytest.raises(ValueError, match="newer than this build"):
        KernelStudy.from_dict({"schema": 6, "trials": []})
    assert KernelStudy.from_dict({"schema": 3, "trials": []}).trials == []


# ---------------------------------------------------------------------------
# partial identity
# ---------------------------------------------------------------------------


def _digest_study() -> KernelStudy:
    return KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)], model="model-a", model_digest="d1")


def test_partial_identity_falls_back_to_the_name() -> None:
    report = replay_study(_digest_study(), lambda peak, width: 1.0, model="model-a")
    assert report.model_identity == "partial"
    assert report.model_match is True
    assert report.verdict == "match"


def test_require_digest_refuses_a_partial_claim() -> None:
    calls: list[float] = []

    def evaluate(peak: float, width: float) -> float:
        calls.append(peak)
        return 1.0

    report = replay_study(_digest_study(), evaluate, model="model-a", require_digest=True)
    assert report.verdict == "model-identity"
    assert report.error is not None
    assert calls == []


def test_allow_model_mismatch_overrides_require_digest() -> None:
    report = replay_study(
        _digest_study(),
        lambda peak, width: 1.0,
        model="model-a",
        require_digest=True,
        allow_model_mismatch=True,
    )
    assert report.verdict == "match"
    assert report.model_identity == "partial"


# ---------------------------------------------------------------------------
# level ratio
# ---------------------------------------------------------------------------


def _rows(replayed: float, secondary: float) -> tuple[ReplayReport, ReplayReport]:
    primary = ReplayReport(
        trials=[
            {
                "peak": 0.5,
                "width": 0.5,
                "recorded": 1.0,
                "replayed": replayed,
                "delta": replayed - 1.0,
                "within": True,
            },
            {
                "peak": 0.7,
                "width": 0.7,
                "recorded": 1.0,
                "replayed": replayed / 2.0,
                "delta": replayed / 2.0 - 1.0,
                "within": True,
            },
        ]
    )
    other = ReplayReport(
        trials=[
            {
                "peak": 0.5,
                "width": 0.5,
                "recorded": 1.0,
                "replayed": secondary,
                "delta": secondary - 1.0,
                "within": True,
            },
            {
                "peak": 0.7,
                "width": 0.7,
                "recorded": 1.0,
                "replayed": secondary,
                "delta": secondary - 1.0,
                "within": True,
            },
        ]
    )
    return primary, other


def test_level_ratio_reports_the_scale_relation() -> None:
    primary, secondary = _rows(2.0, 4.0)
    comparison = compare_replays(primary, secondary)
    # Ratios are 2/4 = 0.5 and 1/4 = 0.25; median is 0.375.
    assert comparison.level_ratio == pytest.approx(0.375)
    assert comparison.to_dict()["level_ratio"] == pytest.approx(0.375)


# ---------------------------------------------------------------------------
# manifest enumeration and bundles
# ---------------------------------------------------------------------------


def test_find_manifests_enumerates_every_layout(tmp_path: Path) -> None:
    first = tmp_path / "run1" / "manifest.json"
    first.parent.mkdir()
    first.write_text("{}\n", encoding="utf-8")
    second = tmp_path / "run2" / "manifest.json"
    second.parent.mkdir()
    second.write_text("{}\n", encoding="utf-8")
    found = find_manifests(tmp_path)
    assert found == [first, second]
    assert find_manifest(tmp_path) == first


def test_bundle_localizes_and_verifies_without_a_root(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    study = root / "study.json"
    study.write_text('{"trials": []}\n', encoding="utf-8")
    manifest = build_gate_manifest(
        {"study": study}, apostate_version="5.6.9", root=root, portable=True
    )
    target = tmp_path / "bundle"
    path = bundle_gate_manifest(target, manifest, root)
    loaded = load_gate_manifest(path)
    assert loaded is not None
    assert loaded["root"] == str(target.resolve())
    assert verify_gate_manifest(loaded) == []


def test_bundle_reapplies_a_signature_only_with_a_key(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    study = root / "study.json"
    study.write_text('{"trials": []}\n', encoding="utf-8")
    manifest = build_gate_manifest(
        {"study": study}, apostate_version="5.6.9", root=root, portable=True
    )
    signed = sign_gate_manifest(manifest, "key")
    unsigned_bundle = tmp_path / "unsigned"
    path = bundle_gate_manifest(unsigned_bundle, signed, root)
    loaded = load_gate_manifest(path)
    assert loaded is not None
    assert "signature" not in loaded
    signed_bundle = tmp_path / "signed"
    path = bundle_gate_manifest(signed_bundle, signed, root, sign_key="key")
    loaded = load_gate_manifest(path)
    assert loaded is not None
    assert verify_gate_signature(loaded, "key") is True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_refuses_ambiguous_checkpoint_manifests(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    study = export_study(root / "study.json", KernelStudy(trials=[KernelTrial(0.5, 0.5, 1.0)]))
    model = tmp_path / "model"
    for name in ("run1", "run2"):
        candidate = model / name / "manifest.json"
        candidate.parent.mkdir(parents=True)
        candidate.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "models"
    output.mkdir()
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(study),
            "--gate-manifest-model",
            str(model),
            "--gate-manifest-root",
            str(root),
            "--gate-manifest",
            str(tmp_path / "gate.json"),
            "--output-dir",
            str(output),
            "--json",
        ],
    )
    assert result.exit_code != 0
    assert "multiple checkpoint manifests" in result.output


def test_cli_restricts_a_study_to_its_majority(tmp_path: Path) -> None:
    path = tmp_path / "study.json"
    append_study(path, _result([(0.5, 0.5, 1.0)]), run="a", prompt_digest="d1")
    append_study(path, _result([(0.6, 0.6, 0.9)]), run="b", prompt_digest="d1")
    append_study(path, _result([(0.7, 0.7, 0.8)]), run="c", prompt_digest="d2")
    out = tmp_path / "restricted.json"
    output = tmp_path / "models"
    output.mkdir()
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        [
            "--kernel-study-audit",
            str(path),
            "--kernel-study-restrict-majority",
            "--kernel-study-restrict-out",
            str(out),
            "--output-dir",
            str(output),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)["study_restrict"]
    assert payload["trials_before"] == 3
    assert payload["trials_after"] == 2
    restricted = KernelStudy.from_dict(json.loads(out.read_text(encoding="utf-8")))
    assert [trial.run for trial in restricted.trials] == ["a", "b"]


# ---------------------------------------------------------------------------
# model digest and surface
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


def test_model_digest_covers_weight_layout(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}\n", encoding="utf-8")
    weights = model / "model.safetensors"
    weights.write_bytes(b"a" * 10)
    settings = _settings(model=str(model))
    baseline = _model_digest(settings)
    assert baseline is not None
    assert _model_digest(_settings(model=str(model))) == baseline
    weights.write_bytes(b"a" * 20)
    assert _model_digest(settings) != baseline
    index = model / "model.safetensors.index.json"
    index.write_text('{"weight_map": {}}\n', encoding="utf-8")
    assert _model_digest(settings) != baseline


def test_version_is_563() -> None:
    assert __version__ == "6.6.6"


def test_build_settings_carries_the_563_fields() -> None:
    settings = _settings(
        kernel_search_front_target=0.8,
        kernel_study_replay_require_digest=True,
    )
    assert settings.ablation.kernel_search_front_target == pytest.approx(0.8)
    assert settings.ablation.kernel_study_replay_require_digest is True


def test_plan_reports_the_563_fields() -> None:
    from apostate.api import Apostate

    plan = Apostate(
        settings=_settings(
            kernel_search_front_target=0.8,
            kernel_study_replay_require_digest=True,
        )
    ).plan()
    assert plan["kernel_search_front_target"] == pytest.approx(0.8)
    assert plan["kernel_study_replay_require_digest"] is True


def test_cli_help_lists_the_563_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--kernel-search-front-target",
        "--kernel-study-replay-require-digest",
        "--kernel-study-restrict-majority",
        "--kernel-study-restrict-out",
    ):
        assert flag in result.output
