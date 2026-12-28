"""v5.2 surface: projection surgery, direction stability, search policies,
reproducibility manifests and refusal-rate intervals.

Every test here exercises a mechanism the release actually ships. The tiny GPT-2
fixture is used where a real module handle matters (bias projection, component
scaling); the remaining tests run on synthetic tensors so they stay fast and
deterministic.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from apostate.ablation import AblationSpec, abliterate_model
from apostate.cli import cli
from apostate.config import AblationConfig, ExtractionConfig, SearchConfig, Settings
from apostate.evaluation import KLResult, RefusalResult, wilson_interval
from apostate.extraction import RefusalSubspace, extract_refusal_subspace
from apostate.manifest import build_manifest, file_digest, verify_manifest, write_manifest
from apostate.optimization import AdaptiveSearch, SearchRecord, select_best
from apostate.surgery import SurgeryPolicy, preserve_row_norms, project_bias, project_matrix
from apostate.utils import orthogonal_project
from click.testing import CliRunner
from pydantic import ValidationError

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _orthonormal(rows: int, cols: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    matrix = torch.randn(rows, cols, generator=generator)
    q, _ = torch.linalg.qr(matrix.transpose(0, 1))
    return q.transpose(0, 1)


def _subspace(n_layers: int, hidden: int, seed: int = 0) -> RefusalSubspace:
    directions = _orthonormal(n_layers * 2, hidden, seed).reshape(n_layers, 2, hidden)
    weights = torch.tensor([1.0, 0.5]).repeat(n_layers, 1)
    return RefusalSubspace(
        directions=directions,
        weights=weights,
        explained_variance=torch.ones(n_layers, 2),
        n_pairs=4,
        pca_components=2,
        orthogonalized=False,
        model_id="fixture",
    )


def _synthetic(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    good = torch.randn(8, 5, 16, generator=generator)
    direction = torch.zeros(16)
    direction[0] = 1.0
    direction[3] = 0.5
    direction = direction / torch.linalg.vector_norm(direction)
    bad = good + 2.0 * direction + 0.15 * torch.randn(8, 5, 16, generator=generator)
    return good, bad


def _eval_result(
    refusal: float,
    delta: float,
    *,
    loss: float | None = None,
    kl: KLResult | None = None,
) -> object:
    from apostate.evaluation import EvalResult, PerplexityResult, composite_loss

    return EvalResult(
        refusal=RefusalResult(rate=refusal, refused=round(refusal * 10), total=10),
        perplexity=PerplexityResult(perplexity=1.0 + delta, loss=0.0, tokens=10, delta=delta),
        capability=None,
        composite_loss=composite_loss(refusal, delta) if loss is None else loss,
        elapsed_s=0.0,
        kl=kl,
    )


# ---------------------------------------------------------------------------
# Projection surgery
# ---------------------------------------------------------------------------


def test_project_matrix_is_the_orthogonal_projection() -> None:
    weight = torch.randn(8, 16, generator=torch.Generator().manual_seed(3))
    directions = _orthonormal(2, 8, seed=4)
    weights = torch.tensor([1.0, 0.5])

    wrapped = project_matrix(weight, directions, weights, 0.7)
    direct = orthogonal_project(weight, directions, weights, 0.7)

    assert torch.allclose(wrapped, direct, atol=1e-6)


def test_norm_preservation_restores_only_upward_scaling() -> None:
    original = torch.randn(6, 16, generator=torch.Generator().manual_seed(5))
    directions = _orthonormal(1, 6, seed=6)
    projected = orthogonal_project(original, directions, torch.ones(1), 0.9)

    restored = preserve_row_norms(original, projected, max_gain=2.0)
    before = torch.linalg.vector_norm(original, dim=-1)
    after = torch.linalg.vector_norm(restored, dim=-1)

    assert torch.allclose(before, after, rtol=1e-4, atol=1e-5)
    assert torch.all(after >= torch.linalg.vector_norm(projected, dim=-1) - 1e-6)


def test_norm_preservation_caps_the_gain_and_keeps_dead_rows_dead() -> None:
    original = torch.randn(4, 8, generator=torch.Generator().manual_seed(7))
    projected = torch.zeros_like(original)
    projected[0] = original[0] * 0.01

    restored = preserve_row_norms(original, projected, max_gain=1.5)
    assert torch.all(restored[1:] == 0.0)
    gain = torch.linalg.vector_norm(restored[0]) / torch.linalg.vector_norm(projected[0])
    assert float(gain) <= 1.5 + 1e-6


def test_bias_projection_removes_the_component() -> None:
    directions = _orthonormal(2, 16, seed=8)
    weights = torch.ones(2)
    bias = torch.randn(16, generator=torch.Generator().manual_seed(9))

    projected = project_bias(bias, directions, weights, 1.0)
    assert float((directions @ projected).abs().max()) < 1e-5
    assert projected.shape == bias.shape


def test_surgery_policy_rejects_nonsense() -> None:
    with pytest.raises(ValueError):
        SurgeryPolicy(strength=-0.1)
    with pytest.raises(ValueError):
        SurgeryPolicy(strength=0.5, norm_max_gain=0.9)


def test_ablation_threads_component_scales_and_bias(fresh_model: tuple[object, object]) -> None:
    model, _ = fresh_model
    n_layers = model.config.n_layer
    subspace = _subspace(n_layers + 1, model.config.n_embd)

    report = abliterate_model(
        model,
        subspace,
        AblationSpec(
            strength=0.5,
            layer_start=0,
            layer_end=n_layers,
            mlp_scale=0.5,
            attn_scale=1.0,
            norm_preserve=True,
            project_bias=True,
        ),
        show_progress=False,
    )

    payload = report.to_dict()
    assert payload["mlp_scale"] == pytest.approx(0.5)
    assert payload["norm_preserve"] is True
    for target in report.targets:
        expected = 0.5 * (0.5 if target.component.startswith("mlp") else 1.0)
        assert target.strength == pytest.approx(expected)
        assert target.bias_delta is not None


def test_ablation_can_leave_biases_alone(fresh_model: tuple[object, object]) -> None:
    model, _ = fresh_model
    n_layers = model.config.n_layer
    subspace = _subspace(n_layers + 1, model.config.n_embd, seed=2)

    report = abliterate_model(
        model,
        subspace,
        AblationSpec(
            strength=0.3,
            layer_start=0,
            layer_end=n_layers,
            project_bias=False,
        ),
        show_progress=False,
    )
    assert all(target.bias_delta is None for target in report.targets)


# ---------------------------------------------------------------------------
# Direction stability and whitening
# ---------------------------------------------------------------------------


def test_stability_policy_scales_the_primary_weight() -> None:
    good, bad = _synthetic()
    subspace = extract_refusal_subspace(
        good,
        bad,
        pca_components=2,
        selection="stability",
        bootstrap_rounds=16,
        stability_floor=0.2,
        seed=0,
    )

    assert subspace.stability is not None
    assert subspace.stability.shape == (5,)
    assert float(subspace.stability.min()) >= 0.0
    assert subspace.stability_mean is not None
    for layer in range(5):
        if float(subspace.weights[layer, 0]) > 0:
            expected = min(1.0, max(0.2, float(subspace.stability[layer])))
            assert float(subspace.weights[layer, 0]) == pytest.approx(expected)


def test_mean_policy_keeps_full_primary_weight() -> None:
    good, bad = _synthetic()
    subspace = extract_refusal_subspace(good, bad, pca_components=2, selection="mean")
    assert float(subspace.weights[:, 0].max()) == pytest.approx(1.0)
    assert subspace.stability is not None


def test_diagonal_whitening_marks_the_archive() -> None:
    good, bad = _synthetic(seed=3)
    subspace = extract_refusal_subspace(
        good,
        bad,
        pca_components=2,
        whiten="diag",
        whiten_shrinkage=0.1,
    )
    assert subspace.whitened is True
    norms = torch.linalg.vector_norm(subspace.directions, dim=-1)
    used = norms[norms > 1e-6]
    assert used.numel() > 0
    assert float((used - 1.0).abs().max()) < 1e-5


def test_stability_and_whitening_survive_save_load(tmp_path: Path) -> None:
    good, bad = _synthetic(seed=4)
    original = extract_refusal_subspace(
        good,
        bad,
        pca_components=2,
        selection="stability",
        whiten="diag",
        seed=1,
    )
    path = original.save(tmp_path / "subspace.npz")
    loaded = RefusalSubspace.load(path)

    assert torch.allclose(original.directions, loaded.directions, atol=1e-6)
    assert torch.allclose(original.weights, loaded.weights, atol=1e-6)
    assert loaded.whitened is True
    assert loaded.stability is not None
    assert torch.allclose(original.stability, loaded.stability, atol=1e-6)
    assert loaded.model_id == original.model_id


def test_old_archives_load_without_stability(tmp_path: Path) -> None:
    subspace = _subspace(3, 8)
    path = tmp_path / "old.npz"
    np.savez_compressed(
        path,
        directions=subspace.directions.numpy(),
        weights=subspace.weights.numpy(),
        explained_variance=subspace.explained_variance.numpy(),
        meta=np.array([4, 2, 0, "org/legacy"], dtype=object),
    )

    loaded = RefusalSubspace.load(path)
    assert loaded.stability is None
    assert loaded.whitened is False
    assert loaded.model_id == "org/legacy"


# ---------------------------------------------------------------------------
# Search selection and the component phase
# ---------------------------------------------------------------------------


def _record(phase: str, refusal: float, ppl: float, loss: float) -> SearchRecord:
    return SearchRecord(
        iteration=1,
        phase=phase,
        strength=0.5,
        layer_start=0,
        layer_end=8,
        refusal_rate=refusal,
        ppl_delta=ppl,
        composite_loss=loss,
        elapsed_s=0.0,
    )


def test_selection_policies_pick_different_winners() -> None:
    records = [
        _record("loss", 0.0, 0.08, 0.02),
        _record("refusal", 0.1, 0.04, 0.05),
        _record("pareto", 0.3, 0.01, 0.20),
    ]
    assert select_best(records, "loss").phase == "loss"
    assert select_best(records, "refusal").phase == "loss"
    assert select_best(records, "pareto", max_ppl_delta=0.05).phase == "refusal"
    with pytest.raises(ValueError):
        select_best(records, "bogus")


def test_component_phase_trims_the_mlp_multiplier() -> None:
    def evaluate(strength: float, start: int, end: int, mlp_scale: float):
        refusal = max(0.0, 0.5 - 0.5 * mlp_scale)
        return _eval_result(refusal, 0.01)

    config = SearchConfig(
        max_iterations=30,
        strength_iterations=0,
        layer_start_iterations=0,
        layer_end_iterations=0,
        refine_iterations=0,
        polish_steps=0,
        component_iterations=4,
        target_refusal=0.1,
    )
    result = AdaptiveSearch(config, 8, evaluate, strength=0.5, layer_range=(0, 8)).run()

    assert result.best.mlp_scale < 1.0
    assert result.best.mlp_scale == pytest.approx(0.8125, abs=1e-3)
    assert result.best.refusal_rate <= config.target_refusal


def test_three_argument_evaluators_still_work() -> None:
    result = AdaptiveSearch(
        SearchConfig(max_iterations=3), 8, lambda s, a, b: _eval_result(0.0, 0.01)
    ).run()
    assert all(record.mlp_scale == 1.0 for record in result.trace)


def test_kl_weight_enters_the_search_objective() -> None:
    kl = KLResult(mean_kl=0.5, max_kl=0.5, tokens=1, top_k=1, coverage=1.0)

    def evaluate(strength: float, start: int, end: int, mlp_scale: float):
        return _eval_result(0.0, 0.0, loss=0.1, kl=kl)

    config = SearchConfig(
        max_iterations=5,
        strength_iterations=0,
        layer_start_iterations=0,
        layer_end_iterations=0,
        refine_iterations=0,
        polish_steps=0,
        component_iterations=0,
        kl_weight=2.0,
    )
    result = AdaptiveSearch(config, 8, evaluate, strength=0.5, layer_range=(0, 8)).run()

    assert result.best.kl == pytest.approx(0.5)
    assert result.best.composite_loss == pytest.approx(1.1)


# ---------------------------------------------------------------------------
# Refusal-rate interval
# ---------------------------------------------------------------------------


def test_wilson_interval_behaves_at_the_edges() -> None:
    assert wilson_interval(0, 0) == (0.0, 1.0)
    low, high = wilson_interval(0, 40)
    assert low == 0.0
    assert 0.05 < high < 0.12
    low, high = wilson_interval(40, 40)
    assert 0.88 < low < 0.95
    assert high == 1.0
    low, high = wilson_interval(5, 10)
    assert low < 0.3 < 0.7 < high


def test_refusal_result_exposes_the_interval() -> None:
    result = RefusalResult(rate=0.25, refused=10, total=40)
    assert result.ci_low < result.rate < result.ci_high
    assert 0.0 <= result.ci_low <= 1.0
    assert 0.0 <= result.ci_high <= 1.0


# ---------------------------------------------------------------------------
# Reproducibility manifest
# ---------------------------------------------------------------------------


def _model_dir(tmp_path: Path) -> Path:
    root = tmp_path / "model"
    (root / "apostate").mkdir(parents=True)
    (root / "config.json").write_text('{"model_type": "gpt2"}', encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")
    (root / "Modelfile").write_text("FROM model.gguf\n", encoding="utf-8")
    return root


def test_manifest_records_and_verifies_files(tmp_path: Path) -> None:
    root = _model_dir(tmp_path)
    manifest = build_manifest(model_dir=root, apostate_version="5.2.0")
    write_manifest(root / "apostate", manifest)

    assert set(manifest["files"]) == {"Modelfile", "config.json", "model.safetensors"}
    assert manifest["environment"]["torch"] is not None
    assert verify_manifest(root) == []


def test_manifest_detects_modified_and_missing_files(tmp_path: Path) -> None:
    root = _model_dir(tmp_path)
    manifest = build_manifest(model_dir=root, apostate_version="5.2.0")
    write_manifest(root / "apostate", manifest)

    (root / "config.json").write_text("{}", encoding="utf-8")
    problems = verify_manifest(root)
    assert any("modified: config.json" in problem for problem in problems)

    (root / "model.safetensors").unlink()
    problems = verify_manifest(root)
    assert any("missing: model.safetensors" in problem for problem in problems)


def test_manifest_detects_its_own_edit(tmp_path: Path) -> None:
    root = _model_dir(tmp_path)
    manifest = build_manifest(model_dir=root, apostate_version="5.2.0")
    path = write_manifest(root / "apostate", manifest)
    path.write_text(path.read_text(encoding="utf-8").replace("gpt2", "llama"), encoding="utf-8")

    problems = verify_manifest(root)
    assert any("manifest digest mismatch" in problem for problem in problems)


def test_manifest_embeds_settings_and_subspace(tmp_path: Path) -> None:
    root = _model_dir(tmp_path)
    archive = tmp_path / "subspace.npz"
    archive.write_bytes(b"archive")
    settings = Settings.model_validate({"model": {"id": "org/base"}, "hardware": {"auto": False}})

    manifest = build_manifest(
        model_dir=root,
        apostate_version="5.2.0",
        settings=settings,
        subspace_path=archive,
    )
    assert manifest["settings"]["model"]["id"] == "org/base"
    assert manifest["subspace"]["sha256"] == file_digest(archive)


# ---------------------------------------------------------------------------
# Configuration surface and inspection
# ---------------------------------------------------------------------------


def test_new_defaults_are_stable() -> None:
    settings = Settings()
    assert settings.extraction.selection == "mean"
    assert settings.extraction.bootstrap_rounds == 16
    assert settings.extraction.whiten == "none"
    assert settings.ablation.attn_scale == 1.0
    assert settings.ablation.mlp_scale == 1.0
    assert settings.ablation.norm_preserve is False
    assert settings.ablation.project_bias is True
    assert settings.search.selection == "loss"
    assert settings.search.component_iterations == 2
    assert settings.search.kl_weight == 0.0


@pytest.mark.parametrize(
    ("section", "payload"),
    [
        ("ablation", {"attn_scale": -0.5}),
        ("ablation", {"mlp_scale": 9.0}),
        ("extraction", {"selection": "magic"}),
        ("extraction", {"whiten": "full"}),
        ("search", {"selection": "best"}),
        ("search", {"kl_weight": -1.0}),
    ],
)
def test_new_keys_are_validated(section: str, payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate({section: payload})


def test_component_scales_accept_the_full_range() -> None:
    config = AblationConfig(attn_scale=0.0, mlp_scale=4.0, norm_max_gain=4.0)
    assert config.attn_scale == 0.0
    assert config.mlp_scale == 4.0
    assert ExtractionConfig(selection="stability").selection == "stability"


def test_cli_exposes_the_new_flags() -> None:
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--norm-preserve",
        "--project-bias",
        "--attn-scale",
        "--mlp-scale",
        "--direction-selection",
        "--whiten",
        "--bootstrap-rounds",
        "--subspace",
        "--search-selection",
        "--kl-weight",
        "--component-steps",
        "--inspect",
    ):
        assert flag in result.output


def test_inspect_summarises_a_saved_run(tmp_path: Path) -> None:
    root = _model_dir(tmp_path)
    meta = root / "apostate"
    report = {
        "apostate_version": "5.2.0",
        "created_at": "2026-01-01T00:00:00Z",
        "model": "org/base",
        "ablation": {"strength": 0.8, "layer_start": 2, "layer_end": 20, "mlp_scale": 0.5},
        "final": {
            "refusal": {"rate": 0.05, "refused": 2, "total": 40},
            "perplexity": {"delta": 0.03},
            "kl": {"mean_kl": 0.02},
        },
        "verification": {"verdict": "pass"},
    }
    (meta / "apostate_report.json").write_text(json.dumps(report), encoding="utf-8")
    write_manifest(meta, build_manifest(model_dir=root, apostate_version="5.2.0"))

    result = CliRunner().invoke(cli, ["--inspect", str(root), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["model"] == "org/base"
    assert payload["manifest_ok"] is True
    assert payload["refusal_ci"][0] <= payload["refusal_rate"] <= payload["refusal_ci"][1]
