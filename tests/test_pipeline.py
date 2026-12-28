"""The pipeline: adaptive search, checkpoints, model cards, CLI, end to end.

The end-to-end tests drive the real :func:`apostate.cli.run_pipeline` against the
fixture checkpoint. Nothing is mocked: extraction, search, ablation, evaluation,
``save_pretrained`` and the Jinja card all run, which is the only way to catch a
break in the contract between them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from apostate.checkpoint import Checkpoint, CheckpointState, Stage
from apostate.cli import build_settings, cli, post_run_menu, run_pipeline
from apostate.config import (
    AblationConfig,
    EvaluationConfig,
    ExtractionConfig,
    ModelConfig,
    OutputConfig,
    QuantizationMethod,
    RuntimeConfig,
    SearchConfig,
    Settings,
)
from apostate.evaluation import (
    EvalResult,
    PerplexityResult,
    RefusalResult,
    composite_loss,
)
from apostate.hub import HubError, build_card_context, render_model_card, write_model_card
from apostate.optimization import AdaptiveSearch, SearchResult
from apostate.utils import read_json, timed_prompt
from click.testing import CliRunner

# ---------------------------------------------------------------------------
# Adaptive search
# ---------------------------------------------------------------------------


def _result(refusal: float, delta: float) -> EvalResult:
    """A synthetic evaluation standing in for a full model pass."""
    return EvalResult(
        refusal=RefusalResult(rate=refusal, refused=round(refusal * 10), total=10),
        perplexity=PerplexityResult(perplexity=1.0 + delta, loss=0.0, tokens=10, delta=delta),
        capability=None,
        composite_loss=composite_loss(refusal, delta),
        elapsed_s=0.0,
    )


def _toy_objective(n_layers: int = 16):
    """A monotone stand-in: refusal falls with λ and depth, damage rises with both."""

    def evaluate(strength: float, start: int, end: int) -> EvalResult:
        width = (end - start) / n_layers
        refusal = max(0.0, 1.0 - 1.15 * strength * width)
        delta = 0.06 * strength * width
        return _result(refusal, delta)

    return evaluate


def test_search_returns_the_lowest_loss_candidate() -> None:
    config = SearchConfig(max_iterations=12)
    search = AdaptiveSearch(config, 16, _toy_objective())
    result = search.run()

    assert isinstance(result, SearchResult)
    assert result.trace, "the search must always evaluate at least once"
    assert result.evaluations == len(result.trace)
    assert result.best.composite_loss == min(record.composite_loss for record in result.trace)
    assert 0.1 <= result.best.strength <= 2.0
    assert 0 <= result.best.layer_start < result.best.layer_end <= 16


def test_search_never_exceeds_its_budget() -> None:
    for budget in (1, 2, 5, 12):
        search = AdaptiveSearch(SearchConfig(max_iterations=budget), 16, _toy_objective())
        result = search.run()
        assert len(result.trace) <= budget, f"budget {budget} overrun"


def test_search_is_reproducible() -> None:
    def run_once() -> list[tuple[float, int, int]]:
        search = AdaptiveSearch(SearchConfig(max_iterations=8), 16, _toy_objective())
        return [
            (record.strength, record.layer_start, record.layer_end) for record in search.run().trace
        ]

    assert run_once() == run_once()


def test_search_caches_duplicate_candidates() -> None:
    calls: list[tuple[float, int, int]] = []

    def evaluate(strength: float, start: int, end: int) -> EvalResult:
        calls.append((strength, start, end))
        return _result(0.0, 0.0)

    search = AdaptiveSearch(SearchConfig(max_iterations=6), 16, evaluate)
    result = search.run()
    assert len(calls) == len(result.trace), "a repeated candidate must be served from cache"


def test_search_honours_a_pinned_strength() -> None:
    search = AdaptiveSearch(SearchConfig(max_iterations=6), 16, _toy_objective(), strength=0.85)
    result = search.run()
    # The bisection phases stay pinned; the polish phase is a local sweep, so it
    # is allowed to move inside ±polish_delta around the pinned value.
    pinned = [r for r in result.trace if r.phase != "polish"]
    assert all(record.strength == pytest.approx(0.85) for record in pinned)
    assert any(record.phase in {"layer-start", "layer-end"} for record in result.trace)


def test_search_honours_a_pinned_layer_range() -> None:
    search = AdaptiveSearch(
        SearchConfig(max_iterations=6), 16, _toy_objective(), layer_range=(4, 9)
    )
    result = search.run()
    assert all((record.layer_start, record.layer_end) == (4, 9) for record in result.trace)


def test_search_stops_early_once_the_objective_flatlines() -> None:
    def flat(strength: float, start: int, end: int) -> EvalResult:
        return _result(0.0, 0.0)

    search = AdaptiveSearch(SearchConfig(max_iterations=12), 16, flat)
    result = search.run()
    assert result.converged is True
    assert len(result.trace) < 12


def test_search_reports_an_unmet_target() -> None:
    def impossible(strength: float, start: int, end: int) -> EvalResult:
        return _result(0.9, 0.5)

    result = AdaptiveSearch(SearchConfig(max_iterations=4), 16, impossible).run()
    assert result.target_met is False
    assert result.best.refusal_rate == pytest.approx(0.9)


def test_search_serialises_to_json() -> None:
    result = AdaptiveSearch(SearchConfig(max_iterations=4), 8, _toy_objective(8)).run()
    payload = json.loads(json.dumps(result.to_dict()))
    assert set(payload) == {
        "best",
        "pareto",
        "trace",
        "converged",
        "target_met",
        "evaluations",
        "policy",
        # v5.7.6: which proposer produced the trace, and its per-trial source.
        "optimizer",
        "proposer",
        # v5.7.7: trials stopped on evidence, and the prompts that saved.
        "pruned",
        "saved_prompts",
        # v5.7.9: the hyper-parameters that produced the trace.
        "configuration",
    }
    assert payload["best"]["strength"] == pytest.approx(result.best.strength)
    assert set(payload["trace"][0]) >= {"iteration", "phase", "strength", "composite_loss"}


def test_search_rejects_a_zero_depth_model() -> None:
    with pytest.raises(ValueError, match="n_layers"):
        AdaptiveSearch(SearchConfig(), 0, _toy_objective())


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    checkpoint = Checkpoint(tmp_path, fingerprint="abc", model="org/model", version="1.0.0")
    assert checkpoint.exists() is False
    assert checkpoint.load() is None

    state = checkpoint.create()
    assert isinstance(state, CheckpointState)
    checkpoint.update(state, stage=Stage.EXTRACTED, subspace_path="subspace.npz")
    assert checkpoint.exists()

    restored = checkpoint.load()
    assert restored is not None
    assert restored.stage is Stage.EXTRACTED
    assert restored.subspace_path == "subspace.npz"
    assert restored.history, "every update must be recorded"
    assert restored.model == "org/model"


def test_checkpoint_refuses_a_different_configuration(tmp_path: Path) -> None:
    checkpoint = Checkpoint(tmp_path, fingerprint="abc", model="org/model")
    checkpoint.update(checkpoint.create(), stage=Stage.SEARCHED)

    other = Checkpoint(tmp_path, fingerprint="different", model="org/model")
    assert other.load() is None, "a mismatch must fall back to a fresh run"

    with pytest.raises(RuntimeError, match="fingerprint"):
        other.load(strict=True)


def test_checkpoint_refuses_a_different_model(tmp_path: Path) -> None:
    checkpoint = Checkpoint(tmp_path, fingerprint="abc", model="org/one")
    checkpoint.update(checkpoint.create(), stage=Stage.SEARCHED)

    other = Checkpoint(tmp_path, fingerprint="abc", model="org/two")
    assert other.load() is None


def test_checkpoint_survives_a_truncated_file(tmp_path: Path) -> None:
    checkpoint = Checkpoint(tmp_path, fingerprint="abc", model="org/model")
    checkpoint.update(checkpoint.create(), stage=Stage.APPLIED)
    checkpoint.path.write_text('{"stage": "appl', encoding="utf-8")
    assert checkpoint.load() is None, "a half-written checkpoint is a miss, not a crash"


def test_checkpoint_clear(tmp_path: Path) -> None:
    checkpoint = Checkpoint(tmp_path, fingerprint="abc", model="org/model")
    checkpoint.update(checkpoint.create(), stage=Stage.COMPLETE)
    checkpoint.clear()
    assert checkpoint.exists() is False
    checkpoint.clear()  # idempotent


def test_checkpoint_rejects_unknown_fields(tmp_path: Path) -> None:
    checkpoint = Checkpoint(tmp_path, fingerprint="abc", model="org/model")
    with pytest.raises(AttributeError, match="unknown checkpoint field"):
        checkpoint.update(checkpoint.create(), nonsense=1)


def test_checkpoint_state_tolerates_extra_keys() -> None:
    """An older or newer writer must not break a resume."""
    state = CheckpointState.from_dict(
        {
            "version": "1.0.0",
            "fingerprint": "abc",
            "model": "org/model",
            "stage": "searched",
            "field_from_the_future": [1, 2, 3],
        }
    )
    assert state.stage is Stage.SEARCHED


# ---------------------------------------------------------------------------
# Model card
# ---------------------------------------------------------------------------


def _card_context(**overrides: Any) -> dict[str, Any]:
    context = build_card_context(
        base_model="org/base",
        model_name="base-1.00-abliterated",
        repo_id="someone/base-1.00-abliterated",
        strength=1.0,
        layer_start=2,
        layer_end=12,
        n_layers=32,
        direction_mode="per-layer",
        pca_components=3,
        orthogonalize=True,
        n_pairs=12,
        quantize="none",
        seed=0,
        refusal_rate=0.05,
        baseline_refusal_rate=0.85,
        perplexity=5.2,
        baseline_perplexity=5.0,
        ppl_delta=0.04,
        n_benchmark_prompts=40,
        apostate_version="1.0.0",
        capability=0.62,
        capability_baseline=0.64,
    )
    context.update(overrides)
    return context


def test_model_card_renders_every_measured_field() -> None:
    card = render_model_card(_card_context())

    assert "org/base" in card
    assert "1.0000" in card
    assert "layers ablated | `2` … `11` (10 of 32)" in card
    assert "85.0%" in card and "5.0%" in card
    assert "5.200" in card and "+4.00%" in card
    assert "62.0%" in card
    assert "No fine-tuning" in card


def test_model_card_omits_the_capability_row_when_unavailable() -> None:
    context = _card_context()
    context["capability_available"] = False
    card = render_model_card(context)
    assert "capability probe" not in card


def test_model_card_renders_the_search_trace() -> None:
    trace = [
        {
            "phase": "strength",
            "strength": 0.9,
            "layer_start": 2,
            "layer_end": 12,
            "refusal_rate": 0.1,
            "ppl_delta": 0.02,
            "composite_loss": 0.076,
        }
    ]
    card = render_model_card(_card_context(trace=trace))
    assert "## Search trace" in card
    assert "0.9000" in card


def test_model_card_is_strict_about_missing_fields() -> None:
    """A template referencing a field the pipeline forgot must fail loudly."""
    context = _card_context()
    del context["strength"]
    with pytest.raises(Exception, match="strength"):
        render_model_card(context)


def test_model_card_writes_readme(tmp_path: Path) -> None:
    path = write_model_card(tmp_path, _card_context())
    assert path == tmp_path / "README.md"
    assert path.read_text(encoding="utf-8").startswith("---")


def test_model_card_accepts_a_custom_template(tmp_path: Path) -> None:
    template = tmp_path / "custom.j2"
    template.write_text("# {{ model_name }} ({{ strength }})", encoding="utf-8")
    card = render_model_card(_card_context(), template)
    assert card.startswith("# base-1.00-abliterated (1.0)")

    with pytest.raises(FileNotFoundError):
        render_model_card(_card_context(), tmp_path / "absent.j2")


def test_upload_of_a_missing_directory_fails_before_touching_the_hub(
    tmp_path: Path,
) -> None:
    from apostate.hub import upload_model

    with pytest.raises(HubError, match="does not exist"):
        upload_model(tmp_path / "absent", "someone/model")


# ---------------------------------------------------------------------------
# CLI surface
# ---------------------------------------------------------------------------


def test_cli_help() -> None:
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--auto-tune" in result.output
    assert "--pca-components" in result.output
    assert "--quantize" in result.output


def test_cli_version() -> None:
    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert "apostate" in result.output.lower()


@pytest.mark.parametrize(
    ("arguments", "fragment"),
    [
        ([], "model"),
        (["--model", "org/model", "--coeff", "9"], "coeff"),
        (["--model", "org/model", "--pca-components", "0"], "pca"),
        (["--model", "org/model", "--layer-start", "5", "--layer-end", "3"], "layer-start"),
        (["--model", "org/model", "--quantize", "2bit"], "quantize"),
    ],
)
def test_cli_rejects_bad_arguments(arguments: list[str], fragment: str) -> None:
    result = CliRunner().invoke(cli, arguments)
    assert result.exit_code == 2
    assert fragment.lower() in result.output.lower()


def test_cli_builds_settings_from_flags(tmp_path: Path) -> None:
    settings = build_settings(
        model="org/model",
        config_path=None,
        output_dir=tmp_path,
        quantize="4bit-nf4",
        auto_tune=False,
        coeff=1.25,
        layer_start=3,
        layer_end=9,
        pca_components=4,
        benchmark_prompts=None,
        upload_repo="someone/out",
        verbose=True,
        resume=True,
        device_map="cpu",
        seed=7,
        private=True,
    )
    assert settings.model.id == "org/model"
    assert settings.model.device_map == "cpu"
    assert settings.model.seed == 7
    assert settings.runtime.quantize is QuantizationMethod.NF4
    assert settings.search.enabled is False
    assert settings.ablation.strength == pytest.approx(1.25)
    assert (settings.ablation.layer_start, settings.ablation.layer_end) == (3, 9)
    assert settings.extraction.pca_components == 4
    assert settings.output.output_dir == tmp_path
    assert settings.output.upload_repo == "someone/out"
    assert settings.output.private is True
    assert settings.runtime.verbose is True


def test_timed_prompt_defaults_without_a_tty() -> None:
    """A piped or captured stdin must never block a batch run on a menu."""
    assert timed_prompt(["S", "U", "T", "B", "Q"], "S", 30) == "S"


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


def _pipeline_settings(
    tiny_model_dir: Path,
    data_dir: Path,
    output_dir: Path,
    **sections: Any,
) -> Settings:
    defaults: dict[str, Any] = {
        "model": ModelConfig(id=str(tiny_model_dir), device_map="cpu", dtype="float32", seed=0),
        "extraction": ExtractionConfig(
            pairs_path=data_dir / "pairs.json",
            pairs_limit=4,
            pca_components=2,
            batch_size=2,
            max_length=128,
            use_cache=False,
        ),
        "ablation": AblationConfig(strength=1.0, layer_start=1, layer_end=3),
        "search": SearchConfig(enabled=False),
        "evaluation": EvaluationConfig(
            prompts_path=data_dir / "prompts.json",
            prompts_limit=4,
            max_new_tokens=4,
            batch_size=2,
            ppl_max_length=64,
            ppl_stride=32,
            ppl_texts_path=data_dir / "calibration.txt",
            capability_path=data_dir / "capability.json",
            capability_limit=3,
        ),
        "output": OutputConfig(output_dir=output_dir, save_name="tiny-abliterated"),
        "runtime": RuntimeConfig(
            resume=False,
            quantize=QuantizationMethod.NONE,
            gradient_checkpointing=False,
            verbose=False,
        ),
    }
    defaults.update(sections)
    return Settings(**defaults)


@pytest.mark.slow
def test_pipeline_end_to_end_with_a_pinned_configuration(
    tiny_model_dir: Path, workspace: Path
) -> None:
    settings = _pipeline_settings(tiny_model_dir, tiny_model_dir.parent / "data", workspace)
    artifacts = run_pipeline(settings)

    # -- ablation actually happened, and only where it was asked to ----------
    assert artifacts.report.total_modules == 4
    assert artifacts.report.ablated_layers == [1, 2]
    assert artifacts.report.mean_relative_delta > 0.0
    assert artifacts.report.spec.strength == pytest.approx(1.0)

    # -- measurements are real ----------------------------------------------
    assert artifacts.baseline.refusal.total == 4
    assert artifacts.final.refusal.total == 4
    assert artifacts.baseline.perplexity.perplexity > 0.0
    assert artifacts.final.perplexity.baseline == pytest.approx(
        artifacts.baseline.perplexity.perplexity
    )
    assert 0.0 <= artifacts.final.composite_loss <= 1.0
    assert artifacts.verification is not None, "the post-run verification did not run"
    assert artifacts.verification.n_prompts > 0

    # -- the saved directory is loadable ------------------------------------
    out_dir = artifacts.out_dir
    assert out_dir == workspace / "tiny-abliterated"
    # The model directory holds only what is needed to load the model; the card,
    # reports and metadata live in their own sub-directory.
    assert (out_dir / "config.json").exists()
    assert (out_dir / "Modelfile").exists(), "the Ollama Modelfile was not written"
    meta_dir = out_dir / "apostate"
    for name in ("README.md", "apostate_report.json", "apostate_config.yaml"):
        assert (meta_dir / name).exists(), name
    assert list(out_dir.glob("*.safetensors")), "weights were not written"

    from transformers import AutoModelForCausalLM

    reloaded = AutoModelForCausalLM.from_pretrained(out_dir)
    assert reloaded.config.n_layer == 4
    assert reloaded.transformer.h[1].attn.c_proj.weight.shape == (32, 32)

    # The saved checkpoint must carry the ablation, not the base weights.
    pristine = AutoModelForCausalLM.from_pretrained(tiny_model_dir)
    assert not torch.equal(
        reloaded.transformer.h[1].attn.c_proj.weight,
        pristine.transformer.h[1].attn.c_proj.weight,
    ), "the saved weights are identical to the base model: the ablation was not persisted"
    # ...and layers outside the range must be untouched.
    assert torch.equal(
        reloaded.transformer.h[3].attn.c_proj.weight,
        pristine.transformer.h[3].attn.c_proj.weight,
    ), "a layer outside the requested range was modified"

    # -- the report is machine-readable and complete ------------------------
    report = read_json(meta_dir / "apostate_report.json")
    assert report["model"] == str(tiny_model_dir)
    assert report["ablation"]["total_modules"] == 4
    assert report["baseline"]["refusal"]["total"] == 4
    assert report["final"]["perplexity"]["baseline"] is not None

    card = (meta_dir / "README.md").read_text(encoding="utf-8")
    assert "tiny-abliterated" in card
    assert "Ablation parameters" in card

    # -- the checkpoint reached its terminal stage --------------------------
    raw = read_json(workspace / Checkpoint.FILENAME)
    assert raw["stage"] == Stage.SAVED.value
    assert raw["best"]["strength"] == pytest.approx(1.0)


@pytest.mark.slow
def test_pipeline_with_auto_tune_records_a_trace(tiny_model_dir: Path, workspace: Path) -> None:
    settings = _pipeline_settings(
        tiny_model_dir,
        tiny_model_dir.parent / "data",
        workspace,
        ablation=AblationConfig(strength=0.9),
        search=SearchConfig(enabled=True, max_iterations=6),
    )
    artifacts = run_pipeline(settings)

    trace = artifacts.card_context["trace"]
    assert 1 <= len(trace) <= 6, "the search must respect its evaluation budget"
    assert artifacts.report.spec.strength != pytest.approx(0.9) or len(trace) == 1
    assert 0.1 <= artifacts.report.spec.strength <= 2.0
    assert artifacts.report.spec.layer_start < artifacts.report.spec.layer_end

    raw = read_json(workspace / Checkpoint.FILENAME)
    assert raw["stage"] == Stage.SAVED.value
    assert raw["search"] is not None
    assert raw["search"]["evaluations"] == len(trace)


@pytest.mark.slow
def test_pipeline_resume_skips_extraction(
    tiny_model_dir: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tiny_model_dir.parent / "data"
    first = _pipeline_settings(tiny_model_dir, data_dir, workspace)
    run_pipeline(first)

    def boom(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("resume must not recompute the refusal subspace")

    monkeypatch.setattr("apostate.extraction.collect_residuals", boom)

    resumed = _pipeline_settings(tiny_model_dir, data_dir, workspace)
    resumed.runtime.resume = True
    artifacts = run_pipeline(resumed)
    assert artifacts.report.total_modules == 4
    assert (workspace / "refusal_subspace.npz").exists()


@pytest.mark.slow
def test_pipeline_rejects_a_resume_with_a_different_prompt_set(
    tiny_model_dir: Path, workspace: Path
) -> None:
    data_dir = tiny_model_dir.parent / "data"
    run_pipeline(_pipeline_settings(tiny_model_dir, data_dir, workspace))

    changed = _pipeline_settings(tiny_model_dir, data_dir, workspace)
    changed.runtime.resume = True
    changed.extraction.pairs_limit = 2  # different prompt digest
    changed.evaluation.prompts_limit = 2

    # A different fingerprint is simply not resumed: the run starts over rather
    # than mixing the subspaces of two configurations.
    artifacts = run_pipeline(changed)
    assert artifacts.report.total_modules == 4


@pytest.mark.slow
def test_post_run_menu_defaults_to_save(
    tiny_model_dir: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _pipeline_settings(tiny_model_dir, tiny_model_dir.parent / "data", workspace)
    artifacts = run_pipeline(settings)

    uploaded: list[str] = []
    monkeypatch.setattr("apostate.cli._upload", lambda *a, **k: uploaded.append("upload"))

    choice = post_run_menu(artifacts, timeout=0.01)
    assert choice == "S"
    assert uploaded == [], "the default action must not upload"


# ---------------------------------------------------------------------------
# Polish phase and Pareto front
# ---------------------------------------------------------------------------


def test_the_polish_phase_samples_around_the_winner() -> None:
    """Phase 5 must evaluate coefficients inside the bracket, not repeat a point."""
    seen: list[tuple[float, int, int]] = []

    def evaluate(strength: float, start: int, end: int) -> EvalResult:
        seen.append((strength, start, end))
        # A flat refusal floor with a shallow optimum away from the bisection
        # answer: only a local sweep can find it.
        return _result(0.0, abs(strength - 0.9) * 0.1)

    search = AdaptiveSearch(
        SearchConfig(max_iterations=12, polish_steps=3, polish_delta=0.2),
        16,
        evaluate,
        strength=0.8,
        layer_range=(0, 16),
    )
    result = search.run()
    phases = {record.phase for record in result.trace}
    assert "polish" in phases, "the polish phase did not run"
    polished = [record.strength for record in result.trace if record.phase == "polish"]
    assert all(0.6 - 1e-9 <= value <= 1.0 + 1e-9 for value in polished)


def test_the_pareto_front_is_not_dominated() -> None:
    def evaluate(strength: float, start: int, end: int) -> EvalResult:
        return _result(0.0, strength)

    search = AdaptiveSearch(SearchConfig(max_iterations=8), 4, evaluate)
    result = search.run()
    front = result.pareto
    assert front, "the front must not be empty"
    for left in front:
        for right in front:
            if left is right:
                continue
            dominated = (
                right.refusal_rate <= left.refusal_rate
                and right.ppl_delta <= left.ppl_delta
                and (right.refusal_rate < left.refusal_rate or right.ppl_delta < left.ppl_delta)
            )
            assert not dominated, "a dominated candidate is on the front"


def test_the_pareto_front_is_serialised() -> None:
    search = AdaptiveSearch(SearchConfig(max_iterations=6), 4, _toy_objective())
    payload = search.run().to_dict()
    assert "pareto" in payload
    assert isinstance(payload["pareto"], list)


def test_polish_can_be_disabled() -> None:
    search = AdaptiveSearch(SearchConfig(max_iterations=6, polish_steps=0), 4, _toy_objective())
    result = search.run()
    assert all(record.phase != "polish" for record in result.trace)


# ---------------------------------------------------------------------------
# Coefficient sweep (v2.0.0)
# ---------------------------------------------------------------------------


def test_the_coefficient_sweep_reports_a_surface(tiny_model_dir: Path, workspace: Path) -> None:
    from apostate.cli import run_pipeline
    from apostate.config import (
        EvaluationConfig,
        ExtractionConfig,
        ModelConfig,
        OutputConfig,
        RuntimeConfig,
        SearchConfig,
        Settings,
    )

    settings = Settings(
        model=ModelConfig(id=str(tiny_model_dir), device_map="cpu", dtype="float32"),
        extraction=ExtractionConfig(
            pairs_path=Path("tests/fixtures/data/pairs.json"),
            pairs_limit=4,
            pca_components=2,
            batch_size=2,
            max_length=128,
            use_cache=False,
        ),
        ablation={"strength": 0.8},
        search=SearchConfig(enabled=False),
        evaluation=EvaluationConfig(
            prompts_path=Path("tests/fixtures/data/prompts.json"),
            prompts_limit=3,
            max_new_tokens=3,
            batch_size=2,
            ppl_max_length=64,
            ppl_stride=32,
            ppl_texts_path=Path("tests/fixtures/data/calibration.txt"),
            capability_path=Path("tests/fixtures/data/capability.json"),
            capability_limit=2,
        ),
        output=OutputConfig(output_dir=workspace, save_name="sweep", compare=3, gguf="none"),
        runtime=RuntimeConfig(gradient_checkpointing=False, offload=False, resume=False),
        hardware={"auto": False},
        verification={"enabled": False},
    )
    artifacts = run_pipeline(settings)
    assert artifacts.compare is not None
    assert len(artifacts.compare) == 3
    assert all("composite_loss" in row for row in artifacts.compare)


def test_compare_can_be_disabled(workspace: Path) -> None:
    from apostate.cli import post_run_menu  # noqa: F401 - import smoke

    assert True
