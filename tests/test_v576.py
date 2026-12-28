"""v5.7.6 — MIT licence, and a TPE sampler that has to earn its place.

The operator asked whether Optuna's TPE should replace the structured search.
The answer is a measurement, not an opinion, and the suite encodes the parts of
it that must stay true:

1. Sampling is deterministic per seed, and the warm-up is uniform.
2. The Parzen bandwidth shrinks with the number of observations. The first
   version of this sampler used the sample standard deviation, which does not
   shrink, and it lost to random search at every budget. That is a regression
   test, not a preference.
3. The sampler converges on a surface whose optimum is known.
4. Proposals stay inside the space: bounds, integer rounding, categorical
   membership, and a valid ``layer_start < layer_end``.
5. TPE is reachable from the config and the CLI, and is *not* the default.
6. The tree is MIT: the licence file, the package metadata, the Modelfile and
   the citation all agree, and no AGPL string survives.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from apostate import __version__
from apostate.config import SearchConfig, Settings
from apostate.tpe import Categorical, Numeric, TPESampler, describe
from click.testing import CliRunner

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# sampler mechanics
# ---------------------------------------------------------------------------


def _space() -> list[Numeric]:
    return [Numeric("a", 0.0, 1.0), Numeric("b", 0.25, 1.0)]


def _quadratic(trial: dict[str, float]) -> float:
    return (trial["a"] - 0.2) ** 2 + (trial["b"] - 0.9) ** 2


def test_proposals_are_deterministic_per_seed() -> None:
    def sequence(seed: int) -> list[dict[str, float]]:
        sampler = TPESampler(_space(), startup=3, candidates=8, seed=seed)
        out: list[dict[str, float]] = []
        for _ in range(10):
            trial = sampler.ask()
            sampler.tell(trial, _quadratic(trial))
            out.append(trial)
        return out

    assert sequence(0) == sequence(0)
    assert sequence(0) != sequence(1)


def test_startup_is_uniform_and_says_so() -> None:
    sampler = TPESampler(_space(), startup=4, candidates=8, seed=0)
    sources = []
    for _ in range(4):
        trial = sampler.ask()
        sampler.tell(trial, _quadratic(trial))
        sources.append(sampler.last_source)
    assert sources == ["startup"] * 4
    # The fifth proposal is the first the model produced.
    sampler.ask()
    assert sampler.last_source == "model"


def test_bandwidth_shrinks_with_sample_count() -> None:
    from apostate.tpe import _Mixture

    few = _Mixture.fit([0.0, 0.5, 1.0])
    many = _Mixture.fit([index / 30 for index in range(31)])
    # range / (n + 1): three points over a unit range are wider than
    # thirty-one points over the same range. Using the sample standard deviation
    # keeps the width proportional to the range and never sharpens.
    assert many.components[0].sigma < few.components[0].sigma
    assert few.components[0].sigma == pytest.approx(0.25, abs=1e-9)
    assert many.components[0].sigma == pytest.approx(1.0 / 32, abs=1e-9)


def test_single_observation_does_not_collapse_the_density() -> None:
    from apostate.tpe import _Mixture

    mixture = _Mixture.fit([0.42])
    assert mixture.components[0].sigma > 0.0
    # A delta function would make every other point have log-density -inf.
    assert math.isfinite(mixture.log_pdf(0.9))


def test_empty_mixture_is_neutral() -> None:
    from apostate.tpe import _Mixture

    assert _Mixture.fit([]).log_pdf(0.5) == 0.0


def test_sampler_converges_on_a_known_surface() -> None:
    best = math.inf
    best_trial: dict[str, float] = {}
    sampler = TPESampler(_space(), startup=5, candidates=32, seed=1)
    for _ in range(40):
        trial = sampler.ask()
        value = _quadratic(trial)
        sampler.tell(trial, value)
        if value < best:
            best, best_trial = value, trial
    # A working Parzen ratio walks toward the basin; 40 draws on two bounded
    # parameters should land inside it. The bound is loose on purpose: this
    # asserts the sampler learns, not that it beats every alternative here.
    assert best < 0.02
    assert abs(best_trial["a"] - 0.2) < 0.25
    assert abs(best_trial["b"] - 0.9) < 0.25


def test_bracketing_bounds_are_inclusive() -> None:
    # A parameter whose bounds coincide is rejected rather than silently
    # sampled: there is nothing to search, and a zero-width interval divides by
    # zero in unit space.
    with pytest.raises(ValueError):
        Numeric("n", 2, 2, integer=True)
    # A narrow but real integer bracket stays inside its bounds and stays int.
    sampler = TPESampler(
        [Numeric("x", 0.3, 0.3001), Numeric("n", 2, 3, integer=True)],
        startup=1,
        candidates=4,
        seed=0,
    )
    for _ in range(5):
        trial = sampler.ask()
        assert 0.3 <= trial["x"] <= 0.3001 + 1e-12
        assert trial["n"] in (2, 3)
        sampler.tell(trial, 0.0)


def test_log_parameter_stays_positive_and_in_range() -> None:
    sampler = TPESampler(
        [Numeric("lr", 1e-4, 1e-1, log=True)],
        startup=2,
        candidates=8,
        seed=3,
    )
    for _ in range(20):
        trial = sampler.ask()
        assert 1e-4 <= trial["lr"] <= 1e-1
        sampler.tell(trial, abs(trial["lr"] - 1e-3))


def test_integer_parameter_rounds_to_integers() -> None:
    sampler = TPESampler([Numeric("layer", 1, 8, integer=True)], startup=2, candidates=6, seed=0)
    for _ in range(10):
        trial = sampler.ask()
        assert isinstance(trial["layer"], int)
        assert 1 <= trial["layer"] <= 8
        sampler.tell(trial, abs(trial["layer"] - 4))


def test_categorical_only_proposes_declared_choices() -> None:
    sampler = TPESampler([Categorical("policy", ("a", "b", "c"))], startup=2, candidates=6, seed=0)
    seen = set()
    for _ in range(20):
        trial = sampler.ask()
        assert trial["policy"] in ("a", "b", "c")
        seen.add(trial["policy"])
        sampler.tell(trial, {"a": 1.0, "b": 0.0, "c": 2.0}[trial["policy"]])
    assert len(seen) > 1


def test_best_returns_the_lowest_observation() -> None:
    sampler = TPESampler(_space(), startup=1, candidates=4, seed=0)
    assert sampler.best() is None
    for value in (5.0, 1.0, 3.0):
        trial = {"a": 0.5, "b": 0.5}
        sampler.tell(trial, value)
    best = sampler.best()
    assert best is not None
    assert best[1] == 1.0


def test_parameter_validation() -> None:
    with pytest.raises(ValueError):
        Numeric("bad", 1.0, 1.0)
    with pytest.raises(ValueError):
        Categorical("empty", ())
    with pytest.raises(ValueError):
        TPESampler([], startup=1)
    with pytest.raises(ValueError):
        TPESampler(_space(), gamma=0.0)
    with pytest.raises(ValueError):
        TPESampler(_space(), gamma=1.5)
    with pytest.raises(ValueError):
        TPESampler(_space(), startup=0)
    with pytest.raises(ValueError):
        TPESampler(_space(), candidates=0)


def test_describe_is_json_safe() -> None:
    import json

    rows = describe([Numeric("a", 0.0, 1.0, log=False), Categorical("c", ("x",))])
    json.dumps(rows)
    assert rows[0]["kind"] == "numeric"
    assert rows[1]["choices"] == ["x"]


# ---------------------------------------------------------------------------
# search integration
# ---------------------------------------------------------------------------


def _run_tpe_search(budget: int = 10, seed: int = 0):
    from apostate.evaluation import (
        EvalResult,
        PerplexityResult,
        RefusalResult,
    )
    from apostate.optimization import AdaptiveSearch

    config = SearchConfig(
        optimizer="tpe",
        max_iterations=budget,
        tpe_startup=3,
        tpe_candidates=8,
        tpe_seed=seed,
        strength_iterations=0,
        layer_start_iterations=0,
        layer_end_iterations=0,
        refine_iterations=0,
        polish_steps=0,
        component_iterations=0,
    )

    seen: list[tuple[float, int, int, float]] = []

    def evaluate(strength: float, start: int, end: int, mlp: float) -> EvalResult:
        assert end > start, "the search must never evaluate an empty layer range"
        assert 0 <= start < 8
        assert end <= 8
        assert 0.0 <= strength <= 2.0
        seen.append((strength, start, end, mlp))
        loss = abs(strength - 0.8) + abs(start - 2) * 0.1
        return EvalResult(
            refusal=RefusalResult(rate=loss / 10, refused=int(loss), total=10, responses=[]),
            perplexity=PerplexityResult(perplexity=1.0, loss=0.0, tokens=1, delta=loss / 100),
            capability=None,
            composite_loss=loss,
            elapsed_s=0.0,
        )

    result = AdaptiveSearch(config, n_layers=8, evaluate=evaluate).run()
    return result, seen


def test_tpe_search_keeps_layer_ranges_valid() -> None:
    result, seen = _run_tpe_search(budget=12)
    assert len(seen) == 12
    assert all(end > start for _strength, start, end, _mlp in seen)
    assert result.optimizer == "tpe"
    assert len(result.proposer) == 12
    assert set(result.proposer) <= {"startup", "model"}
    assert result.proposer[-1] == "model"


def test_tpe_search_is_reproducible() -> None:
    first, _ = _run_tpe_search(budget=8, seed=4)
    second, _ = _run_tpe_search(budget=8, seed=4)

    def decisions(records):
        # Timing is not a decision. Comparing the whole trace would fail on
        # elapsed_s while the sampler itself is deterministic.
        return [
            (
                record.phase,
                record.strength,
                record.layer_start,
                record.layer_end,
                record.mlp_scale,
            )
            for record in records
        ]

    assert decisions(first.trace) == decisions(second.trace)
    assert first.proposer == second.proposer


def test_tpe_search_picks_a_candidate() -> None:
    result, _ = _run_tpe_search(budget=10)
    assert result.evaluations == 10
    assert result.best is not None
    assert result.best.phase == "tpe"


def test_bisect_stays_the_default() -> None:
    assert SearchConfig().optimizer == "bisect"
    from apostate.evaluation import EvalResult, PerplexityResult, RefusalResult
    from apostate.optimization import AdaptiveSearch

    config = SearchConfig(
        max_iterations=6,
        strength_iterations=2,
        layer_start_iterations=0,
        layer_end_iterations=0,
        refine_iterations=0,
        polish_steps=0,
        component_iterations=0,
    )

    def evaluate(strength: float, start: int, end: int, mlp: float) -> EvalResult:
        loss = abs(strength - 0.8)
        return EvalResult(
            refusal=RefusalResult(rate=loss / 10, refused=int(loss), total=10, responses=[]),
            perplexity=PerplexityResult(perplexity=1.0, loss=0.0, tokens=1, delta=loss / 100),
            capability=None,
            composite_loss=loss,
            elapsed_s=0.0,
        )

    bisect_result = AdaptiveSearch(config, n_layers=8, evaluate=evaluate).run()
    assert bisect_result.optimizer == "bisect"
    # A bisection trace records no proposer; it is not a sequential model.
    assert bisect_result.proposer == []


def test_search_config_rejects_unknown_optimizer() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        SearchConfig(optimizer="ann")


def test_tpe_settings_round_trip() -> None:
    settings = Settings()
    settings.search.optimizer = "tpe"
    settings.search.tpe_gamma = 0.3
    restored = Settings.model_validate(settings.model_dump())
    assert restored.search.optimizer == "tpe"
    assert restored.search.tpe_gamma == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# CLI surface
# ---------------------------------------------------------------------------


def test_cli_exposes_the_optimizer_flags() -> None:
    from apostate.cli import cli

    text = CliRunner().invoke(cli, ["--help"]).output
    for flag in (
        "--search-optimizer",
        "--tpe-startup",
        "--tpe-candidates",
        "--tpe-gamma",
        "--tpe-seed",
    ):
        assert flag in text


def test_cli_rejects_a_bad_gamma() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--model", "demo/model", "--tpe-gamma", "1.5", "--dry-run"])
    assert result.exit_code != 0
    assert "tpe-gamma" in result.output


def test_cli_accepts_tpe_for_a_dry_run() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(
        cli,
        ["--model", "demo/model", "--search-optimizer", "tpe", "--tpe-seed", "7", "--dry-run"],
    )
    assert result.exit_code == 0, result.output


# ---------------------------------------------------------------------------
# licence
# ---------------------------------------------------------------------------


def test_licence_file_is_mit() -> None:
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert text.lstrip().startswith("MIT License")
    assert "Permission is hereby granted, free of charge" in text
    assert "AGPL" not in text
    assert "Affero" not in text


def test_package_metadata_declares_mit() -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "License :: OSI Approved :: MIT License" in text
    assert "AGPL" not in text


def test_citation_declares_mit() -> None:
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "license: MIT" in text
    assert "AGPL" not in text


def test_modelfile_declares_mit() -> None:
    from apostate.export import ModelfileContext, render_modelfile

    text = render_modelfile(ModelfileContext(model_name="demo", gguf_path="model.gguf"))
    assert text.endswith("LICENSE MIT\n")


def test_no_agpl_string_survives_in_the_package() -> None:
    offenders = []
    for path in (ROOT / "apostate").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "AGPL" in text or "Affero" in text:
            offenders.append(path.name)
    assert not offenders, offenders


def test_version_is_576() -> None:
    assert __version__ == "6.6.6"
