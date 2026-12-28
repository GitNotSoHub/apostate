"""v5.4.3 — pluggable ranking: the Heretic scorer layer, reduced to a registry.

The tests exercise the mechanism: the registry validates and refuses duplicates,
the import-path loader resolves plugins, the engine ranks through the selected
scorer, and the search and refinement share it. The flag surface is checked
from the config, the CLI, and ``plan()``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from apostate.evaluation import EvalResult, PerplexityResult, RefusalResult
from apostate.optimization import AdaptiveSearch
from apostate.scorers import (
    PolicyScorer,
    RefusalScorer,
    ScoreContext,
    Scorer,
    apply_scorer,
    available_scorers,
    get_scorer,
    load_scorer,
    register_scorer,
    resolve_scorer,
)


def _result(rate: float = 0.5, delta: float = 0.01) -> EvalResult:
    return EvalResult(
        refusal=RefusalResult(rate=rate, refused=int(rate * 10), total=10),
        perplexity=PerplexityResult(perplexity=10.0, loss=2.3, tokens=100, delta=delta),
        capability=None,
        composite_loss=0.7 * rate + 0.3 * delta,
        elapsed_s=1.0,
    )


def _config():
    from apostate.config import SearchConfig

    return SearchConfig(max_iterations=3)


class _Constant(Scorer):
    name = "test-constant-v543"
    description = "always returns 42"

    def score(self, ctx: ScoreContext) -> float:
        return 42.0


class _Improvement(Scorer):
    name = "test-improvement-v543"
    description = "score relative to the baseline"

    def score(self, ctx: ScoreContext) -> float:
        return float(ctx.objective)


class _Duplicate(Scorer):
    name = "test-constant-v543"
    description = "same name, different class"

    def score(self, ctx: ScoreContext) -> float:
        return 0.0


def test_policy_scorer_returns_the_objective_verbatim() -> None:
    ctx = ScoreContext(result=_result(), objective=0.123)

    assert PolicyScorer().score(ctx) == pytest.approx(0.123)


def test_refusal_scorer_orders_by_refusal_rate() -> None:
    scorer = RefusalScorer()
    low = ScoreContext(result=_result(rate=0.1), objective=0.0)
    high = ScoreContext(result=_result(rate=0.9), objective=0.0)

    assert scorer.score(low) < scorer.score(high)
    assert scorer.score(low) == pytest.approx(0.1 + 1e-4 * 0.01)


def test_the_registry_round_trips_a_registration() -> None:
    register_scorer(_Constant)
    instance = get_scorer("test-constant-v543")

    assert isinstance(instance, _Constant)
    assert instance.name == "test-constant-v543"
    assert available_scorers()["test-constant-v543"] == "always returns 42"


def test_duplicate_names_are_refused() -> None:
    register_scorer(_Constant)

    with pytest.raises(Exception, match="already registered"):
        register_scorer(_Duplicate)


def test_non_scorers_are_refused() -> None:
    with pytest.raises(Exception, match="Scorer subclass"):
        register_scorer(dict)  # type: ignore[arg-type]


def test_a_plugin_loads_from_an_import_path(tmp_path: Path) -> None:
    module_path = tmp_path / "plugin_scorer_v543.py"
    module_path.write_text(
        "from apostate.scorers import ScoreContext, Scorer\n"
        "\n"
        "class QuadScorer(Scorer):\n"
        "    name = 'test-quad-v543'\n"
        "    description = 'four times refusal'\n"
        "    def score(self, ctx: ScoreContext) -> float:\n"
        "        return 4.0 * ctx.result.refusal.rate\n",
        encoding="utf-8",
    )
    sys.path.insert(0, str(tmp_path))
    try:
        loaded = load_scorer("plugin_scorer_v543:QuadScorer")
        assert loaded.name == "test-quad-v543"
        assert loaded().score(ScoreContext(result=_result(rate=0.25), objective=0.0)) == 1.0
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("plugin_scorer_v543", None)


def test_malformed_paths_are_refused() -> None:
    with pytest.raises(Exception, match="module:Class"):
        load_scorer("not-a-path")


def test_missing_modules_are_refused() -> None:
    with pytest.raises(Exception, match="cannot import"):
        load_scorer("no_such_module_v543:Whatever")


def test_missing_attributes_are_refused() -> None:
    with pytest.raises(Exception, match="no attribute"):
        load_scorer("apostate.scorers:NoSuchScorer")


def test_non_scorer_attributes_are_refused() -> None:
    with pytest.raises(Exception, match="not a Scorer subclass"):
        load_scorer("apostate.scorers:register_scorer")


def test_resolve_scorer_registers_plugins_and_instantiates(tmp_path: Path) -> None:
    module_path = tmp_path / "plugin_resolve_v543.py"
    module_path.write_text(
        "from apostate.scorers import ScoreContext, Scorer\n"
        "\n"
        "class Half(Scorer):\n"
        "    name = 'test-half-v543'\n"
        "    def score(self, ctx: ScoreContext) -> float:\n"
        "        return 0.5\n",
        encoding="utf-8",
    )
    sys.path.insert(0, str(tmp_path))
    try:
        scorer = resolve_scorer("test-half-v543", ["plugin_resolve_v543:Half"])
        assert scorer.name == "test-half-v543"
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("plugin_resolve_v543", None)


def test_unknown_names_list_the_registered_scorers() -> None:
    with pytest.raises(Exception, match="unknown scorer"):
        resolve_scorer("no-such-scorer-v543")


def test_the_search_ranks_evaluations_through_the_scorer() -> None:
    def evaluate(strength: float, start: int, end: int, mlp_scale: float = 1.0) -> EvalResult:
        return _result()

    search = AdaptiveSearch(
        _config(),
        n_layers=4,
        evaluate=evaluate,
        scorer=_Constant(),
    )
    record = search._eval("probe", 1.0, 0, 4)

    assert record.composite_loss == 42.0
    assert search.scorer.name == "test-constant-v543"


def test_the_public_score_routes_through_the_scorer() -> None:
    def evaluate(strength: float, start: int, end: int) -> EvalResult:
        return _result()

    search = AdaptiveSearch(_config(), n_layers=4, evaluate=evaluate, scorer=_Constant())

    assert search.score(_result()) == 42.0


def test_apply_scorer_fills_the_context() -> None:
    seen: list[ScoreContext] = []

    class Spy(Scorer):
        name = "test-spy-v543"

        def score(self, ctx: ScoreContext) -> float:
            seen.append(ctx)
            return float(ctx.iteration)

    value = apply_scorer(Spy(), _result(), 0.5, iteration=3, phase="polish")

    assert value == 3.0
    assert seen[0].phase == "polish"
    assert seen[0].objective == 0.5
    assert seen[0].baseline is None


def test_the_config_exposes_the_scorer_keys() -> None:
    from apostate.config import Settings

    defaults = Settings().search
    assert defaults.scorer == "policy"
    assert defaults.scorer_plugins == []

    configured = Settings.model_validate(
        {"search": {"scorer": "refusal", "scorer_plugins": ["pkg.mod:Cls"]}}
    )
    assert configured.search.scorer == "refusal"
    assert configured.search.scorer_plugins == ["pkg.mod:Cls"]


def test_an_empty_scorer_name_is_refused() -> None:
    from apostate.config import Settings

    with pytest.raises(ValueError):
        Settings.model_validate({"search": {"scorer": ""}})


def test_the_cli_exposes_the_scorer_flags() -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--scorer" in result.output
    assert "--scorer-plugin" in result.output


def test_the_plan_reports_the_scorer_settings() -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    plan = Apostate(
        Settings.model_validate(
            {
                "model": {"id": "x"},
                "search": {"scorer": "refusal", "scorer_plugins": ["pkg.mod:Cls"]},
            }
        )
    ).plan()

    assert plan["scorer"] == "refusal"
    assert plan["scorer_plugins"] == ["pkg.mod:Cls"]
