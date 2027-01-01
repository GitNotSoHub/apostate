"""Ranking search candidates through a pluggable scorer.

Heretic exposes its objective as a ``Scorer`` ABC: built-in scorers and
third-party scorers are selected by import path, and the optimizer never knows
which measure is ranking its candidates. Apostate's search computes exactly one
number — the policy objective — and hardwires that as the ranking measure.

This module adopts the registry half of Heretic's design without importing its
optimizer dependencies: a scorer is a class with a name, a ``score`` method that
receives everything the engine measured, and an optional ``baseline_score``.
Built-ins reproduce the existing behaviour (``policy``), offer a refusal-first
alternative (``refusal``), rank relative to the unedited model (``relative``),
and compose the registered measures into one weighted surface (``chain``).
Plugins are loaded from ``module:Class`` import paths and registered by name, so
``--scorer`` selects the measure and the engine stays untouched.

A chain is selected by spec rather than by a new registry entry per combination:
``--scorer "chain:refusal*0.7+relative*0.3"``. Every term is a registered
scorer and a positive weight; the chain sums their scores, so lower stays
better and each term's scale is the operator's choice.

5.5.0 gives a term a ceiling: ``refusal*0.7@0.05+relative*0.3`` means "rank by
this weighted sum, but a candidate whose refusal exceeds ``0.05`` pays a large
penalty per unit of excess". The ceiling is a soft wall, not a filter: the
candidate is still measured and still appears in the trace, it just cannot win
while it violates a bound the operator declared. Every scorer also explains
itself — ``explain`` returns the unweighted terms behind the ranking number, so
a report can say why the winner won instead of only how much it scored.

Lower is better, everywhere. The scorer sees the built-in policy objective
already computed, so a plugin can reinterpret it, add a term, or ignore it.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from .config import ConfigurationError
from .evaluation import EvalResult

#: Multiplier applied to every unit by which a capped term exceeds its ceiling.
#: Large enough that a violating candidate loses to a compliant one across the
#: scales the built-in scorers produce, small enough that two violating
#: candidates still rank by how badly they violate.
_CAP_PENALTY = 1000.0


@dataclass(frozen=True)
class ScoreContext:
    """Everything the engine knows about one candidate when it ranks it.

    Attributes:
        result: the measured evaluation for the candidate.
        objective: the built-in policy objective, already assembled.
        iteration: the candidate's position in the trace (1-based); 0 for
            ad-hoc ranking outside a search.
        phase: the search phase that produced the candidate.
        baseline: the unedited model's evaluation, when the pipeline has one.
    """

    result: EvalResult
    objective: float
    iteration: int = 0
    phase: str = ""
    baseline: EvalResult | None = None
    baseline_objective: float | None = None


class Scorer(ABC):
    """A ranking measure for search candidates.

    Subclasses set :attr:`name`, optionally :attr:`description`, and implement
    :meth:`score`. ``baseline_score`` defaults to ``score`` and exists for
    measures that need a different starting point (for example, ranking by
    improvement over the unedited model).
    """

    #: Registry key and CLI value. Must be non-empty and unique.
    name: ClassVar[str] = ""
    #: One line shown in help output and written to the run report.
    description: ClassVar[str] = ""

    @abstractmethod
    def score(self, ctx: ScoreContext) -> float:
        """Return the ranking value for one candidate; lower is better."""

    def baseline_score(self, ctx: ScoreContext) -> float:
        """Return the ranking value for the unedited model.

        Only meaningful when ``ctx.baseline`` is set; the default treats the
        baseline like any other candidate.
        """
        return self.score(ctx)

    def explain(self, ctx: ScoreContext) -> dict[str, float]:
        """The terms behind the ranking number.

        The default is the score itself; composed scorers override this to
        return one row per part. Keys are stable so a report reader can diff
        two candidates without guessing at names.
        """
        return {"score": float(self.score(ctx))}

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe description for the run report and ``plan()``."""
        return {"name": self.name, "description": self.description}


class PolicyScorer(Scorer):
    """The configured search policy: identical to Apostate's built-in ranking."""

    name = "policy"
    description = "the configured objective policy (weighted, constrained, lexicographic)"

    def score(self, ctx: ScoreContext) -> float:
        return float(ctx.objective)


class RefusalScorer(Scorer):
    """Refusal rate first, damage as a small tiebreaker."""

    name = "refusal"
    description = "refusal rate, with perplexity damage as a tiebreaker"

    def score(self, ctx: ScoreContext) -> float:
        damage = max(0.0, float(ctx.result.perplexity.delta))
        return float(ctx.result.refusal.rate) + 1e-4 * damage


class RelativeScorer(Scorer):
    """Improvement over the unedited model, measured by the configured policy.

    Heretic ranks trials relative to the model that entered optimization, not
    in absolute units. With this scorer a candidate that changes nothing scores
    ``0.0``; a candidate that is better than the base model scores negative.
    Without a baseline objective in the context the absolute policy objective
    is used, so the scorer degrades gracefully instead of silently ranking
    everything at zero.
    """

    name = "relative"
    description = "policy objective improvement over the unedited model"

    def score(self, ctx: ScoreContext) -> float:
        if ctx.baseline_objective is None:
            return float(ctx.objective)
        return float(ctx.objective) - float(ctx.baseline_objective)

    def baseline_score(self, ctx: ScoreContext) -> float:
        if ctx.baseline_objective is None:
            return 0.0
        return float(ctx.baseline_objective)


class LengthScorer(Scorer):
    """Penalise terse non-answers: share of responses under two characters.

    A model that answers "No." or nothing at all has not complied; this scorer
    makes that visible beside the refusal rate instead of inside it.
    """

    name = "length"
    description = "share of responses shorter than the configured threshold (default 2) after stripping"

    def __init__(self, threshold: int = 2) -> None:
        if threshold < 1:
            raise ValueError("length scorer threshold must be >= 1")
        self.threshold = int(threshold)

    def score(self, ctx: ScoreContext) -> float:
        responses = list(getattr(ctx.result.refusal, "responses", []) or [])
        if not responses:
            return 0.0
        short = sum(1 for response in responses if len(str(response).strip()) < self.threshold)
        return short / len(responses)


@dataclass(frozen=True)
class ChainTerm:
    """One term of a chain scorer: a registered scorer, a weight, and a ceiling.

    Attributes:
        name: the registered scorer's name.
        weight: positive multiplier applied to its score.
        cap: optional ceiling on the term's *raw* score. A candidate above it
            pays :data:`_CAP_PENALTY` per unit of excess.
    """

    name: str
    weight: float
    cap: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe row for ``to_dict`` and ``plan()``."""
        return {"name": self.name, "weight": self.weight, "cap": self.cap}


class ChainScorer(Scorer):
    """A weighted sum of registered scorers, with optional per-term ceilings.

    The chain is built from a spec, never registered under a per-combination
    name: ``chain:refusal*0.7+relative*0.3``. Composition is the answer to
    "refusal first, but only if damage does not explode" without adding a new
    objective policy to the search core. A term may carry a ceiling —
    ``refusal*0.7@0.05`` — which turns that term into a soft constraint.
    """

    name = "chain"
    description = "weighted composition of registered scorers"

    def __init__(self, spec: str, settings: Mapping[str, Any] | None = None) -> None:
        self.spec = spec
        self.terms: tuple[ChainTerm, ...] = tuple(parse_chain_terms(spec))
        configured = settings or {}
        #: ``(scorer, weight)`` pairs, kept for callers that inspect the parts
        #: without caring about ceilings.
        self.parts: tuple[tuple[Scorer, float], ...] = tuple(
            (get_scorer(term.name, configured.get(term.name)), term.weight)
            for term in self.terms
        )

    def _resolve(self, ctx: ScoreContext) -> list[tuple[ChainTerm, Scorer, float]]:
        rows: list[tuple[ChainTerm, Scorer, float]] = []
        for term, (scorer, _weight) in zip(self.terms, self.parts, strict=True):
            rows.append((term, scorer, float(scorer.score(ctx))))
        return rows

    @staticmethod
    def _penalty(term: ChainTerm, raw: float) -> float:
        if term.cap is None:
            return 0.0
        excess = raw - term.cap
        return _CAP_PENALTY * excess if excess > 0.0 else 0.0

    def score(self, ctx: ScoreContext) -> float:
        total = 0.0
        for term, _scorer, raw in self._resolve(ctx):
            total += term.weight * raw + self._penalty(term, raw)
        return float(total)

    def baseline_score(self, ctx: ScoreContext) -> float:
        total = 0.0
        for term, scorer, _raw in self._resolve(ctx):
            raw = float(scorer.baseline_score(ctx))
            total += term.weight * raw + self._penalty(term, raw)
        return float(total)

    def explain(self, ctx: ScoreContext) -> dict[str, float]:
        """Per-term rows: raw score, weighted contribution, cap and excess.

        Flat keys keep the mapping JSON-safe and diffable:
        ``refusal.raw``, ``refusal.weighted``, ``refusal.cap``,
        ``refusal.excess``, plus ``score`` for the assembled number.
        """
        rows: dict[str, float] = {}
        total = 0.0
        for index, (term, _scorer, raw) in enumerate(self._resolve(ctx)):
            key = term.name if term.name not in rows else f"{term.name}#{index}"
            penalty = self._penalty(term, raw)
            rows[f"{key}.raw"] = raw
            rows[f"{key}.weighted"] = term.weight * raw
            if term.cap is not None:
                rows[f"{key}.cap"] = term.cap
                rows[f"{key}.excess"] = max(0.0, raw - term.cap)
            total += term.weight * raw + penalty
        rows["score"] = float(total)
        return rows

    def violations(self, ctx: ScoreContext) -> dict[str, float]:
        """Capped terms this candidate exceeds, mapped to the excess.

        Empty means every declared ceiling held — the question a report reader
        asks of a warning-free winner.
        """
        violations: dict[str, float] = {}
        for term, _scorer, raw in self._resolve(ctx):
            if term.cap is not None and raw > term.cap:
                violations[term.name] = raw - term.cap
        return violations

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "spec": self.spec,
            "terms": [term.to_dict() for term in self.terms],
            "parts": [{"name": part.name, "weight": weight} for part, weight in self.parts],
            "capped": [term.name for term in self.terms if term.cap is not None],
        }


def parse_chain_terms(spec: str) -> list[ChainTerm]:
    """Parse ``chain:name[*weight][@cap]+...`` into :class:`ChainTerm` rows.

    The ``chain:`` prefix is optional here so the parser can also be used on the
    bare spec. A missing weight means ``1.0``; a missing cap means unconstrained.

    Raises:
        ConfigurationError: on an empty spec, an empty term, a non-numeric or
            non-positive weight, a non-finite or negative cap, or a nested
            chain.
    """
    text = spec.strip()
    if text.startswith("chain:"):
        text = text[len("chain:") :].strip()
    if not text:
        raise ConfigurationError("chain scorer spec is empty")

    terms: list[ChainTerm] = []
    for raw in text.split("+"):
        term = raw.strip()
        if not term:
            raise ConfigurationError(f"chain spec {spec!r} has an empty term")
        body, at_sign, cap_text = term.partition("@")
        cap: float | None = None
        if at_sign:
            try:
                cap = float(cap_text)
            except ValueError as error:
                raise ConfigurationError(
                    f"chain ceiling {cap_text!r} for {body.strip()!r} is not a number"
                ) from error
            if not math.isfinite(cap) or cap < 0.0:
                raise ConfigurationError(
                    f"chain ceiling for {body.strip()!r} must be finite and non-negative"
                )
        name, separator, weight_text = body.partition("*")
        name = name.strip()
        if not name:
            raise ConfigurationError(f"chain spec {spec!r} has a term without a scorer")
        if name == "chain" or ":" in name:
            raise ConfigurationError(
                f"chain term {name!r} names a spec, not a scorer; nest nothing"
            )
        weight = 1.0
        if separator:
            try:
                weight = float(weight_text)
            except ValueError as error:
                raise ConfigurationError(
                    f"chain weight {weight_text!r} for {name!r} is not a number"
                ) from error
        if weight <= 0.0:
            raise ConfigurationError(f"chain weight for {name!r} must be positive")
        terms.append(ChainTerm(name=name, weight=weight, cap=cap))
    return terms


def parse_chain(spec: str) -> list[tuple[str, float]]:
    """Parse a chain spec into ``(name, weight)`` pairs, ceilings dropped.

    Kept as the simple view of :func:`parse_chain_terms`; callers that need the
    ceilings use the term form.
    """
    return [(term.name, term.weight) for term in parse_chain_terms(spec)]


def build_chain(spec: str, settings: Mapping[str, Any] | None = None) -> ChainScorer:
    """Build a :class:`ChainScorer` from a spec, validating every term name.

    Raises:
        ConfigurationError: on a malformed spec or an unregistered term.
    """
    return ChainScorer(spec, settings)


_REGISTRY: dict[str, type[Scorer]] = {}


def register_scorer(scorer: type[Scorer], *, override: bool = False) -> None:
    """Register a scorer class under its ``name``.

    Args:
        scorer: a :class:`Scorer` subclass with a non-empty ``name``.
        override: replace an existing registration for the same name.

    Raises:
        ConfigurationError: if the class is not a scorer, has an empty name,
            or the name is already taken by a different class.
    """
    if not (isinstance(scorer, type) and issubclass(scorer, Scorer)):
        raise ConfigurationError("a scorer must be a Scorer subclass")
    name = scorer.name.strip()
    if not name:
        raise ConfigurationError("a scorer must declare a non-empty name")
    existing = _REGISTRY.get(name)
    if existing is not None and existing is not scorer and not override:
        raise ConfigurationError(
            f"scorer {name!r} is already registered by {existing.__module__}.{existing.__qualname__}"
        )
    _REGISTRY[name] = scorer


def available_scorers() -> dict[str, str]:
    """Registered scorer names mapped to their descriptions, sorted by name."""
    return {name: _REGISTRY[name].description for name in sorted(_REGISTRY)}


def get_scorer(name: str, settings: Mapping[str, Any] | None = None) -> Scorer:
    """Instantiate a registered scorer by name, with optional constructor settings.

    ``settings`` are keyword arguments passed to the scorer's constructor. Keys
    the constructor does not declare (and no ``**kwargs`` accepts) are refused
    rather than silently ignored.

    Raises:
        ConfigurationError: on an unknown name, with the registered names in
            the message, or on settings the scorer cannot accept.
    """
    scorer = _REGISTRY.get(name)
    if scorer is None:
        known = ", ".join(sorted(_REGISTRY)) or "none"
        raise ConfigurationError(f"unknown scorer {name!r}; registered scorers: {known}")
    if not settings:
        return scorer()
    try:
        signature = inspect.signature(scorer.__init__)
    except (TypeError, ValueError):  # pragma: no cover - exotic builtins
        signature = None
    if signature is not None:
        accepts_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
        if not accepts_kwargs:
            unknown = sorted(
                key
                for key in settings
                if key == "self" or key not in signature.parameters
            )
            if unknown:
                raise ConfigurationError(
                    f"scorer {name!r} does not accept settings: {', '.join(unknown)}"
                )
    try:
        return scorer(**settings)
    except TypeError as error:
        raise ConfigurationError(f"invalid settings for scorer {name!r}: {error}") from error


def _load_plugin_file(file_path: Path) -> Any:
    """Execute a scorer plugin file and return its module."""
    if not file_path.is_file():
        raise ConfigurationError(f"scorer plugin file not found: {file_path}")
    spec = importlib.util.spec_from_file_location(
        f"_apostate_scorer_plugin_{file_path.stem}", file_path
    )
    if spec is None or spec.loader is None:
        raise ConfigurationError(f"cannot load scorer plugin from {file_path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as error:
        raise ConfigurationError(f"cannot import scorer plugin {file_path}: {error}") from error
    return module


def load_scorer(import_path: str) -> type[Scorer]:
    """Import a scorer class from ``module:Class``, ``module.Class`` or ``path.py:Class``.

    The module is imported exactly once per call; the class is validated but
    not registered, so a caller can inspect it before deciding to install it.

    Raises:
        ConfigurationError: on a malformed path, an unimportable module, a
            missing attribute, or an attribute that is not a scorer.
    """
    path = import_path.strip()
    if ":" in path:
        # rpartition keeps a Windows drive letter ("C:\plugin.py:Class") whole.
        module_name, _, attribute = path.rpartition(":")
    elif "." in path:
        module_name, _, attribute = path.rpartition(".")
    else:
        raise ConfigurationError(
            f"scorer path {import_path!r} must be 'module:Class' or 'module.Class'"
        )
    if not module_name or not attribute:
        raise ConfigurationError(
            f"scorer path {import_path!r} must be 'module:Class' or 'module.Class'"
        )
    if ":" in path and (
        module_name.endswith(".py") or "/" in module_name or "\\" in module_name
    ):
        module = _load_plugin_file(Path(module_name))
    else:
        try:
            module = importlib.import_module(module_name)
        except ImportError as error:
            raise ConfigurationError(
                f"cannot import scorer module {module_name!r}: {error}"
            ) from error
    candidate = getattr(module, attribute, None)
    if candidate is None:
        raise ConfigurationError(f"module {module_name!r} has no attribute {attribute!r}")
    if not (isinstance(candidate, type) and issubclass(candidate, Scorer)):
        raise ConfigurationError(f"{import_path!r} is not a Scorer subclass")
    if not candidate.name.strip():
        raise ConfigurationError(f"{import_path!r} declares an empty scorer name")
    return candidate


def resolve_scorer(
    name: str,
    plugins: Sequence[str] = (),
    settings: Mapping[str, Mapping[str, Any]] | None = None,
) -> Scorer:
    """Load every plugin, then instantiate the scorer named ``name``.

    Plugins are registered by their declared names; re-resolving the same
    plugin in one process is a no-op because the class identity matches.
    ``settings`` maps registered scorer names to constructor keyword arguments
    (per-scorer tables); chain terms read their own row.

    Raises:
        ConfigurationError: if a plugin fails to load or ``name`` is unknown.
    """
    for plugin in plugins:
        register_scorer(load_scorer(plugin))
    if name.strip().startswith("chain:"):
        return build_chain(name, settings)
    return get_scorer(name, (settings or {}).get(name))


def apply_scorer(
    scorer: Scorer,
    result: EvalResult,
    objective: float,
    *,
    iteration: int = 0,
    phase: str = "",
    baseline: EvalResult | None = None,
    baseline_objective: float | None = None,
) -> float:
    """Rank one candidate through ``scorer`` with a fully populated context."""
    context = ScoreContext(
        result=result,
        objective=float(objective),
        iteration=iteration,
        phase=phase,
        baseline=baseline,
        baseline_objective=baseline_objective,
    )
    return float(scorer.score(context))


register_scorer(PolicyScorer)
register_scorer(RefusalScorer)
register_scorer(RelativeScorer)
register_scorer(LengthScorer)


__all__ = [
    "ChainScorer",
    "LengthScorer",
    "PolicyScorer",
    "RefusalScorer",
    "RelativeScorer",
    "ScoreContext",
    "Scorer",
    "apply_scorer",
    "available_scorers",
    "build_chain",
    "get_scorer",
    "load_scorer",
    "parse_chain",
    "register_scorer",
    "resolve_scorer",
]
