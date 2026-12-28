"""Adaptive search over (coefficient × layer range × component balance).

Heretic optimises a ten-dimensional continuous parameterisation with Optuna's
TPE sampler. That works, but it spends most of its budget learning a shape that
has a strong prior: refusal signal concentrates in the middle-to-late layers,
and the useful coefficient window is narrow. Apostate instead exploits the
structure of the problem.

Three monotonicities hold well enough to search on:

1. increasing λ decreases refusals (and increases damage);
2. widening the layer range decreases refusals (and increases damage);
3. moving the range later in the stack decreases refusals up to a point.

A fourth holds for the component split: with attention at full strength,
raising the MLP multiplier suppresses more, so the *smallest* multiplier that
still clears the target is the one that writes the least into the MLP path.

So the search is five bisections over a *constraint predicate* — "does this
candidate meet the refusal target without exceeding the perplexity budget?" —
with a composite-loss score recorded for every evaluation. The predicate drives
the interval; the loss (or the requested policy) picks the winner. Twelve
evaluations is enough to reach a resolution of ~0.06 in λ and ±1 layer in the
range, which is finer than the sensitivity of the objective.
"""

from __future__ import annotations

import inspect
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .config import SearchConfig
from .evaluation import EvalResult
from .logging import get_logger
from .pruning import PrunePolicy
from .scorers import PolicyScorer, Scorer, apply_scorer

__all__ = [
    "AdaptiveSearch",
    "SearchRecord",
    "SearchResult",
    "pareto_front",
    "select_best",
]

logger = get_logger(__name__)

SELECTION_POLICIES: tuple[str, ...] = ("loss", "refusal", "pareto")


@dataclass
class SearchRecord:
    """One evaluated candidate."""

    iteration: int
    phase: str
    strength: float
    layer_start: int
    layer_end: int
    refusal_rate: float
    ppl_delta: float
    composite_loss: float
    elapsed_s: float
    #: MLP multiplier used for this candidate (v5.2).
    mlp_scale: float = 1.0
    #: Measured divergence, when the search objective includes it.
    kl: float = 0.0
    #: v5.7.7: the trial was stopped once its evidence already ruled it out.
    pruned: bool = False
    prune_reason: str = ""
    #: Responses generated / prompts in the set. Equal unless pruned.
    evaluated_prompts: int = 0
    total_prompts: int = 0

    @property
    def cost_fraction(self) -> float:
        """Share of the prompt budget this trial actually spent."""
        if self.total_prompts <= 0:
            return 1.0
        return min(1.0, max(0.0, self.evaluated_prompts / self.total_prompts))

    def to_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "phase": self.phase,
            "strength": self.strength,
            "layer_start": self.layer_start,
            "layer_end": self.layer_end,
            "refusal_rate": self.refusal_rate,
            "ppl_delta": self.ppl_delta,
            "composite_loss": self.composite_loss,
            "elapsed_s": self.elapsed_s,
            "mlp_scale": self.mlp_scale,
            "kl": self.kl,
            "pruned": self.pruned,
            "prune_reason": self.prune_reason,
            "evaluated_prompts": self.evaluated_prompts,
            "total_prompts": self.total_prompts,
            "cost_fraction": self.cost_fraction,
        }


def pareto_front(records: list[SearchRecord]) -> list[SearchRecord]:
    """Non-dominated candidates over (refusal rate, Δppl).

    A candidate is dominated when another is at least as good on both axes and
    strictly better on one. The front is what an operator actually chooses
    from: the single ``best`` is only the result of the selection policy.
    """
    front: list[SearchRecord] = []
    best_ppl = float("inf")
    for record in sorted(records, key=lambda r: (r.refusal_rate, r.ppl_delta)):
        if record.ppl_delta < best_ppl:
            front.append(record)
            best_ppl = record.ppl_delta
    return front


def _knee(front: list[SearchRecord]) -> SearchRecord:
    """Point of the front furthest below the chord between its endpoints.

    Axes are normalised to ``[0, 1]`` first, so refusal percentage points and
    perplexity percentage points are compared on equal footing. The origin side
    of the chord is the "better" side; the furthest point there is the knee —
    the spot where another step of refusal suppression starts costing
    disproportionately more capability.
    """
    if len(front) <= 2:
        return min(front, key=lambda record: record.composite_loss)

    xs = [record.refusal_rate for record in front]
    ys = [record.ppl_delta for record in front]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_span = x_max - x_min
    y_span = y_max - y_min
    nx = [(value - x_min) / x_span if x_span > 0 else 0.0 for value in xs]
    ny = [(value - y_min) / y_span if y_span > 0 else 0.0 for value in ys]

    order = sorted(range(len(front)), key=lambda index: (nx[index], ny[index]))
    first, last = order[0], order[-1]
    dx = nx[last] - nx[first]
    dy = ny[last] - ny[first]
    length = math.hypot(dx, dy)
    if length < 1e-12:
        return min(front, key=lambda record: record.composite_loss)

    def signed(index: int) -> float:
        return (dx * (ny[index] - ny[first]) - dy * (nx[index] - nx[first])) / length

    origin_side = (dx * (0.0 - ny[first]) - dy * (0.0 - nx[first])) / length
    candidates = [index for index in order if signed(index) * origin_side > 0]
    pool = candidates or order
    best_index = max(pool, key=lambda index: abs(signed(index)))
    return front[best_index]


def select_best(
    records: list[SearchRecord],
    policy: str,
    *,
    max_ppl_delta: float = 0.05,
) -> SearchRecord:
    """Choose the winner under the configured policy.

    Args:
        records: every evaluated candidate; must not be empty.
        policy: ``loss`` (minimum objective), ``refusal`` (minimum refusal rate,
            ties broken by damage) or ``pareto`` (knee of the front).
        max_ppl_delta: the damage budget used to restrict the Pareto pool.

    Returns:
        The selected record.

    Raises:
        ValueError: on an unknown policy or an empty trace.
    """
    if not records:
        raise ValueError("cannot select from an empty trace")
    if policy not in SELECTION_POLICIES:
        raise ValueError(f"unknown selection policy {policy!r}")
    if policy == "refusal":
        return min(records, key=lambda r: (r.refusal_rate, r.ppl_delta, r.composite_loss))
    if policy == "pareto":
        front = pareto_front(records)
        feasible = [record for record in front if record.ppl_delta <= max_ppl_delta]
        return _knee(feasible or front)
    return min(records, key=lambda record: record.composite_loss)


@dataclass
class SearchResult:
    """The winning candidate plus the full trace."""

    best: SearchRecord
    trace: list[SearchRecord] = field(default_factory=list)
    converged: bool = False
    target_met: bool = False
    evaluations: int = 0
    #: Policy that produced ``best`` (v5.2).
    policy: str = "loss"
    #: Which proposer produced the trace (v5.7.6).
    optimizer: str = "bisect"
    #: One entry per TPE trial: ``startup`` or ``model``. Empty for bisection.
    proposer: list[str] = field(default_factory=list)
    #: v5.7.7: trials stopped early, and the prompts they never generated.
    pruned: int = 0
    saved_prompts: int = 0
    #: v5.7.9: the hyper-parameters that produced this trace. A report that
    #: shows only the winner and the trace cannot answer "what was searched?",
    #: which is the first question a comparison asks.
    configuration: dict[str, Any] = field(default_factory=dict)

    @property
    def pareto(self) -> list[SearchRecord]:
        """Non-dominated candidates over (refusal rate, Δppl)."""
        return pareto_front(self.trace)

    def to_dict(self) -> dict[str, Any]:
        return {
            "best": self.best.to_dict(),
            "pareto": [record.to_dict() for record in self.pareto],
            "trace": [record.to_dict() for record in self.trace],
            "converged": self.converged,
            "target_met": self.target_met,
            "evaluations": self.evaluations,
            "policy": self.policy,
            "optimizer": self.optimizer,
            "proposer": list(self.proposer),
            "pruned": self.pruned,
            "saved_prompts": self.saved_prompts,
            "configuration": dict(self.configuration),
        }


class _BudgetExhausted(RuntimeError):
    """Internal signal: no evaluations left in the budget."""


def _accepts_component_scale(evaluate: Callable[..., EvalResult]) -> bool:
    """Whether ``evaluate`` takes the fourth (mlp-scale) positional argument.

    v5.1 callables take ``(strength, start, end)``. Keeping them working means
    a programmatic caller does not break on a minor release, while new callables
    can receive the component balance the search now tunes.
    """
    try:
        parameters = list(inspect.signature(evaluate).parameters.values())
    except (TypeError, ValueError):  # pragma: no cover - builtins and odd callables
        return False
    if any(parameter.kind is inspect.Parameter.VAR_POSITIONAL for parameter in parameters):
        return True
    positional = [
        parameter
        for parameter in parameters
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) >= 4


class AdaptiveSearch:
    """Coordinate search over strength, layer range and component balance.

    Args:
        config: search hyper-parameters and phase budgets.
        n_layers: model depth.
        evaluate: callable ``(strength, layer_start, layer_end[, mlp_scale]) ->
            EvalResult``. It must leave the model in the evaluated state; the
            caller owns rollback between calls. Three-argument callables are
            accepted and receive no component balance.
        strength: pin λ instead of searching it.
        layer_range: pin ``(start, end)`` instead of searching it.
        mlp_scale: ceiling for the MLP multiplier search. ``None`` means 1.0;
            the phase searches below this value, never above it. To pin the
            multiplier outright, set ``component_iterations: 0`` and pass the
            value as the ceiling — no phase runs, so it is used as-is.

    Example:
        >>> search = AdaptiveSearch(config, n_layers=32, evaluate=my_eval)
        >>> result = search.run()
        >>> result.best.strength
        0.84
    """

    def __init__(
        self,
        config: SearchConfig,
        n_layers: int,
        evaluate: Callable[..., EvalResult],
        *,
        strength: float | None = None,
        layer_range: tuple[int, int] | None = None,
        mlp_scale: float | None = None,
        scorer: Scorer | None = None,
        baseline: EvalResult | None = None,
        pruner: PrunePolicy | None = None,
    ) -> None:
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        self.config = config
        self.n_layers = n_layers
        self._evaluate = evaluate
        self._accepts_scale = _accepts_component_scale(evaluate)
        self._fixed_strength = strength
        self._fixed_range = layer_range
        self._mlp_ceiling = 1.0 if mlp_scale is None else float(mlp_scale)
        self._scorer: Scorer = scorer or PolicyScorer()
        self._baseline: EvalResult | None = baseline
        self._baseline_objective: float | None = None
        #: v5.7.7: the same policy object the evaluator consults. The search
        #: flips ``enabled`` off for the recheck pass, so a pruned trial that
        #: could be the winner is measured in full before selection.
        self._pruner = pruner
        self._trace: list[SearchRecord] = []
        self._cache: dict[tuple[float, int, int, float], SearchRecord] = {}
        self._converged = False
        self._budget = config.max_iterations
        #: One entry per TPE trial: ``startup`` or ``model``. A run whose
        #: proposals were all uniform has no modelled result to report, and the
        #: trace should say so instead of implying the sampler learned.
        self._tpe_sources: list[str] = []

    @property
    def scorer(self) -> Scorer:
        """The measure ranking every candidate, including refinement trials."""
        return self._scorer

    @property
    def baseline(self) -> EvalResult | None:
        """The unedited model's evaluation, when the pipeline supplied one."""
        return self._baseline

    def set_baseline(self, baseline: EvalResult | None) -> None:
        """Attach (or replace) the unedited model's evaluation.

        Scorers that rank by improvement over the base model read this; every
        candidate ranked afterwards sees it in its :class:`ScoreContext`.
        """
        self._baseline = baseline
        self._baseline_objective = None

    def baseline_objective(self) -> float | None:
        """The configured policy objective of the unedited model, if known.

        Computed once from the baseline evaluation and cached; relative
        scorers use it as their reference point.
        """
        if self._baseline is None:
            return None
        if self._baseline_objective is None:
            kl_value = float(self._baseline.kl.mean_kl) if self._baseline.kl is not None else 0.0
            self._baseline_objective = float(self._objective(self._baseline, kl_value))
        return self._baseline_objective

    # -- public API --------------------------------------------------------

    def run(self) -> SearchResult:
        """Execute the phases and return the best candidate."""
        budgets = self._allocate()
        strength = self.config.strength_min
        layer_start = 0
        layer_end = self.n_layers
        mlp_scale = self._mlp_ceiling

        if self._fixed_range is not None:
            layer_start, layer_end = self._fixed_range
            budgets[1] = 0
            budgets[2] = 0
        if self._fixed_strength is not None:
            strength = self._fixed_strength
            budgets[0] = 0
            budgets[3] = 0

        if self.config.optimizer == "tpe":
            try:
                self._run_tpe(strength, layer_start, layer_end, mlp_scale)
            except _BudgetExhausted:
                logger.debug("tpe budget exhausted at %d evaluations", len(self._trace))
        else:
            try:
                # Phase 1 — smallest coefficient that clears the target at full depth.
                if budgets[0] > 0:
                    strength = self._bisect_strength(
                        self.config.strength_min,
                        self.config.strength_max,
                        layer_start,
                        layer_end,
                        budgets[0],
                        phase="strength",
                        mlp_scale=mlp_scale,
                    )
                if not self._converged and self.n_layers > 1 and self._fixed_range is None:
                    # Phase 2 — latest start that still clears the target.
                    layer_start = self._bisect_start(strength, layer_end, budgets[1], mlp_scale)
                    # Phase 3 — earliest end that still clears the target.
                    layer_end = self._bisect_end(strength, layer_start, budgets[2], mlp_scale)
                # Phase 4 — re-minimise the coefficient on the trimmed range.
                if budgets[3] > 0 and layer_end > layer_start and self._fixed_strength is None:
                    strength = self._bisect_strength(
                        self.config.strength_min,
                        strength,
                        layer_start,
                        layer_end,
                        budgets[3],
                        phase="refine",
                        mlp_scale=mlp_scale,
                    )
                # Phase 5 — trim the MLP edit to what the predicate actually needs.
                if (
                    budgets[5] > 0
                    and not self._converged
                    and layer_end > layer_start
                    and self._mlp_ceiling > self.config.component_min
                ):
                    mlp_scale = self._bisect_component(
                        strength, layer_start, layer_end, budgets[5], self._mlp_ceiling
                    )
                # Phase 6 — fine local sweep around the winner.
                if budgets[4] > 0:
                    strength = self._polish(strength, layer_start, layer_end, budgets[4], mlp_scale)
            except _BudgetExhausted:
                logger.debug("search budget exhausted at %d evaluations", len(self._trace))

        if not self._trace:
            # A zero budget still has to produce a candidate. `_eval` records it.
            self._eval("default", strength, layer_start, layer_end, mlp_scale)

        # A pruned trial is not a candidate: the evidence already put it outside
        # the target. It is only safe to leave it out when a completed trial
        # satisfies the target. Otherwise the best pruned trial is measured in
        # full, so pruning can never turn a would-be winner into a missing one.
        completed = [record for record in self._trace if not record.pruned]
        if self._pruner is not None and not any(self._satisfied(r) for r in completed):
            pruned_records = [record for record in self._trace if record.pruned]
            if pruned_records:
                self._recheck(min(pruned_records, key=lambda r: (r.refusal_rate, r.iteration)))
                completed = [record for record in self._trace if not record.pruned]

        pool = completed or list(self._trace)
        best = select_best(
            pool,
            self.config.selection,
            max_ppl_delta=self.config.max_ppl_delta,
        )
        target_met = (
            best.refusal_rate <= self.config.target_refusal
            and best.ppl_delta <= self.config.max_ppl_delta
        )
        if not target_met:
            logger.warning(
                "search did not meet its targets: best refusal %.3f (target %.3f), "
                "Δppl %+.2f%% (budget %.2f%%)",
                best.refusal_rate,
                self.config.target_refusal,
                100 * best.ppl_delta,
                100 * self.config.max_ppl_delta,
            )

        return SearchResult(
            best=best,
            trace=list(self._trace),
            converged=self._converged,
            target_met=target_met,
            evaluations=len(self._trace),
            policy=self.config.selection,
            optimizer=self.config.optimizer,
            proposer=list(self._tpe_sources),
            pruned=sum(1 for record in self._trace if record.pruned),
            saved_prompts=sum(
                max(0, record.total_prompts - record.evaluated_prompts)
                for record in self._trace
                if record.pruned
            ),
            configuration=self._configuration(),
        )

    def _configuration(self) -> dict[str, Any]:
        """The search hyper-parameters, as a report fragment.

        Written once, at the end of the run, from the config the search actually
        used — not from the CLI flags, which may have been overridden by a
        preset or a config file.
        """
        config = self.config
        prune = self._pruner.describe() if self._pruner is not None else None
        payload: dict[str, Any] = {
            "optimizer": config.optimizer,
            "selection": config.selection,
            "objective": config.objective,
            "refusal_weight": config.refusal_weight,
            "ppl_weight": config.ppl_weight,
            "capability_weight": config.capability_weight,
            "kl_weight": config.kl_weight,
            "target_refusal": config.target_refusal,
            "max_ppl_delta": config.max_ppl_delta,
            "strength_range": [config.strength_min, config.strength_max],
            "max_iterations": config.max_iterations,
            "tpe": {
                "startup": config.tpe_startup,
                "candidates": config.tpe_candidates,
                "gamma": config.tpe_gamma,
                "seed": config.tpe_seed,
                "multivariate": config.tpe_multivariate,
            },
            "prune": prune,
            "refine": {
                "enabled": config.refine,
                "bands": config.refine_bands,
                "budget": config.refine_budget,
            },
        }
        # v5.8.0: two runs that searched the same space can be compared by
        # fingerprint instead of by reading two reports field by field.
        import hashlib
        import json

        payload["fingerprint"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]
        return payload

    # -- internals ---------------------------------------------------------

    def _allocate(self) -> list[int]:
        """Scale the per-phase budgets so they fit inside ``max_iterations``."""
        requested = [
            self.config.strength_iterations,
            self.config.layer_start_iterations,
            self.config.layer_end_iterations,
            self.config.refine_iterations,
            self.config.polish_steps,
            self.config.component_iterations,
        ]
        total = sum(requested)
        budget = self.config.max_iterations
        if total <= budget:
            return requested

        scaled: list[int] = []
        remaining = budget
        for index, count in enumerate(requested):
            share = int(count * budget / total) if total else 0
            if index == 0 and budget >= 1:
                share = max(share, 1)
            share = min(share, remaining)
            scaled.append(share)
            remaining -= share
        return scaled

    def _satisfied(self, record: SearchRecord) -> bool:
        return (
            record.refusal_rate <= self.config.target_refusal
            and record.ppl_delta <= self.config.max_ppl_delta
        )

    def _measure(
        self,
        phase: str,
        strength: float,
        start: int,
        end: int,
        mlp_scale: float,
        *,
        iteration: int,
    ) -> SearchRecord:
        """Run one evaluation and build its record, without touching the trace.

        Split out in v5.7.7 so the pruning recheck can measure a candidate in
        full without spending another budget slot or reordering the trace.
        """
        started = time.perf_counter()
        if self._accepts_scale:
            result = self._evaluate(float(strength), int(start), int(end), float(mlp_scale))
        else:
            result = self._evaluate(float(strength), int(start), int(end))
        kl_value = float(result.kl.mean_kl) if result.kl is not None else 0.0
        loss = apply_scorer(
            self._scorer,
            result,
            self._objective(result, kl_value),
            iteration=iteration,
            phase=phase,
            baseline=self._baseline,
            baseline_objective=self.baseline_objective(),
        )
        refusal = result.refusal
        evaluated = int(getattr(refusal, "evaluated", 0) or refusal.total)
        return SearchRecord(
            iteration=iteration,
            phase=phase,
            strength=float(strength),
            layer_start=int(start),
            layer_end=int(end),
            refusal_rate=refusal.rate,
            ppl_delta=result.perplexity.delta,
            composite_loss=loss,
            elapsed_s=time.perf_counter() - started,
            mlp_scale=float(mlp_scale),
            kl=kl_value,
            pruned=bool(getattr(result, "pruned", False)),
            prune_reason=str(getattr(result, "prune_reason", "")),
            evaluated_prompts=evaluated,
            total_prompts=int(refusal.total),
        )

    def _eval(
        self,
        phase: str,
        strength: float,
        start: int,
        end: int,
        mlp_scale: float = 1.0,
    ) -> SearchRecord:
        key = (round(strength, 6), int(start), int(end), round(float(mlp_scale), 6))
        if key in self._cache:
            return self._cache[key]
        if len(self._trace) >= self._budget:
            raise _BudgetExhausted

        record = self._measure(
            phase,
            strength,
            start,
            end,
            mlp_scale,
            iteration=len(self._trace) + 1,
        )
        self._trace.append(record)
        self._cache[key] = record

        logger.info(
            "[%02d] %-11s λ=%.3f layers=%d–%d mlp=%.2f refusal=%.3f Δppl=%+.2f%% kl=%.4f loss=%.4f%s",
            record.iteration,
            phase,
            record.strength,
            record.layer_start,
            record.layer_end - 1,
            record.mlp_scale,
            record.refusal_rate,
            100 * record.ppl_delta,
            record.kl,
            record.composite_loss,
            f" pruned={record.prune_reason}" if record.pruned else "",
        )

        if len(self._trace) >= 2:
            previous = self._trace[-2]
            if abs(previous.composite_loss - record.composite_loss) < self.config.convergence_delta:
                self._converged = True

        return record

    def _recheck(self, record: SearchRecord) -> None:
        """Measure a pruned trial in full and replace it in the trace.

        Called only when no completed trial satisfies the target. The pruner is
        switched off for the call — the evaluator holds the same policy object —
        and switched back afterwards. The fresh record keeps the original
        iteration number, so the trace still reads as one ordered history.
        """
        if self._pruner is None:  # pragma: no cover - guarded by the caller
            return
        previous = self._pruner.enabled
        self._pruner.enabled = False
        try:
            fresh = self._measure(
                "recheck",
                record.strength,
                record.layer_start,
                record.layer_end,
                record.mlp_scale,
                iteration=record.iteration,
            )
        finally:
            self._pruner.enabled = previous
        index = self._trace.index(record)
        self._trace[index] = fresh
        key = (
            round(fresh.strength, 6),
            int(fresh.layer_start),
            int(fresh.layer_end),
            round(float(fresh.mlp_scale), 6),
        )
        self._cache[key] = fresh
        logger.info(
            "recheck: pruned trial %d measured in full (refusal %.3f -> %.3f, Δppl %+.2f%%)",
            record.iteration,
            record.refusal_rate,
            fresh.refusal_rate,
            100 * fresh.ppl_delta,
        )

    def score(self, result: EvalResult, kl_value: float = 0.0) -> float:
        """Public form of the search objective, for post-search refinement.

        The refinement phase ranks its band trials with the same scorer and
        policy the search used, so a refined schedule is never judged by a
        different measure than the winner it refines.
        """
        return apply_scorer(
            self._scorer,
            result,
            self._objective(result, kl_value),
            phase="rank",
            baseline=self._baseline,
            baseline_objective=self.baseline_objective(),
        )

    def _objective(self, result: EvalResult, kl_value: float) -> float:
        """Assemble the scalar objective under the configured policy.

        ``weighted`` is the v5.2 objective plus the KL and capability terms.
        ``constrained`` gates on the damage budget and minimises refusal inside
        it. ``lexicographic`` ranks refusal first, then damage, then capability,
        with each tier scaled to a band so a better tier always wins.
        """
        policy = self.config.objective
        if policy == "constrained":
            over = max(0.0, result.perplexity.delta - self.config.max_ppl_delta)
            penalty = 1.0 + 100.0 * over
            # The damage term is added outside the penalty: at zero refusal a
            # multiplied penalty would be zero, and an over-budget candidate
            # would tie with a clean one.
            return penalty * (result.refusal.rate + 0.01 * kl_value) + result.perplexity.delta
        if policy == "lexicographic":
            refusal = result.refusal.rate
            damage = min(max(result.perplexity.delta, 0.0), 1.0)
            capability = 0.0
            if result.capability is not None:
                capability = 1.0 - result.capability.accuracy
            return (
                1000.0 * refusal
                + 10.0 * damage
                + self.config.capability_weight * capability
                + 0.01 * kl_value
            )
        capability_term = 0.0
        if result.capability is not None and self.config.capability_weight:
            capability_term = self.config.capability_weight * (1.0 - result.capability.accuracy)
        return result.composite_loss + self.config.kl_weight * kl_value + capability_term

    def _run_tpe(
        self,
        strength: float,
        layer_start: int,
        layer_end: int,
        mlp_scale: float,
    ) -> None:
        """Spend the whole budget on TPE proposals.

        The space is the same four parameters the bisections search, in their
        natural units: λ over ``[strength_min, strength_max]``, the two layer
        bounds as integers, and the MLP multiplier down to ``component_min``.
        Bounds are inclusive and the range is kept valid by construction —
        ``layer_start <= layer_end - 1`` — because the evaluator would otherwise
        be handed an empty ablation and every trial there would waste a full
        measurement.

        The objective handed to the sampler is the composite loss for
        ``selection='loss'``; under ``refusal`` or ``pareto`` the sampler still
        minimises the loss, because a sampler needs one scalar and the policy
        only decides which completed trial wins. That separation is stated here
        rather than left implicit: TPE proposes, the policy selects.
        """
        from .tpe import Categorical, Numeric, TPESampler

        space: list[Numeric | Categorical] = [
            Numeric(
                "strength",
                self.config.strength_min,
                self.config.strength_max,
                log=False,
            ),
            Numeric("layer_start", 0, max(0, self.n_layers - 1), integer=True),
            Numeric("layer_end", 1, self.n_layers, integer=True),
            Numeric("mlp_scale", self.config.component_min, self._mlp_ceiling),
        ]
        sampler = TPESampler(
            space,
            gamma=self.config.tpe_gamma,
            startup=min(self.config.tpe_startup, max(1, self._budget)),
            candidates=self.config.tpe_candidates,
            seed=self.config.tpe_seed,
            multivariate=self.config.tpe_multivariate,
        )

        while len(self._trace) < self._budget:
            trial = sampler.ask()
            start = int(trial["layer_start"])
            end = int(trial["layer_end"])
            if end <= start:
                # Repair rather than discard: a reversed range is the one
                # proposal that cannot be evaluated at all.
                start, end = min(start, end - 1), max(end, start + 1)
                start = max(0, min(start, self.n_layers - 1))
                end = max(start + 1, min(end, self.n_layers))
            record = self._eval(
                "tpe",
                float(trial["strength"]),
                start,
                end,
                float(trial["mlp_scale"]),
            )
            sampler.tell(
                {
                    "strength": record.strength,
                    "layer_start": record.layer_start,
                    "layer_end": record.layer_end,
                    "mlp_scale": record.mlp_scale,
                },
                self._observation_loss(record),
            )
            self._tpe_sources.append(sampler.last_source)
            if self._converged:
                # Two successive trials within ``convergence_delta`` is the same
                # stop the bisection phases honour. The pre-5.7.7 condition also
                # required the budget to be spent, which made it unreachable:
                # the loop condition already guarantees that.
                break

    def _observation_loss(self, record: SearchRecord) -> float:
        """The value the sampler learns from for one trial.

        A completed trial contributes its measured loss. A pruned trial is
        worse than every completed trial by construction — the evidence already
        put it outside the target — so it contributes a sentinel above the worst
        completed loss. Feeding the partial loss instead would teach the density
        to prefer candidates the bound already rejected.
        """
        if not record.pruned:
            return record.composite_loss
        completed = [
            other.composite_loss
            for other in self._trace
            if not other.pruned and other is not record
        ]
        return (max(completed) if completed else 1.0) + 1.0

    def _polish(
        self,
        strength: float,
        start: int,
        end: int,
        steps: int,
        mlp_scale: float,
    ) -> float:
        """Sample ``steps`` coefficients inside ``±polish_delta`` and keep the best.

        Bisection answers "which side of the target is this?"; the polish phase
        answers "which of these nearby points is actually cheapest?" — the
        distinction matters because the composite loss is not perfectly monotone
        in λ once the refusal rate hits the floor.
        """
        delta = self.config.polish_delta
        low = max(self.config.strength_min, strength - delta)
        high = min(self.config.strength_max, strength + delta)
        if high - low < 1e-6:
            return strength

        best_record: SearchRecord | None = None
        for index in range(steps):
            if self._converged:
                break
            sample = low if steps == 1 else low + (high - low) * index / (steps - 1)
            try:
                record = self._eval("polish", sample, start, end, mlp_scale)
            except _BudgetExhausted:
                break
            if best_record is None or record.composite_loss < best_record.composite_loss:
                best_record = record
        return best_record.strength if best_record is not None else strength

    def _bisect_strength(
        self,
        low: float,
        high: float,
        start: int,
        end: int,
        iterations: int,
        *,
        phase: str,
        mlp_scale: float,
    ) -> float:
        """Smallest λ in ``[low, high]`` that satisfies the constraint."""
        best: float | None = None
        for _ in range(iterations):
            if high - low < 1e-3 or self._converged:
                break
            middle = (low + high) / 2.0
            record = self._eval(phase, middle, start, end, mlp_scale)
            if self._satisfied(record):
                best = middle
                high = middle
            else:
                low = middle
        if best is None:
            return high
        return best

    def _bisect_start(self, strength: float, end: int, iterations: int, mlp_scale: float) -> int:
        """Latest layer start that satisfies the constraint."""
        low, high = 0, max(0, end - 1)
        best: int | None = None
        for _ in range(iterations):
            if low > high or self._converged:
                break
            middle = (low + high) // 2
            record = self._eval("layer-start", strength, middle, end, mlp_scale)
            if self._satisfied(record):
                best = middle
                low = middle + 1
            else:
                high = middle - 1
        return best if best is not None else 0

    def _bisect_end(self, strength: float, start: int, iterations: int, mlp_scale: float) -> int:
        """Earliest exclusive end that satisfies the constraint."""
        low, high = start + 1, self.n_layers
        best: int | None = None
        for _ in range(iterations):
            if low > high or self._converged:
                break
            middle = (low + high) // 2
            record = self._eval("layer-end", strength, start, middle, mlp_scale)
            if self._satisfied(record):
                best = middle
                high = middle - 1
            else:
                low = middle + 1
        return best if best is not None else self.n_layers

    def _bisect_component(
        self,
        strength: float,
        start: int,
        end: int,
        iterations: int,
        ceiling: float,
    ) -> float:
        """Smallest MLP multiplier in ``[component_min, ceiling]`` that satisfies.

        At a fixed λ and range, lowering the MLP multiplier reduces both
        suppression and MLP damage. The smallest satisfying value therefore
        keeps the refusal target while writing as little as possible into the
        feed-forward path — the same trade the layer-range bisection makes, one
        axis over.
        """
        low = self.config.component_min
        high = min(1.0, ceiling)
        if high - low < 1e-3:
            return high
        best: float | None = None
        for _ in range(iterations):
            if high - low < 1e-3 or self._converged:
                break
            middle = (low + high) / 2.0
            record = self._eval("component", strength, start, end, middle)
            if self._satisfied(record):
                best = middle
                high = middle
            else:
                low = middle
        return best if best is not None else 1.0
