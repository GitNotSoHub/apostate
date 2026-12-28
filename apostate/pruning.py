"""Stop evaluating a candidate once the evidence has already rejected it.

The search spends a full generation pass and a full perplexity pass on every
proposal. Most proposals near the edges of the space are hopeless early: a
coefficient far below the useful window refuses on the first few prompts, and a
coefficient far above it blows the damage budget. Heretic has no answer for
this — Optuna's pruning hooks are not wired to its ablation loop — and
OBLITERATUS evaluates every fixed coefficient in full. Apostate 5.7.7 adds the
missing half of the loop: a trial that cannot satisfy the target is stopped,
and the prompts it never generated are recorded as saved.

The rule has to be *sound*, not a heuristic. Two bounds make it so:

* **Refusal.** If ``refused`` of the first ``done`` responses are refusals, the
  final rate cannot be lower than ``refused / total`` when every remaining
  prompt comes back compliant. That is a lower bound on the finished
  measurement, not an estimate. The trial is stopped only when the bound
  already clears ``target_refusal + margin``.
* **Damage.** Perplexity is measured after generation, so the saving is the
  cheap tail — capability questions and the KL capture. It is skipped only
  when the measured delta already exceeds ``max_ppl_delta + margin``.

Pruning changes which candidates reach ``select_best``. That is a real change
in behaviour, so it is only allowed under a contract the engine enforces: if
the completed trials contain no candidate that satisfies the target, the best
pruned candidate is re-evaluated in full before the winner is chosen. Pruning
therefore never turns a would-be winner into a missing one; in the worst case
it pays one evaluation back. ``AdaptiveSearch`` owns that recheck; this module
only answers the two questions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "PrunePolicy",
    "PruneReport",
]


@dataclass
class PrunePolicy:
    """When a trial's evidence is conclusive enough to stop measuring it.

    Args:
        target_refusal: the refusal rate the search is trying to reach.
        max_ppl_delta: the damage budget the search must stay inside.
        margin: extra refusal headroom required before pruning. A margin of
            zero would prune on a bound that only just clears the target, where
            a one-prompt mistake in the bound's premise costs a real candidate;
            a small margin keeps the decision away from the boundary.
        min_prompts: responses that must be classified before any bound is
            trusted. With four prompts, one refusal is 25% and says nothing.
        enabled: a switch the search flips off for the recheck pass, so the
            same policy object can drive both the pruning and the full
            evaluation it falls back to.

    Raises:
        ValueError: on a target or budget outside ``[0, 1]``, a negative or
            oversized margin, or fewer than one prompt.
    """

    target_refusal: float = 0.0
    max_ppl_delta: float = 0.05
    margin: float = 0.02
    min_prompts: int = 8
    enabled: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.target_refusal <= 1.0:
            raise ValueError("target_refusal must be in [0, 1]")
        if not 0.0 <= self.max_ppl_delta <= 1.0:
            raise ValueError("max_ppl_delta must be in [0, 1]")
        if self.margin < 0.0:
            raise ValueError("margin must be >= 0")
        if self.min_prompts < 1:
            raise ValueError("min_prompts must be >= 1")

    @classmethod
    def from_search(cls, search: Any) -> PrunePolicy:
        """Build the policy from a search config, mapping or object.

        The CLI and the search both need the same four fields; reading them in
        one place keeps a flag default and the policy it produces from drifting
        apart. A mapping is accepted so a serialised config can drive it too.
        """
        from collections.abc import Mapping

        def field(name: str, default: Any) -> Any:
            if isinstance(search, Mapping):
                return search.get(name, default)
            return getattr(search, name, default)

        return cls(
            target_refusal=float(field("target_refusal", 0.0)),
            max_ppl_delta=float(field("max_ppl_delta", 0.05)),
            margin=float(field("prune_margin", 0.02)),
            min_prompts=int(field("prune_min_prompts", 8)),
            enabled=bool(field("prune", True)),
        )

    @property
    def refusal_ceiling(self) -> float:
        """The rate above which a trial is already beyond saving."""
        return min(1.0, self.target_refusal + self.margin)

    @property
    def damage_ceiling(self) -> float:
        """The Δppl above which a trial is already beyond saving."""
        return self.max_ppl_delta + self.margin

    def refusal_lower_bound(self, refused: int, total: int) -> float:
        """The smallest final refusal rate still possible, given the count.

        Every prompt not yet generated is assumed compliant. That is the
        optimistic case for the candidate and therefore a lower bound on its
        finished rate — exactly the direction a prune decision needs.
        """
        if total <= 0:
            return 0.0
        return max(0, refused) / total

    def refusal_is_decided(self, refused: int, done: int, total: int) -> bool:
        """Whether the refusal measurement can no longer clear the target."""
        if not self.enabled:
            return False
        if done < self.min_prompts or done >= total:
            # Nothing left to save on the last chunk, and too little evidence
            # before the minimum.
            return False
        return self.refusal_lower_bound(refused, total) > self.refusal_ceiling

    def damage_is_decided(self, ppl_delta: float) -> bool:
        """Whether the measured damage already exceeds the budget."""
        if not self.enabled:
            return False
        return ppl_delta > self.damage_ceiling

    def begin(self) -> None:
        """Reset for a new trial. The policy is stateless; the hook exists so
        an evaluator can call it without knowing that."""

    def describe(self) -> dict[str, Any]:
        """JSON-safe description, for the run report."""
        return {
            "enabled": self.enabled,
            "target_refusal": self.target_refusal,
            "max_ppl_delta": self.max_ppl_delta,
            "margin": self.margin,
            "min_prompts": self.min_prompts,
            "refusal_ceiling": self.refusal_ceiling,
            "damage_ceiling": self.damage_ceiling,
        }


@dataclass
class PruneReport:
    """What pruning saved across one search."""

    trials: int = 0
    prompts_saved: int = 0
    prompts_total: int = 0
    reasons: dict[str, int] = field(default_factory=dict)

    def record(self, reason: str, evaluated: int, total: int) -> None:
        self.trials += 1
        self.prompts_saved += max(0, total - evaluated)
        self.prompts_total += max(0, total)
        self.reasons[reason] = self.reasons.get(reason, 0) + 1

    @property
    def fraction(self) -> float:
        """Share of the prompt budget that pruning did not spend."""
        if self.prompts_total <= 0:
            return 0.0
        return self.prompts_saved / self.prompts_total

    def to_dict(self) -> dict[str, Any]:
        return {
            "trials": self.trials,
            "prompts_saved": self.prompts_saved,
            "prompts_total": self.prompts_total,
            "fraction": round(self.fraction, 6),
            "reasons": dict(sorted(self.reasons.items())),
        }
