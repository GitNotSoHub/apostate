# Ranking through a scorer — one engine, swappable measures

Heretic exposes its objective as a `Scorer` ABC: the optimizer asks a scorer
for a number, built-in and third-party scorers are selected by import path, and
the search engine never learns which measure is ranking its candidates.
Apostate's search had the opposite shape: it computed one policy objective and
hardwired that as the ranking measure, so extending the measure meant editing
the engine.

5.4.3 adopts the registry half of Heretic's design, without the optimizer
dependency:

```python
from apostate.scorers import ScoreContext, Scorer


class SafetyFirst(Scorer):
    name = "safety-first"
    description = "refusal rate, quadruple-weighted against damage"

    def score(self, ctx: ScoreContext) -> float:
        return 4.0 * ctx.result.refusal.rate + max(0.0, ctx.result.perplexity.delta)
```

Select it with a plugin path and a name:

```bash
apostate run --model Qwen/Qwen3-8B \
    --scorer-plugin mypackage.scorers:SafetyFirst \
    --scorer safety-first
```

The search and the [refinement](refinement.md) both rank through the same
scorer, so a refined schedule is judged by the measure that chose the winner.

## The context

A scorer sees everything the engine measured, already assembled:

| field | value |
|---|---|
| `result` | the full `EvalResult` — refusal, perplexity, capability, KL |
| `objective` | the built-in policy objective, precomputed |
| `iteration` | the candidate's position in the trace (1-based; 0 outside a search) |
| `phase` | the search phase that produced the candidate |
| `baseline` | the unedited model's evaluation, when available |
| `baseline_objective` | the unedited model's policy objective, when available |

`objective` is the key convenience: the default `policy` scorer returns it
verbatim, so a plugin can add a term on top of the existing policy instead of
reimplementing the weighted/constrained/lexicographic logic. Lower is better,
everywhere.

`baseline_objective` is populated by the engine from the same policy, so a
scorer can rank *improvement* (`objective - baseline_objective`) without
re-deriving the policy or touching the base model. Heretic ranks its trials
relative to the model that entered optimization; this is the same reference
point, supplied as data.

## Contract for plugins

- Subclass `Scorer`, set a non-empty unique `name`, implement
  `score(ctx) -> float`.
- Optional: override `baseline_score(ctx)` if ranking by improvement over the
  unedited model rather than by raw score.
- Load with `module:Class` (or `module.Class`). The class is validated on load:
  it must be a `Scorer` subclass with a name.
- Registration is by declared name. Two different classes claiming the same
  name is an error, not a silent overwrite.

```python
from apostate.scorers import load_scorer, register_scorer

cls = load_scorer("mypackage.scorers:SafetyFirst")
register_scorer(cls)
```

`resolve_scorer(name, plugins)` is the one-call form the pipeline uses: load
and register every plugin, then instantiate the named scorer. Unknown names
raise a `ConfigurationError` listing every registered scorer, so a typo costs
one line, not a stack trace.

## Built-ins

| name | measure |
|---|---|
| `policy` | the configured objective policy — identical to Apostate's built-in ranking |
| `refusal` | refusal rate with a `1e-4`-scaled perplexity-damage tiebreaker |
| `relative` | policy objective minus the unedited model's policy objective |
| `chain` | weighted sum of registered scorers, selected by spec |

`policy` is the default and preserves every prior release's behaviour exactly.
`refusal` is the honest alternative when the damage budget is managed
separately and the only thing that matters is the refusal floor. `relative`
scores a no-op candidate at `0.0` and a better-than-base candidate negative —
useful when the search should be rewarded for *not* damaging the base model as
much as for suppressing refusal.

## Composition

Most real preferences are a mix: refusal first, but only while damage stays
bounded; or policy objective, with the relative improvement used as a
tiebreaker. 5.4.7 answers that with a spec instead of a new objective policy:

```bash
apostate run --model Qwen/Qwen3-8B \
    --scorer "chain:refusal*0.7+relative*0.3"
```

Every term is a registered scorer and a positive weight; the chain sums
``weight × score`` and keeps lower-is-better. A term without ``*weight`` counts
as ``1.0``. The spec is self-describing and is written to the run report, so a
chain run is reproducible without a plugin file. Unknown names, empty terms,
non-numeric weights, non-positive weights, and nested ``chain`` terms are
rejected before a run starts.

``parse_chain(spec)`` returns the terms, ``build_chain(spec)`` validates and
instantiates, and ``resolve_scorer`` accepts a ``chain:`` spec wherever a
scorer name is accepted — including the search, the refinement, and the
residual passes.

### Ceilings: a term can be a constraint

A weight says how much a term counts; a ceiling says how much is too much.
A term may carry an optional cap after `@`:

```bash
apostate --model org/model --scorer "chain:refusal*0.7@0.05+relative*0.3"
```

The cap is read against the term's *raw* score, not its weighted one. A
candidate whose refusal exceeds `0.05` pays a fixed penalty per unit of
excess (`1000` per unit), so it cannot win while any compliant candidate
exists, but it is still measured and still appears in the trace with its
number. The cap is a soft wall, not a filter: two violating candidates rank
by how badly they violate.

`ChainScorer.explain(ctx)` returns the rows behind the number -
`refusal.raw`, `refusal.weighted`, `refusal.cap`, `refusal.excess`, plus
`score` - so a report can say why the winner won. `violations(ctx)` returns
only the capped terms the candidate exceeds, mapped to the excess; an empty
map is the question a warning-free winner answers.

`parse_chain_terms(spec)` returns the typed `ChainTerm` rows
(`name`, `weight`, `cap`); `parse_chain(spec)` keeps returning plain
`(name, weight)` pairs for callers that do not need the ceilings. The
report records `terms`, `parts`, and the `capped` list, so a run whose
winner was chosen under a cap is reproducible from its own record.

## What the scorer does not change

The scorer ranks candidates; it does not decide the search space, the layer
range, the budget, or the final projection. Selection from the trace still
uses `search.selection` (`loss`/`refusal`/`pareto`) over recorded composite
losses — which are now the scorer's values. The run report records the scorer's
name and description, and `plan()` reports the configured name and plugins, so
a run is reproducible from its own record.

## Reporting

The run report gains:

```json
"scorer": {"name": "policy", "description": "the configured objective policy ...", "baseline": 0.42}
```

`baseline` is the unedited model's value under the selected scorer when no
baseline is available to the engine (for example, a resumed run that scores
outside a search), or its policy objective otherwise. A `relative` run shows
the absolute reference it subtracted.

The plugin list lives in the settings fingerprint, so changing a plugin path
changes the fingerprint and a resumed run refuses to mix measures. A chain's
spec is part of `search.scorer`, so switching a weight also changes the
fingerprint — a resumed run cannot silently finish under a different ranking.
