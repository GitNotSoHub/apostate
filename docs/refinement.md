# Refining coefficients — a measured schedule after the search

Two reference tools answer the same observation from opposite directions:

- **Heretic** searches a per-layer ablation weight kernel with a TPE optimizer.
  Layers that do not need editing receive a small coefficient instead of full
  strength, and the optimizer finds that kernel by evaluating many candidates.
- **OBLITERATUS** optimizes a parametric kernel (a bell curve over depth)
  during its kernel-optimization stage, so the edit is strongest where the
  refusal signal lives and tapers toward the ends.

Both answers share a premise: **one global coefficient is never exactly right.**
A single ``λ`` applies the same strength to every kept layer, and the layer at
the top of the stack rarely wants the same treatment as the layer in the
middle.

Apostate has no optimizer dependency and a determinism contract, so 5.4.2
adapts the idea as **coordinate descent over depth bands** rather than a search
over continuous kernels:

1. The kept layers (after [winnowing](winnowing.md)) are split into a small
   number of contiguous depth bands.
2. Each band's multiplier is swept over a fixed grid while every other band
   stays at its current value.
3. A multiplier is kept only when it improves the search objective by more
   than ``refine_tolerance``.
4. The number of model evaluations is a hard budget, not a wall-clock guess.

The result is a per-layer schedule that folds into the basis as a pure
re-weighting: directions are untouched, only the weight each row is projected
with moves.

## Why bands, not per-layer free variables

Heretic pays for per-layer freedom with an optimizer and many iterations.
Apostate already budgets evaluation honestly, and a full per-layer sweep would
cost one evaluation per layer per grid point — unaffordable on a 32B model.
Bands collapse the parameter count to ``refine_bands`` while keeping the
property that matters: the early, middle, and late depth ranges can pull in
different directions.

The band plan is a balanced contiguous split of the sorted layer list, so the
schedule is stable under an unsorted input and reproducible from the report.

## Mechanics

```python
from apostate.refine import band_layers, refine_schedule

bands = band_layers(range(8, 32), bands=4)   # early / mid / late / final

result = refine_schedule(
    range(8, 32),
    evaluate=lambda trial: score(model_after(trial)),
    baseline_score=score_of_the_winning_search_candidate,
    bands=4,
    grid=(0.5, 0.75, 1.25, 1.5),
    budget=8,
    tolerance=0.01,
)

result.schedule     # {layer: multiplier}, layers at 1.0 omitted
result.improved     # did any band beat the baseline by more than tolerance?
result.evaluations  # never exceeds budget
```

The grid is sorted before use, ``1.0`` is skipped (it is the baseline), and the
strict improvement rule means a tie never changes the schedule. Same inputs,
same scorer, same schedule — every run.

Schedules use **model block indices**. ``apply_schedule`` consumes basis rows,
which are block indices plus one; the pipeline translates at the boundary, and
a journal replays through the same translation.

## In the pipeline

Enable it with ``search.refine`` or ``--refine``. Refinement runs after the
search has settled ``λ``, the layer range, and the MLP scale, and before the
final projection:

```bash
apostate run --model Qwen/Qwen3-8B --refine --refine-budget 12 --refine-bands 4
```

Each evaluation restores the weight snapshot, applies the trial schedule, and
scores the model with the same objective the search used — so a refined
schedule is never judged by a different measure than the winner it refines.
The final projection still restores the snapshot first, so refinement trials
never leak into the shipped weights.

When a refinement wins, the run writes:

- ``apostate/refine.json`` — the schedule, the bands, every trial, and the
  score movement;
- a ``refine`` block in the run report;
- a ``refine`` journal entry when the basis journal is enabled, so
  ``apostate basis replay`` reproduces the refined digest from the extracted
  basis.

Both ``refine.json`` and the report block are covered by the manifest digest
set.

## Cost model

The budget counts model evaluations, not trials: unlike the search's adaptive
allocator, refinement has no early stop beyond the budget. With ``bands=4`` and
a four-value grid, one full pass is 16 evaluations; the default budget of 8
covers two bands. Raise ``refine_budget`` deliberately — each evaluation is a
full refusal/perplexity pass, and that number is the whole price of the phase.

A model with fewer than two live layers in the search range skips refinement
with a log line instead of failing; there is nothing to trade between bands.

## Relationship to winnowing

[Winnowing](winnowing.md) removes layers that cannot be ablated safely.
Refinement tunes the strength of the layers that remain. They compose in that
order: measure, then prune, then refine — each step records its own artifact
(``winnow.json``, then ``refine.json``) and its own journal operation, so the
final basis has a full, replayable provenance chain.
