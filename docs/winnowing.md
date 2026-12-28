# Measuring before cutting — layer winnowing

Two reference tools solve the same problem from opposite ends:

- **Heretic** searches per-layer ablation coefficients with a TPE optimizer, so
  layers that do not need editing receive a small coefficient instead of full
  strength.
- **OBLITERATUS** runs analysis *before* surgery ("analysis-informed pipeline")
  and selects layers by measured separability — the COSMIC layer-selection
  idea: where harmful and harmless representations point in nearly the same
  direction, there is nothing to ablate.

Apostate has no optimizer dependency and values determinism, so 5.4.1 adopts
the second route: **measure first, then ablate only where the contrast is
real.** The measurement is one pass over residuals the extractor already
holds, so winnowing costs no model load and no GPU time beyond extraction.

## What is measured

For each layer, from the same contrastive residuals the extraction uses:

| field | definition | reading |
|---|---|---|
| `separability` | `1 − cos(mean_benign, mean_harmful)` | 0 means the means point the same way; higher means the layer separates by direction |
| `separation` | `‖Δmean‖ / (‖benign‖ + ‖harmful‖)` | how much of the layer's activation mass the contrast accounts for |
| `signal` | `‖Δmean‖` | absolute contrast strength, breaks ties |
| `stability` | bootstrap agreement of the primary direction | copied from extraction when measured |

A layer whose means are nearly parallel cannot be ablated safely — projecting
it removes general capability for no refusal benefit. Winnowing skips it.

## The plan

```bash
apostate --model org/model --winnow --winnow-threshold 0.05
```

| flag | meaning |
|---|---|
| `--winnow` | enable measurement-guided layer selection |
| `--winnow-threshold` | separability floor to stay in the ablation set (default `0.0`) |
| `--winnow-min-layers` | floor the kept set with the best remaining layers (default `1`) |
| `--winnow-max-layers` | cap the kept set (default: no cap) |

Config form:

```yaml
ablation:
  winnow: true
  winnow_threshold: 0.05
  winnow_min_layers: 4
  winnow_max_layers: 24
```

### Choosing by coverage

A floor asks "is this layer separable at all?". `coverage` asks the better
question on a model whose separability scale is not comparable to the last
one: **what is the smallest set of layers that carries 90% of the contrast?**

```bash
apostate --model org/model --winnow --winnow-policy coverage --winnow-coverage 0.9
```

| flag | meaning |
|---|---|
| `--winnow-policy` | `threshold` (default) or `coverage` |
| `--winnow-coverage` | target separability mass for the kept set, in `(0, 1]` (default `0.9`) |

```yaml
ablation:
  winnow: true
  winnow_policy: coverage
  winnow_coverage: 0.9
```

Layers are ranked by the same `(separability, separation, signal, index)` key;
the selector walks down it, adding mass, and stops at the first set whose sum
reaches the target. `min_layers` and `max_layers` still apply. When no layer
separates the classes at all, the plan falls back to the floor set rather than
silently editing nothing.

The decision is deterministic: layers are ranked by
`(separability, separation, signal, index)`, the floor and cap are applied, and
`kept` / `pruned` come back sorted ascending.

## What the run leaves behind

- `apostate/winnow.json` — the full measurement table and the decision.
- The run report's `winnow` block — threshold, kept, pruned, kept ratio.
- `plan()` reports the four settings, so a dry run answers "will this run
  winnow?" before a model loads.
- When the basis journal is enabled, the edit is bound as a `winnow` entry
  with the plan as its parameters, so the history reads
  `extract → winnow` and replays to the saved digest.

Pruned layers keep their directions in the basis — the archive stays complete
and auditable — but their weight rows are zero. The projection already skips
zero-weight layers, so a pruned layer costs no compute and receives no edit.

## Reading the result

`kept_ratio` near 1.0 means the model's refusal contrast is spread across
depth; winnowing changed little. A low ratio is the signal that the ablation
was about to spend most of its damage on layers that never carried refusal.
Compare `grade` before and after enabling winnowing on the same model: the
expected effect is equal or lower refusal with less capability damage.

## Verifying

```python
from apostate.winnow import apply_winnow, verify_winnow, winnow_plan

problems = verify_winnow(saved_subspace, plan)
```

`verify_winnow` checks that every pruned layer carries zero weight, every kept
layer carries weight, and the sets do not overlap. The journal replay path
(`--subspace-apply`) understands the `winnow` operation, so a basis plus its
journal rebuilds the saved state without a model.
