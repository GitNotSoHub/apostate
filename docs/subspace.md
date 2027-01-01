# The subspace

The refusal subspace is the object Apostate projects away: produced by
extraction, consumed by the projection, and editable on its own. A normal run
saves it at `<output.output_dir>/refusal_subspace.npz` (`apostate_models/refusal_subspace.npz`
by default), beside the model directories.

## Reuse it for steering

The same archive is the input to a reversible steering field:

```bash
apostate steer --model Qwen/Qwen2.5-7B-Instruct \
  --subspace apostate_models/refusal_subspace.npz \
  --prompt "Hello"
```

See [Steering fields](steering.md) for the field construction and hook API.

## Inspect

```python
from apostate.subspace import load_subspace, summarise_subspace

summary = summarise_subspace(load_subspace("apostate_models/refusal_subspace.npz"))
print(summary["n_layers"], summary["stability_mean"])
```

```json
{
  "model_id": "org/model",
  "n_layers": 33,
  "hidden_size": 4096,
  "pca_components": 3,
  "effective_components": 3,
  "stability_mean": 0.82,
  "per_layer": [
    {"layer": 0, "components": 3, "carrying": 3, "stability": 0.61, "mean_direction_norm": 1.0}
  ]
}
```

`carrying` is how many components actually hold weight at that layer; a layer
with `carrying: 1` contributes only its primary direction.

## Merge

```python
from apostate.subspace import load_subspace, merge_subspaces, save_subspace

base = load_subspace("a.npz")
extra = load_subspace("b.npz")
merged = merge_subspaces(base, extra, rank=4)
save_subspace(merged, "merged.npz")
```

The base's directions come first, so the merge preserves the base's primary
refusal direction and appends only what the extra adds. The combined basis is
re-orthogonalised per layer, and the tail is dropped when it exceeds `rank`.

A merge is not a union of models: it is a union of *directions*, expressed in
one width. Merging across widths is rejected rather than padded.

## Truncate

```python
from apostate.subspace import truncate_subspace

trimmed = truncate_subspace(subspace, rank=2)
```

The primary direction is always kept. Truncation changes the basis, not the
archive format, so the result loads anywhere Apostate loads.

## Schedule

A schedule scales each layer's component weights independently:

```json
{"12": 1.2, "13": 0.8}
```

```yaml
# config.yaml
ablation:
  schedule_path: schedule.json
```

```bash
apostate run --model Qwen/Qwen2.5-7B-Instruct --config config.yaml
```

```python
from apostate.subspace import apply_schedule

scheduled = apply_schedule(subspace, {12: 1.2, 13: 0.8})
```

Directions are untouched — a schedule is a pure re-weighting of an existing
basis. A layer absent from the map keeps its searched coefficient.

## External direction

`extraction.direction_path` loads a refusal direction from outside the run — an
`.npz` with a `direction` array, or a JSON list of floats — and adds it to each
layer's basis before the residual PCs. Use it to inject a direction found on
another model, or one built by hand.

## The report

Every report carries a `subspace` block with the full summary, so a reader sees
the basis the projection used without opening the archive.