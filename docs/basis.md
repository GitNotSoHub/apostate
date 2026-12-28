# The basis

The refusal subspace is a basis per layer: component 0 is the primary refusal
direction, the rest are the directions in which refusal behaviour varies across
prompts. 5.3.1 makes the basis controllable from outside the run.

## External direction

```bash
apostate --model Qwen/Qwen2.5-7B-Instruct --direction direction.npz
```

```yaml
extraction:
  direction_path: direction.npz
```

The file is an `.npz` with a `direction` (or `vector` / `directions`) array, or
a JSON list of floats. It is normalised and its width is checked against the
model; a mismatch or a zero vector is rejected by name.

When supplied, the external vector becomes **component 0 at every layer**, and
the contrastive mean difference becomes component 1. The residual PCs fill the
remaining slots. Both are re-orthogonalised against the benign direction, so the
basis stays valid.

Use it to inject a direction found on another model, or one built by hand.

## Schedule

A schedule scales each layer's weights independently:

```json
{"12": 1.2, "13": 0.8}
```

```bash
apostate --model Qwen/Qwen2.5-7B-Instruct --schedule schedule.json
```

A layer outside the model, or a negative coefficient, is rejected:

```text
ValueError: schedule layer 9 is outside the model (0-31)
```

Directions are untouched — a schedule is a pure re-weighting.

## The plan shows the basis

`--dry-run` and `--check` print the objective, the capability weight, the
schedule and the direction path, so the effective basis is visible before a
model is loaded:

```text
objective        constrained
capability_weight 0.5
schedule         {12: 1.2}
direction_path   direction.npz
```

## The report names the basis

Every report embeds a `subspace` block: per-layer carrying, stability and norms,
plus the aggregate effective rank. A reader sees the basis the projection used
without opening the archive.

## Inspect an archive

```bash
apostate --subspace-info refusal_subspace.npz
```

```json
{
  "n_layers": 33,
  "effective_components": 3,
  "stability_mean": 0.82,
  "per_layer": [{"layer": 0, "carrying": 3, "stability": 0.61}]
}
```

`carrying` is how many components actually hold weight at that layer.