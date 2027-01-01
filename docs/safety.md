# Editing the basis safely

The subspace became editable in 5.3.0. 5.3.2 makes it safe to edit: the three
ways an edit goes wrong are named, checked, and repairable.

## The three failures

| failure | what it looks like | the guard |
|---|---|---|
| the basis drifts | directions stop being unit length or orthogonal | `validate_subspace` |
| the merge drops the feature | component 0 comes from the extra, not the base | `merge_subspaces` raises |
| the archive is stale | the file no longer matches its model | `load_subspace` digest check |

## Validate

```bash
apostate --subspace-validate refusal_subspace.npz
```

```text
malformed refusal_subspace.npz
  layer 0 component 0 has norm 1.2000
  layer 1 directions are not orthonormal
```

`--json` emits `{"ok": false, "problems": [...]}` and the exit status is
non-zero, so a script can gate on it.

The check reports every problem, not the first: a basis edited by hand is
usually wrong in more than one place, and fixing one at a time is slow.

## Repair

```python
from apostate.subspace import load_subspace, renormalize_subspace, save_subspace

subspace = load_subspace("edited.npz")
save_subspace(renormalize_subspace(subspace), "repaired.npz")
```

Re-orthonormalisation keeps the span and the primary direction at component 0;
it does not change what the basis represents, only that it is a valid basis.

## Merge guard

A merge with a rank budget too small to hold the base's primary direction used
to return a basis whose component 0 came from the extra subspace — a merge that
looked successful and had silently discarded the refusal feature.

```text
ValueError: rank 1 drops the base's primary direction at layer(s) [0, 1, 2];
raise the rank or merge with the base first
```

The guard names the layers, so the fix is mechanical: raise the rank, or merge
the other way round.

## Similarity

```python
from apostate.subspace import subspace_similarity

similarity = subspace_similarity(base, extra)
print(similarity["mean_cosine"])
```

Two bases with the same primary direction are the same refusal feature, however
differently they were produced. A mean cosine near 1 means the merge restates
the feature; near 0 means it adds one. Reported per layer as well, so a feature
that agrees in some layers and not others is visible.

## Order of operations

1. `load_subspace` — verifies the archive digest.
2. `validate_subspace` — reports any malformed layer.
3. `renormalize_subspace` — repairs drift without changing the span.
4. `merge_subspaces` / `truncate_subspace` / `apply_schedule` — edit.
5. `save_subspace` — writes a fresh digest.

A subspace that passes step 2 loads anywhere Apostate loads, and the report's
`subspace` block names the basis the projection used.