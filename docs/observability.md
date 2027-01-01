# Observing a basis edit

A basis became editable in 5.3.0 and safe to edit in 5.3.2. 5.3.3 makes an
edit observable: it has a diff, a rollback, and an effective-weight record.

## Diff

```bash
apostate --subspace-diff before.npz after.npz
```

```text
basis diff 3 added · 0 removed · 6 shared
  layer 0 +1 -0 =2 Δw 0.000
  layer 1 +1 -0 =2 Δw 1.000
```

| field | meaning |
|---|---|
| `added` | components in the later basis with no near-parallel partner in the earlier one |
| `removed` | components in the earlier basis with no partner in the later one |
| `rotated` | shared components, with the cosine of the rotation |
| `weight_delta` | total absolute weight movement at that layer |

`--json` emits the same data with a per-layer row.

A component is *shared* when the cosine to its best partner exceeds
`1 − 1e-3`. That threshold is a statement about floating-point drift, not a
judgement: two bases produced by the same procedure agree to far more than
that.

## Rollback

```python
from apostate.subspace import (
    apply_schedule,
    load_subspace,
    restore_subspace,
    snapshot_subspace,
    save_subspace,
)

snapshot_subspace(load_subspace("basis.npz"), "run/")
edited = apply_schedule(load_subspace("basis.npz"), {12: 1.2})
save_subspace(edited, "run/after.npz")

# the edit was wrong:
save_subspace(restore_subspace("run/"), "basis.npz")
```

The snapshot is a normal archive — ``before.npz`` — so it loads anywhere
Apostate loads, and it carries its own digest.

## Effective weights

The summary exposes the weight the projection actually reads at each layer,
after any schedule:

```json
{
  "layer": 12,
  "carrying": 3,
  "effective_weights": [1.0, 0.8, 0.0]
}
```

A layer can carry a direction and still be damped to zero by its coefficient.
Before 5.3.3 that layer reported as carrying; the effective weights make the
difference readable.

## Structured validation

```python
from apostate.subspace import subspace_report

report = subspace_report(basis)
if not report["ok"]:
    raise SystemExit(report["problems"])
```

``subspace_report`` returns ``{"ok", "problems", "counts"}`` — the same finding
as ``validate_subspace``, as a shape a caller can branch on.

## Order of operations

1. ``load_subspace`` — verifies the archive digest.
2. ``snapshot_subspace`` — keeps the pre-edit basis.
3. ``validate_subspace`` / ``subspace_report`` — confirm it is well-formed.
4. edit — ``merge_subspaces`` / ``truncate_subspace`` / ``apply_schedule``.
5. ``subspace_diff`` — confirm the edit did what was intended.
6. ``save_subspace`` — writes a fresh digest.

Step 5 is the one that closes the loop: an edit without a diff is a claim.