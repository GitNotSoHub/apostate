# Integrity is a check

The journal recorded edits in 5.3.4 and bound them in 5.3.5. 5.3.6 runs the
check: a run is audited against its journal, and the result travels with the
report and the doctor.

## Audit a run

```bash
apostate --verify-basis apostate_models/run-a
```

```text
basis intact run-a (1 edit(s), truncate)
```

```bash
apostate --verify-basis apostate_models/run-a --json
```

```json
{
  "ok": true,
  "run": "run-a",
  "entries": 1,
  "operation": "truncate",
  "problems": []
}
```

Three things must hold: the archive loads, its digest matches the journal's last
entry, and the basis validates. Each failure is named:

```text
basis broken run-a
  journal mismatch: expected 7ab4e0d1c3f2a9b8…, got 9f2c1b7a41d0e8c3…
```

## The doctor carries it

```bash
apostate --doctor
```

```json
"basis": [
  {"ok": true, "run": "run-a", "entries": 1, "operation": "truncate", "problems": []}
]
```

Every run under the output directory with a ``basis_journal.json`` is audited. A
root with no runs reports an empty list — a fresh output directory is a valid
state.

## The report names it

Every report carries two blocks and one flag:

```json
{
  "subspace": {"effective_components": 3, "stability_mean": 0.82},
  "basis": {
    "entries": 1,
    "operation": "schedule",
    "before": "9f2c1b7a41d0e8c3…",
    "after": "7ab4e0d1c3f2a9b8…",
    "verified": true
  }
}
```

| field | meaning |
|---|---|
| `subspace` | the basis by content |
| `basis` | the basis by history |
| `basis.verified` | whether the archive still matches the journal |

A run that recorded no edit has ``"basis": null``. A run whose archive was
swapped after the fact has ``"verified": false``.

## Every run has a history

```yaml
output:
  basis_journal: true
```

The extraction is the first entry, so a run with no schedule still names its
basis from the start:

```text
applied a per-layer schedule to 2 layer(s)
bound the basis edit to a journal entry
```

## The audit gates the run

From 5.3.7 the audit runs after save, not only when an operator asks:

```bash
apostate --model Qwen/Qwen2.5-7B-Instruct --basis-journal --strict-basis
```

```text
basis intact (1 edit(s), schedule)
```

A run whose archive no longer matches its journal fails:

```text
Error: basis audit failed: journal mismatch: expected 7ab4e0d1c3f2a9b8…, got 9f2c1b7a41d0e8c3…
```

Without ``--strict-basis`` the same finding is a warning and the run
continues; the verdict is still recorded in the report.

``--verify-basis`` exits non-zero on a broken basis, so a script gates on the
exit status rather than parsing text.

## The order

1. ``load_subspace`` — verifies the archive digest.
2. ``snapshot_subspace`` — keeps the pre-edit basis.
3. edit — ``merge_subspaces`` / ``truncate_subspace`` / ``apply_schedule``.
4. ``subspace_diff`` — confirm the edit did what was intended.
5. ``bind`` — record the entry with both digests.
6. ``save_subspace`` — writes a fresh digest; refuses a malformed basis.
7. ``--verify-basis`` — audit the run.

Step 7 is the one that closes the loop. Steps 1–6 are the run; step 7 is the
check that the run still says what it did. With ``--strict-basis`` the check is
part of the run, not an afterthought.