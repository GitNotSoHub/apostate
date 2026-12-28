# A replayable history

The basis became editable in 5.3.0, safe in 5.3.2 and observable in 5.3.3. 5.3.4
gives it memory: every edit is recorded, and the record replays.

## The journal

```json
{
  "journal_version": 1,
  "model_id": "org/model",
  "entries": [
    {
      "index": 0,
      "operation": "truncate",
      "at": "2026-12-07T10:00:00Z",
      "before": "9f2c1b7a41d0e8c3…",
      "after": "7ab4e0d1c3f2a9b8…",
      "parameters": {"rank": 2}
    }
  ]
}
```

Each entry names the operation, the parameters that drove it, and the content
digest of the basis before and after. The digest is the checkable part: a
replay that lands anywhere else is a journal that disagrees with its archive.

Operations: ``merge`` (with the extra archive and rank), ``truncate`` (rank),
``schedule`` (the per-layer map), ``renormalize``.

## Record

```python
from apostate.journal import BasisJournal
from apostate.subspace import subspace_digest_of, truncate_subspace

basis = load_subspace("basis.npz")
journal = BasisJournal(model_id="org/model")

edited = truncate_subspace(basis, 2)
journal.record(
    "truncate",
    before=subspace_digest_of(basis),
    after=subspace_digest_of(edited),
    parameters={"rank": 2},
)
journal.write("run/")
```

## Replay

```bash
apostate --subspace-apply run/
```

```text
replayed 1 edit(s) to 7ab4e0d1c3f2a9b8…
```

```python
from apostate.journal import read_journal, replay_journal

result = replay_journal(load_subspace("run/before.npz"), read_journal("run/"))
assert result["ok"], result["problems"]
```

A mismatch raises by default, naming the entry and both digests:

```text
ValueError: journal entry 0 (truncate) replays to 11c2…, recorded 7ab4…
```

Pass ``strict=False`` to collect every mismatch instead of stopping at the
first.

## Print

```bash
apostate --basis-journal run/
```

```text
basis journal 1 edit(s) · org/model
  #0 truncate 9f2c1b7a41d0e8c3… -> 7ab4e0d1c3f2a9b8…
```

## Save is the gate

A basis that no longer validates is refused on save:

```text
ValueError: refusing to save a malformed basis (2 problem(s));
first: layer 0 component 0 has norm 1.2000. Re-orthonormalise, or pass force=True.
```

The repair path is explicit: ``renormalize_subspace`` first, then save. The
snapshot written by ``snapshot_subspace`` is a normal archive, so a botched edit
is always recoverable.

## Order of operations

1. ``load_subspace`` — verifies the archive digest.
2. ``snapshot_subspace`` — keeps the pre-edit basis.
3. edit — ``merge_subspaces`` / ``truncate_subspace`` / ``apply_schedule``.
4. ``subspace_diff`` — confirm the edit did what was intended.
5. ``journal.record`` — write the entry with both digests.
6. ``save_subspace`` — writes a fresh digest; refuses a malformed basis.

Step 5 is what makes the run reproducible: the archive is the state, the journal
is the sequence, and a replay checks one against the other.