# Binding an edit to its journal

A journal recorded edits in 5.3.4. 5.3.5 binds them: the edit names its entry,
the report names the journal, and a journal can be checked against the archive
it claims to have written.

## Bind

```python
from apostate.journal import BasisJournal, bind
from apostate.subspace import subspace_digest_of, truncate_subspace

before = load_subspace("basis.npz")
after = truncate_subspace(before, 2)

journal = BasisJournal(model_id="org/model")
entry = bind(journal, "truncate", before=before, after=after, parameters={"rank": 2})
```

``bind`` computes both digests from the bases themselves. The caller states what
it did; the journal states what it cost, in content. A hand-written digest is a
claim; a computed one is a check.

## Verify

```bash
apostate --basis-verify run/ run/after.npz
```

```text
journal matches 1 edit(s)
```

```python
from apostate.journal import verify
from apostate.subspace import subspace_digest_of

result = verify(journal, subspace_digest_of(after))
assert result["ok"], result
```

A mismatch names both digests:

```text
journal mismatch expected 7ab4e0d1c3f2a9b8… got 9f2c1b7a41d0e8c3…
```

## Save binds

```python
from apostate.subspace import save_subspace

save_subspace(after, "run/after.npz", journal=journal, operation="truncate")
```

The save writes the archive and records the entry in one call, so the file and
its history cannot drift apart.

## The pipeline records

```yaml
output:
  basis_journal: true
```

```bash
apostate --model Qwen/Qwen2.5-7B-Instruct --schedule schedule.json
```

```text
applied a per-layer schedule to 2 layer(s)
bound the basis edit to a journal entry
```

The journal is written to ``apostate/basis_journal.json`` beside the metadata.

## The report names both

Every report carries two blocks:

```json
{
  "subspace": {"effective_components": 3, "stability_mean": 0.82},
  "basis": {
    "entries": 1,
    "operation": "schedule",
    "before": "9f2c1b7a41d0e8c3…",
    "after": "7ab4e0d1c3f2a9b8…"
  }
}
```

``subspace`` names the basis by content; ``basis`` names it by history. A reader
checks one against the other: the content digest is the state, the journal is the
sequence, and ``--basis-verify`` is the check that they agree.

A run that recorded no edit has ``"basis": null``. The report does not invent a
history it does not have.

## The order

1. ``load_subspace`` — verifies the archive digest.
2. ``snapshot_subspace`` — keeps the pre-edit basis.
3. edit — ``merge_subspaces`` / ``truncate_subspace`` / ``apply_schedule``.
4. ``subspace_diff`` — confirm the edit did what was intended.
5. ``bind`` (or ``save_subspace`` with a journal) — record the entry.
6. ``save_subspace`` — writes a fresh digest; refuses a malformed basis.
7. ``--basis-verify`` — check the journal against the archive.

Step 7 closes the loop: an edit without a matching journal is a claim, and the
check is what turns it into a record.