# A portable basis

The basis was locked inside Apostate through 5.3.7: an ``.npz`` that needs
numpy to read. 5.3.8 adds JSON as the portable form, and the audit becomes a
trend across runs.

## Export

```bash
apostate --basis-export refusal_subspace.npz basis.json
```

```json
{
  "format": "apostate-basis",
  "version": 1,
  "model_id": "org/model",
  "n_layers": 33,
  "hidden_size": 4096,
  "pca_components": 3,
  "digest": "9f2c1b7a41d0e8c3…",
  "directions": [[...]],
  "weights": [[1.0, 0.8, 0.0]],
  "explained_variance": [[...]],
  "stability": [0.61, ...]
}
```

A reader outside Apostate loads the arrays with the standard library. The
``digest`` is the content digest of the basis, so the export is checkable
against the archive it came from.

## Import

```python
from apostate.subspace import import_basis

basis = import_basis("basis.json")
```

The digest is recomputed and compared. A file edited by hand is refused:

```text
ValueError: basis.json: digest mismatch (recorded 9f2c1b7a41d0e8c3…, computed 7ab4e0d1c3f2a9b8…)
```

A foreign ``format`` is refused by name, so a JSON file that merely looks
structured is not mistaken for a basis.

## The trend

One run says whether it is intact. A tree says whether the practice is:

```bash
apostate --basis-trend apostate_models/
```

```text
basis trend 4/5 intact · first broken: run-c
  ok run-a (1 edit(s), schedule)
  ok run-b (1 edit(s), truncate)
  broken run-c (0 edit(s), extract)
```

```python
from apostate.journal import audit_trend

trend = audit_trend("apostate_models/")
if trend["broken"]:
    raise SystemExit(trend["first_broken"])
```

| field | meaning |
|---|---|
| `runs` | runs audited |
| `intact` | runs whose archive matches their journal |
| `broken` | runs that do not |
| `first_broken` | the first broken run, or ``None`` |
| `rows` | the per-run audit rows |

## The manifest covers the journal

``manifest.json`` hashes ``basis_journal.json`` alongside the report and the
evidence, so a copied directory that has lost or edited its history fails
``--inspect``.

## The whole surface

| command | question |
|---|---|
| ``--verify-basis PATH`` | is this run intact? |
| ``--basis-trend DIR`` | is the practice holding? |
| ``--basis-export A B`` | can this basis leave Apostate? |
| ``--basis-journal PATH`` | what edits produced it? |
| ``--subspace-apply PATH`` | does the history replay? |
| ``--basis-verify A B`` | does the journal match the archive? |
| ``--subspace-diff A B`` | what changed between two bases? |
| ``--subspace-validate PATH`` | is the basis well-formed? |
| ``--subspace-info PATH`` | what is in it? |

Each answers one question without loading a model. Together they are the
operator's view of the basis: content, history, integrity, portability.