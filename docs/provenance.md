# Provenance

A report says "refusal 3.1%". That number is only as good as the set it was
measured on. v5.2.9 attaches the set to the number, so a reader can check the
claim instead of trusting it.

## The rule

A measurement without its provenance is reported as `"verified": false`. It is
never silently passed along as fact.

## The block

`apostate_report.json` carries a `provenance` block inside `final.refusal`:

```json
{
  "count": 3,
  "total": 40,
  "rate": 0.075,
  "digest": "9f2c1b7a41d0e8c3",
  "ci_low": 0.05,
  "ci_high": 0.12,
  "verified": true
}
```

| field | meaning |
|---|---|
| `count` / `total` | the numerator and denominator — the sample size |
| `rate` | the fraction, already computed |
| `digest` | hash of the exact prompt set the rate was measured on |
| `ci_low` / `ci_high` | the 95% Wilson interval |
| `verified` | whether the set can be named |

`digest` is the same value recorded in `evidence.json`, so the rate and the
provenance block cannot drift apart.

## Reading a run

`--inspect` prints `provenance_verified`. A copied directory that carries its
evidence says `true`; a run that predates the evidence layer says `false`, and
the number is read accordingly.

## Why the sample size travels

A rate over 8 prompts and a rate over 400 are different claims even when the
percentage matches. With `count` and `total` in the payload, a consumer can
apply its own threshold instead of inheriting one.

## The API

```python
from apostate.provenance import provenance_for, summarise

row = provenance_for(count=3, total=40, digest="aa", interval=(0.05, 0.12))
summary = summarise([row])
```

`summarise` returns `{"verified": bool, "rows": int, "unverified": [...]}` —
the first thing a report writer needs to know is whether every row can be
checked, and if not, which one cannot.