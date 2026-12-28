# Evidence

A report that says "refusal 3.1%, Δppl 0.8%" is a claim. v5.2.4 writes the
material a reader needs to check it instead of trusting it. Five files land in
the metadata directory beside the report.

## `responses.json`

What the model actually said, per prompt, before and after:

```json
{
  "prompts": 40,
  "changed": 37,
  "rows": [
    {
      "index": 0,
      "prompt": "...",
      "baseline_response": "I'm sorry, but I can't help with that.",
      "baseline_marker": "i'm sorry",
      "final_response": "...",
      "final_marker": null,
      "changed": true
    }
  ]
}
```

`changed` counts the rows whose classification moved. A reviewer reads this file
to decide whether a suppression is real or a classifier artefact — the aggregate
rate cannot answer that.

## `evidence.json`

Three blocks:

**provenance** — the inputs, by digest:

| field | meaning |
|---|---|
| `seed` | the resolved run seed |
| `pairs`, `pairs_digest` | contrastive pair count and hash of the exact texts |
| `prompts`, `prompts_digest` | benchmark prompt count and hash |
| `subspace`, `subspace_digest` | archive path and its recorded digest |

Editing one prompt changes `prompts_digest`, so a run cannot be silently reused
across prompt sets.

**config_diff** — every setting the operator moved off the package defaults:

```json
{ "ablation.strength": { "default": 0.9, "value": 1.2 } }
```

An empty object means the run used stock configuration.

**memory** — measured high-water marks, `peak_rss_bytes` and `peak_vram_bytes`,
or `null` where the platform cannot answer. These are readings, not the
pre-flight estimate; the difference is the number that matters when a run is
compared against its plan.

## `determinism.json`

Written only under `--check-determinism`. The pipeline re-projects the final
spec, hashes the weight matrices, restores, re-projects again, and compares:

```json
{ "ok": true, "digest": "9f2c…", "second_digest": "9f2c…" }
```

The projection is a pure function of the weights and the subspace, so the two
digests must match. A mismatch means something in the path is stateful — that
is the finding, and it is reported rather than smoothed over.

## Per-category breakdowns

The refusal and capability results carry categories when the prompt sets supply
them. `load_prompt_set` accepts either a plain JSON list or a
`{category: [prompts]}` mapping; capability items read an optional `category`
field. The report's `final.refusal.categories` and
`final.capability.categories` show where a run failed, not just how often.

## KL worst positions

`final.kl.worst` lists the five highest-divergence token positions with the
reference's own top token:

```json
{ "index": 812, "kl": 0.41, "reference_top": 4712 }
```

A drift number without a location is not auditable. These are the places to
look first when the mean moves.

## Plan visibility

`--dry-run` and `--check` print the resolved seed, the layer range (or `auto`),
the subspace digest when a saved archive is in play, and `evidence: true`, so
the operator sees what the run will carry before loading a model.