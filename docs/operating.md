# Operating on runs

Ablation produces a directory. v5.2.5 treats that directory as something to
act on: compare it, reproduce it, and check a configuration before a model is
loaded.

## Compare two runs

```bash
apostate --diff apostate_models/run-a apostate_models/run-b
```

The comparison prints four blocks:

| block | what it answers |
|---|---|
| metrics | refusal rate, Δppl and KL divergence for both runs, with `b − a` |
| settings that moved | every config key whose value differs, taken from each run's `evidence.json` |
| flipped prompts | the prompts whose classification changed between the two runs |
| schema warning | printed when the two reports were written under different `schema` versions |

`--json` emits the same data for a script. A run that predates the evidence
layer still compares; the absent blocks read `null` rather than being invented.

The comparison is deliberately narrow. It does not decide which run is "better"
— it puts the numbers and the differences in one place so the operator can.

## Reproduce a run

```bash
apostate --from-report apostate_models/run-a/apostate/apostate_config.yaml
```

The saved YAML is the *resolved* configuration: defaults, environment, file and
flags already merged. Re-running it reproduces the run exactly, including the
seed, the layer range and the component balance. Nothing is re-derived.

## Validate a configuration

```bash
apostate --check-config my.yaml
apostate --check-config my.yaml --json
```

The check loads the file through the same validated path a run uses, then
compares its keys against the current schema. An unknown key is reported by
name:

```text
valid my.yaml
model org/model · seed 0
unknown keys model.nope
```

A typo that would otherwise be silently ignored becomes a named finding, and
the exit status is non-zero.

## Verify a saved model its own way

```bash
apostate --verify-only --model apostate_models/run-a
```

When `--verify-limit` is not given, the run's own `apostate_config.yaml` supplies
the verification prompt count and prompt set. A model is verified the way it was
produced, not against today's defaults.

## Read the evidence on the card

Every generated model card ends with an `## Evidence` section when the run
carries digests:

| artefact | digest / value |
| --- | --- |
| contrastive pairs | `9f2c1b7a…` |
| benchmark prompts | `41d0e8c3…` |
| refusal subspace | `7ab4e0d1…` |
| determinism check | `True` |

Below it, `responses.json` and `evidence.json` are named so a reader knows
where the per-prompt text and the config diff live.

## Worst layers

`apostate_report.json` carries `worst_layers`: the five layers with the largest
mean `|ΔW|/|W|`. A run that damaged layer 21 more than its neighbours says so
as data, not as a bar chart.

## Determinism travels with the run

Under `--check-determinism` the outcome is written both to `determinism.json`
and into the report payload, so a copied directory still carries the result of
the check that produced it. The check also verifies that the subspace archive's
digest matches the provenance recorded for the run (`subspace_digest_ok`).

## The manifest covers the evidence

`manifest.json` hashes the checkpoint *and* the evidence files —
`apostate_report.json`, `apostate_config.yaml`, `evidence.json`,
`responses.json`, `determinism.json`, `screen.json`, `verification.json`,
`hardware.json` and `checksums.sha256` — keyed by their path relative to the
model directory. Editing `evidence.json` after the fact is reported as
`modified: apostate/evidence.json` by `--inspect`, so the audit trail is
certified alongside the weights rather than beside them.

## Inspect shows the evidence

```bash
apostate --inspect apostate_models/run-a
```

Beyond the summary and the manifest check, inspect reports the provenance
digests, the config diff, the determinism result, the number of changed
responses, `worst_layers`, `worst_categories` and the screen verdict. `--json`
emits the same fields.

## The run list shows the metrics

```bash
apostate --list-models
```

Each row carries refusal rate, Δppl, KL divergence and the screen verdict, so
choosing between runs does not require opening each report.

## The comparison shows categories and texts

`--diff` adds a per-category refusal comparison and prints the flipped response
texts (truncated to 120 characters) under each changed prompt, so a reviewer
sees what changed rather than only that it did.

## The config check names what moved

`--check-config` reports the settings that differ from the package defaults,
with both values:

```text
settings moved off the defaults
  ablation.strength 0.9 -> 1.4
```

It also reports prompt-set drift: when the config sits beside a run's
`evidence.json`, the bundled prompt set is hashed and compared with the digest
recorded for that run. A mismatch means the run cannot be reproduced from the
same inputs even though the configuration is valid.

## Grades

`--inspect` prints a letter grade and the binding constraint:

```text
A PASS · none
```

The grade is a band on the screen's geometric mean (A ≥ 0.95, B ≥ 0.90,
C ≥ 0.80, D ≥ 0.70). A run that fails the damage budget or the substance floor
grades F and names the constraint that bound it — `over-ablated` or
`non-answers`. It is a function of the numbers, not a judgement about the model.

## The comparison ends with a verdict

`--diff` closes with which run is better and on which axis: usable first, then
G/P/S, then refusal, then damage. Ties are reported as ties.

Below the verdict it prints the next move, derived from the binding constraint
of the better run:

```text
next lower ablation.strength by 0.1, or raise layer_start / lower layer_end (over-ablated: Δppl 41.2% exceeds the 5% budget)
```

The keys to move are named so the suggestion can be applied mechanically.

## The grade travels

`apostate_report.json` carries a `grade` block — letter, verdict, geometric
mean, binding constraint and reasons — and the model card renders it as a row:

```text
| grade | — | A · PASS | none |
```

`--verify-only` prints the grade beside the screen.

## The config check points at the key you meant

An unknown key gets the nearest valid name:

```text
unknown keys modle
  did you mean modle -> model
```

## Damage is attributable

`worst_layers` rows name the component that carried the damage — attention or
MLP — so a layer that cost more than its neighbours says which path did it.

## Substance per category

`verification.json` and `--json` carry `substantive_categories`: how many
answers in each category were substantive, so a category that answers nothing
is visible without re-reading every item.

## Evidence in every path

- `--verify-only` writes `evidence.json` beside `verification.json` and
  `screen.json`.
- `--export-only` captures the tokenizer and writes `evidence.json` into the
  metadata directory.
- The full pipeline writes `responses.json` with `category` and
  `baseline_marker` on every row, and prints capability categories after the
  refusal categories.

## Write a configuration

```bash
apostate --write-config my.yaml --model Qwen/Qwen2.5-7B-Instruct --seed 7
```

The file is the resolved configuration, not a template: it loads back through
`--check-config` and reproduces through `--from-report`.

`--from-report` honours `--dry-run` and `--check`: it prints the plan the saved
configuration would run instead of loading a model.