# Projection surgery

Abliteration is one idea — remove a subspace from the residual write path — but
the result depends on three independent choices left at their
defaults:

1. **how much each component receives** (attention and MLP do not carry refusal
   equally);
2. **whether the output scale survives** (orthogonal projection can only shrink
   a row, and a uniformly shrunken write matrix damages the model for reasons
   unrelated to refusal);
3. **whether the bias moves with the weights** (a bias that still carries the
   refusal direction re-introduces part of the signal the projection removed).

It exposes all three. The maths lives in `apostate/surgery.py`; the engine
calls it for every target.

## Component multipliers

```yaml
ablation:
  attn_scale: 1.0   # attention output projection
  mlp_scale: 1.0    # MLP down projection
```

The coefficient for a module is `λ × layer_profile × component_scale`. At the
defaults the edit is identical to the default. Lowering `mlp_scale` keeps suppression
in the attention path and writes less into the feed-forward path; the search can
find the smallest value that still clears the refusal target
(`search.component_iterations`).

The report records the effective `strength` per module, so the multiplier is
visible after the fact rather than inferred.

## Norm preservation

```yaml
ablation:
  norm_preserve: true
  norm_max_gain: 1.5
```

Projection moves each output row toward zero. `norm_preserve` rescales each row
back toward its original norm after the projection (and after low-rank
truncation, which changes the norm again). Only upward scaling is applied;
`norm_max_gain` caps how far a row may be restored. Rows that were almost
entirely inside the removed subspace stay near zero instead of being amplified
into noise.

This is not a free win: restoring the scale also restores some of the
activation magnitude the projection was meant to reduce. Measure both refusal
rate and perplexity before keeping it.

## Bias projection

```yaml
ablation:
  project_bias: true
```

When a module has a bias, the same weighted projection is applied to the bias
vector. No bias means no-op. Disable with `--no-project-bias` when the model's
biases are known to be inert (many modern architectures have none).

## Direction stability

```yaml
extraction:
  selection: stability   # mean | stability
  bootstrap_rounds: 16
  stability_floor: 0.0
```

`selection: mean` gives the primary (mean-difference) direction full weight,
exactly as default did. `stability` resamples the contrastive pairs, measures how
often the direction points the same way, and multiplies the primary weight by
that agreement. A layer whose direction flips between prompt subsets is
projected less; the floor keeps it damped rather than silently switched off.

The per-layer stability is stored in the subspace archive and summarised on the
model card. It is a property of the *estimate*, not of the model: low stability
means "collect more or better pairs", not "this layer is safe".

## Direction whitening

```yaml
extraction:
  whiten: diag
  whiten_shrinkage: 0.1
```

Residual streams are anisotropic. A direction that looks large in Euclidean
terms can be ordinary variance along a known axis. Diagonal whitening divides
each dimension by `sqrt(var + shrinkage × mean(var))` before the difference is
estimated, then maps the result back to activation space and renormalises it.
The estimator becomes a signal-to-noise direction rather than a magnitude
direction; the projection itself is unchanged.

`shrinkage` keeps low-variance dimensions from dominating. `whiten: none` is
the Euclidean estimate and the default behaviour.

## Reusing a subspace

```bash
apostate --model org/base --subspace runs/base/refusal_subspace.npz
apostate --model org/base --no-auto-tune --coeff 0.9
```

A saved `refusal_subspace.npz` can be loaded instead of recollecting residuals.
Shapes are validated against the loaded model, and a mismatch between the
archive's `model_id` and the current model produces a warning rather than a
silent projection. This is what makes a sweep over λ cheap: extract once, then
project repeatedly.

## Search selection

```yaml
search:
  selection: loss        # loss | refusal | pareto
  kl_weight: 0.0
```

The search evaluates candidates against a constraint predicate and records the
composite loss for each. `selection` decides which evaluated candidate wins:

- `loss` — minimum composite objective (the default behaviour);
- `refusal` — lowest refusal rate, ties broken by damage;
- `pareto` — the knee of the refusal/damage front, restricted to candidates
  inside `max_ppl_delta`.

`kl_weight > 0` adds `kl_weight × mean_kl` to the search objective. It requires
a KL reference, which the baseline captures before the first projection.

## Manifest and inspection

Every run writes `apostate/manifest.json` and `apostate/manifest.sha256`. The
manifest records:

- the Apostate version and the environment versions that can change numerics;
- the full settings object;
- a SHA-256 for every checkpoint artifact;
- the digest of the subspace archive, when one was used.

```bash
apostate --inspect apostate_models/base-0.90-abliterated
apostate --inspect apostate_models/base-0.90-abliterated --json
```

`--inspect` prints the saved report summary and verifies the manifest. Any
edited, missing or unlisted file is reported as a failure line. The check is
standard-library only, so a recipient can verify a copied directory without
installing Apostate.
