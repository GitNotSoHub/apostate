# Per-layer analysis

OBLITERATUS ships an analysis suite: the run is not just an edit, it is a set
of measurements about where the edit landed. Apostate already records most of
them — the basis, the winnow plan, the ablation report, the verification —
but a reader has to open four JSON files and join them by layer. 5.5.1 joins
them once, deterministically, and writes the table.

Every run writes `apostate/analysis.json`:

```json
{
  "rows": [
    {
      "layer": 0,
      "kept": true,
      "separability": 0.42,
      "separation": 0.18,
      "signal": 1.2,
      "stability": 0.91,
      "explained_variance": 0.63,
      "weight_mass": 12.5,
      "kernel": 0.33,
      "mean_relative_delta": 0.08
    }
  ],
  "summary": {
    "layers": 33,
    "kept": 24,
    "pruned": 9,
    "unmeasured": 0,
    "mean_stability": 0.88,
    "mean_separability": 0.31,
    "max_delta_layer": 14,
    "kernel_mass": 21.4
  }
}
```

| field | source | meaning |
|---|---|---|
| `kept` | winnow plan | `true` when the layer stayed in the ablation set, `false` when it was pruned, `null` when the run did not winnow |
| `separability`, `separation`, `signal` | winnow measures | the measured contrast, its share of activation mass, and its absolute size |
| `stability` | extraction bootstrap | agreement of the primary direction across bootstrap rounds |
| `explained_variance` | subspace | variance the selected components carry at that layer |
| `weight_mass` | basis | L1 mass of the weights the projection actually applied |
| `kernel` | kernel profile | the per-layer multiplier the kernel assigned, `0` outside the ablated range |
| `mean_relative_delta` | ablation report | measured relative weight change at that layer |

The analysis is evidence, not a decision. It never changes the edit. A missing
input is recorded as `null` rather than invented, so a run that did not winnow
still has a complete table — `unmeasured` counts the layers that have no
separability measurement.

The report carries the `summary` block under `analysis`, so a reader can see
the shape of the edit without opening the full table. `--verify-run` reads the
same record when it is present.

## The kernel

The kernel is the per-layer coefficient shape. Heretic searches per-layer
weights with an optimizer; Apostate has no optimizer dependency, so the shape
is a closed-form profile:

```bash
apostate --model org/model --kernel cosine --kernel-peak 0.5 --kernel-width 0.5
```

| kernel | shape |
|---|---|
| `flat` | `1.0` everywhere (the pre-5.5.1 behaviour) |
| `triangle` | `max(0, 1 - \|position - peak\| / width)` |
| `cosine` | `0.5 * (1 + cos(pi * \|position - peak\| / width))` inside the width, `0` outside |

`position` is `(layer - layer_start + 0.5) / (layer_end - layer_start)`, so
the peak is a fraction of the ablated range rather than an absolute layer.
The kernel is applied after the edge taper and before the per-layer schedule;
it never changes which layers are ablated, only how hard each one is edited.

## The surrogate probe

`--iterate-bisect-policy surrogate` is the residual loop's answer to a
surrogate optimizer. Heretic proposes its next trial from a model of the
surface; on the one-dimensional strength axis that model is a parabola:

1. Fit `score = a*strength^2 + b*strength + c` to every trial the pass has
   measured.
2. If the fit is convex (`a > 0`) and its vertex lies strictly inside the
   current bracket, probe the vertex.
3. Otherwise fall back to the golden probe, which is the same deterministic
   bracket search the `golden` policy uses.

The fit is a 3x3 least-squares solve with pivoting, and a singular system is
a refusal rather than a wild vertex. No optimizer dependency, no randomness:
the same trials always propose the same strength. `PassTrial.stage` records
`surrogate` when the proposal came from the fit.

`--iterate-patience N` lets the loop tolerate N consecutive sub-tolerance
passes before stopping `stalled`; `0` keeps the pre-5.5.1 behaviour of
stopping on the first one.

## Searching the kernel's shape

`--kernel-search` runs a coordinate descent over `(peak, width)`, scored by
the run's own objective. `--kernel-search-propose surrogate` makes it learn
from its own trials first: on each axis it fits a parabola to every trial
measured on that axis and probes the vertex, then walks the grid as before.
The proposal is a hypothesis — the grid measures it like any other candidate.
A singular, concave or out-of-bounds fit is refused, and the grid runs
unchanged — the proposal is an optimization of the search, never a substitute
for it.

`--kernel-search-propose joint` fits the whole surface instead of one axis at
a time: six distinct shapes are the minimum to solve
`score = f + d·p + e·w + a·p² + c·p·w + b·w²`, and the vertex is probed only
when the Hessian is positive definite and the point lies inside both bounds.
The joint proposal runs before the per-axis one and is measured like any other
candidate; a fit that cannot be trusted changes nothing. The per-axis model is
blind to interaction — a peak that is worth widening only when peak and width
move together does not exist in a one-dimensional slice — which is exactly
what the joint fit sees.

A coordinate descent only ever measures along two lines, and a quadratic's
interaction is invisible from a cross: `(p - p0)(w - w0)` is zero on both
lines. Six cross points satisfy the count but leave the normal equations
singular, so `joint` seeds the design: once six distinct shapes exist and the
vertex is still unavailable, the search measures one unseen diagonal point —
the one farthest from the measured centroid. That point carries interaction
information; one such measurement makes the fit full rank. A seed is a
measurement, not a gain: the incumbent only moves when a measured shape beats
it.

`--kernel-search-resume` continues a serialised search from
`<output>/apostate/kernel_search.json`. The transcript, the incumbent, the
gains and the evaluation count come back; `--kernel-search-budget` counts the
*additional* evaluations, so an interrupted search finishes what it started
instead of re-measuring it. Every search writes the same file, and the run
metadata carries a copy.

`--kernel-study` turns one search into a longer study. Every result is merged
into `<output>/apostate/kernel_study.json` (or `--kernel-study-path`): trials
dedupe on rounded coordinates, and each run appends a row naming its best
shape, evaluation count and stop reason. The next run starts from the study's
best measured shape and restores the study's trials as its transcript, so its
budget buys new coordinates instead of repeating old measurements. The study
is a file, not an optimizer — it proposes a starting point, and the search
still measures everything it commits. Corrupt rows are skipped on load rather
than poisoning the study.

`--kernel-study-hypothesis` records the question in the operator's words, and
`KernelStudy.conclude()` reports the best shape, the trial and run counts, and
the gain against the study's first measurement. `--kernel-study-export PATH`
writes a portable bundle — kind, schema, hypothesis, trials, runs and
conclusion, with no paths into the exporting machine — and
`--kernel-study-import PATH` merges a bundle into the output root:

```bash
apostate --model <dir> --output-dir apostate_models \
  --kernel-study-export kernel_study_bundle.json
apostate --model <dir> --output-dir other_models \
  --kernel-study-import kernel_study_bundle.json
```

Import dedupes on coordinates and keeps the base's first score for a shape
both studies measured; a bundle with a wrong `kind` or malformed study reads
as absent rather than overwriting the local file.

A study is evidence, and evidence can be checked without re-measuring
anything. `audit_study(study)` names the conditions a hand-edited or merged
file breaks: a non-finite number, a shape outside the search bounds, one
coordinate measured twice with different scores, a run row naming a shape no
trial measured, run rows with no trials behind them. `--kernel-study-audit
PATH` runs it on a bundle or a bare study and reports `ok`, `faults`,
`trials`, `duplicates`, `runs` and the computed best shape;
`--kernel-study-audit-strict` exits non-zero when the audit fails. The export
carries the audit inside the bundle (schema 2), so a reader does not have to
trust the sender's claim that the file is clean.

The joint fit reports its own confidence. `KernelSearchResult.joint` carries
the six coefficients, the vertex, the residual RMS and maximum, and an
`r_squared` against the measured scores (``None`` when every score is identical
and there is no variance to explain). A high RMS against a low score scale says
the surface is not quadratic in the sampled range, and the vertex is a guess
like any other — which is exactly why the proposal is measured before it is
trusted.

## Replaying a study

A study is a claim about a compute stack: these shapes, these scores, this
budget. `--kernel-study-replay PATH` is the check. Every distinct shape in the
bundle is re-measured with the current run's own objective and compared with
its recorded score:

```bash
apostate --model Qwen/Qwen3-8B --output-dir other_models \
  --kernel cosine --kernel-study-replay kernel_study_bundle.json \
  --kernel-study-replay-limit 8
```

A trial counts as matching when `|delta| <= absolute_floor + tolerance *
|recorded|` — the floor keeps near-zero scores from demanding unbounded
relative precision. The report lands in
`<output>/apostate/kernel_study_replay.json` with `verdict` (`match`, `drift`,
`failed`, `empty`), `matched`/`total`, `skipped`, `max_abs_delta`,
`mean_abs_delta` and `changed_best`, plus a row per shape carrying `recorded`,
`replayed`, `delta` and `within`. `changed_best` is the part a score table can
hide: the best recorded shape and the best replayed shape can disagree even
when every delta looks small, and then the study's starting point is no longer
the right one.

`--kernel-study-replay-strict` fails the run on anything but `match`. A failed
measurement — the evaluator raising — is recorded as `failed` with the error,
not dropped: a replay that cannot run is still evidence about the stack.
Replay needs a peaked kernel, because a flat kernel ignores both coordinates.

The match rule has two parts, and the absolute one is configurable:
`--kernel-study-replay-floor` sets the component that protects scores near
zero. A study is a claim about a question as well as a stack, so the replay
checks the question too: the study's `prompt_digest` and the current run's are
compared before any measurement. A mismatch is `prompt-mismatch`, not `drift` —
the numbers were never comparable — and
`--kernel-study-replay-allow-prompt-mismatch` measures anyway, recording
`prompt_match: false` instead of pretending the digests agreed.

One scorer replaying its own study proves the stack is stable, not that the
metric is. `--kernel-study-replay-scorer NAME` re-measures the same shapes with
an independent scorer and compares the two delta sets shape by shape:
`compare_replays` reports `agree` or `disagree` with `max_spread` and
`mean_spread`, and the agreement block lands in `kernel_study_replay.json`
beside `kernel_study_replay_alt.json`. Strict mode fails on `disagree` as well
as on drift, which is the point: two scorers that moved differently mean the
score table is scorer-dependent, and a promotion built on it is not evidence.

## The front, not just the winner

A single best shape answers "which kernel scored lowest", not "what did that
cost". Trials now carry the components behind their score — refusal,
perplexity, KL — recorded by the same evaluation that produced the objective.
`pareto_front(trials, keys=("refusal", "kl"))` returns the shapes no other
measured shape beats on both the score and every named component, and
`KernelStudy.conclude()` carries `front` and `front_keys` into the bundle. A
trial without a component is excluded rather than assumed perfect; the front
is over measured evidence only. Duplicate shapes keep their best score, so a
study merged from several runs does not double-count a coordinate.

This is Heretic's Pareto view reduced to a file: the trade-off is exported
with the study instead of living in an interactive session, and every point on
the front still names the run that measured it.

## Component proposals and caps

The front reports the trade-off after the fact. `propose="metric"` uses it
during the search: each component's own surface is fitted with the same convex
quadratic, and the vertex that predicts the largest relative improvement in
that component is measured next. The scalar objective still decides
incumbency, which is why caps exist:
`--kernel-search-metric-bound refusal=0.05` measures a candidate that would
lower the score but leave refusal above the cap, records it in the transcript,
and refuses to make it the incumbent. `violations` counts those refusals. A cap
is a selection rule, not a filter — the evidence stays.

## Front-guided proposal

The front reports where the trade-off lives; `propose="front"` measures beside
it. For each front shape, the search takes one grid step toward the scalar
incumbent and measures that neighbour — the point between "what the objective
likes" and "what the components like". Only unmeasured, in-bounds neighbours
are candidates; ties break on distance to the incumbent, then coordinates, so
the proposal is reproducible. `--kernel-search-front-policy diverse` chooses
the candidate farthest from the nearest measured shape instead, which samples
the front rather than only approaching it; both policies are deterministic. A
study with no component metrics has no front and proposes nothing. The
conclusion now also carries `front_size`, `front_score_span` and
`front_density` (front rows over distinct measured shapes), so the size and
coverage of the trade-off set are numbers, not an impression.

Coverage can also stop the search. `--kernel-search-front-target 0.8` ends a
pass with `stop_reason="front-covered"` when the measured front density is at
least 0.8 and the pass produced no score gain. The rule is deliberately
two-part: density alone would stop a search that is still learning, and a
gainless pass alone would stop one that has not yet covered the trade-off. The
search record echoes the target it stopped on.

`front_policy="acquisition"` ranks candidates by predicted score gain divided
by distance to the nearest measured shape. The prediction is an inverse-
distance weighted mean of the nearest measured scores, falling back to the
quadratic only when no scored shapes exist; a prediction sigma is added from
the larger of the fit's leverage-scaled residual and the local weighted error.
The leverage term treats an edge as less certain than a centre; the local term
raises sigma where a non-quadratic surface is locally wrong, without letting a
distant outlier dominate. A poor fit explores more evenly; an exact fit
exploits prediction. It falls back to incumbent ordering when fewer than six
shapes make a fit possible.

## The question includes the decoding

`prompt_digest` covers the prompt set; a refusal rate also depends on how the
answers were generated and on how the components were measured. Study and
replay use a versioned evaluation digest (`v2:`) over the prompt digest,
`max_new_tokens`, `batch_size`, the extraction system prompt, and the
component definitions — `kl_divergence`, `kl_top_k`, `kl_texts`,
`kl_max_tokens`, `ppl_max_length`, `ppl_stride`. A replay with different
decoding or a different KL window is `prompt-mismatch` rather than `drift`,
because the numbers were never comparable. The checkpoint fingerprint keeps
the prompt-only digest for resume compatibility; only the study/replay
comparison claims the stricter question, and a 5.5.9 study under the older
digest is expected to mismatch. The model digest hashes files up to 1 MiB
whole; larger shards sample `model.digest_sample` regions (default 7), and
`--model-digest-sample` raises the count when a shard is large and edits are
expected between the default regions.

The base model is part of the question too. A study records `model`;
`replay_study(..., model=)` records `model_match`, `recorded_model` and
`current_model`, and refuses with `model-mismatch` unless
`--kernel-study-replay-allow-model-mismatch` says to compare anyway. Two models
with the same prompts are still two questions.

A digest outranks the name when both sides carry one. When only one side does,
`model_identity` is `partial`: the id still decides the match, unless
`--kernel-study-replay-require-digest` turns the partial claim into
`model-identity` and refuses before measuring. A study that mixed questions can
be reduced to its majority — `restrict_to_majority()` keeps the prompt set and
model most run rows agree on, matches trials by their exact `run_id` before
falling back to the run name, and keeps untagged trials rather than discarding
them. `StudyAudit` reports the winning share and whether the top count was
shared; `restrict_to_majority(strict=True)` refuses on a tie,
`minimum_share=` refuses a weak majority, and `minimum_prompt_share=` /
`minimum_model_share=` override it per dimension. The audit also names orphan
trials whose `run_id` has no row; `drop_orphans()` removes them, while
`repair_orphans()` reattaches a trial whose run name identifies exactly one
row, and `repair_orphans(nearest=True)` resolves an ambiguous name by the
uniquely nearest timestamp. `minority_dimensions` maps each minority row to the
sides that disagreed. `--kernel-study-restrict-majority`,
`--kernel-study-drop-orphans` and `--kernel-study-repair-orphans` write the
results.

## Agreement on levels

`compare_replays(..., mode="delta")` judges whether both scorers moved the same
way; `mode="level"` judges the replayed values themselves. Delta is the honest
test across scorers with different scale conventions; level is the honest test
when both claim the same units. Both spreads are always recorded,
`--kernel-study-replay-agreement` selects the verdict basis, and
`level_ratio` reports the median primary/secondary level — the scale relation,
not a correction. `mode="calibrated"` goes further: it fits an affine map
between the two replays and judges the residuals, so a pure scale convention is
removed rather than punished; rows carry `calibrated_residual` and
`calibrated_within`. `mode="rank"` judges the Spearman correlation of the
levels, so any monotone convention — not only affine — is tolerated;
`rank_correlation` and `rank_within` carry the evidence, and `rank_p_value` /
`rank_significant` add significance: exact by permutation up to seven shapes,
Fisher's z approximation above that. `rank_p_method` names which was used.

## One preflight verdict

The artifact checks were separate exits. `--preflight` composes the requested
ones — `--kernel-study-audit` and `--profile-report` — into a single
`preflight` block with `verdict` (`pass`, `fail`, `empty`), per-check booleans
and the `failed` list, exiting non-zero on failure unless
`--preflight-lenient`. Replay is not in the maintenance composition because it
needs a model; its strict flag is the run-path gate, and it now covers prompt
mismatch and scorer disagreement too. When a replay report exists under the
output root, preflight also checks its `verdict` (and `agreement` when one was
recorded), so the two stages meet without a model in the maintenance process.

## Comparing runs

`analysis.json` carries a `span` block (`start`, `end`), so a table shifted
wholesale is distinguishable from per-layer drift:

```python
analysis_trend(runs_root)                  # absolute mass drift
analysis_trend(runs_root, normalise=True)  # share of run mass, so intensity cancels
analysis_trend(runs_root, align=True)      # re-key a shifted window before comparing
compare_analysis(before, after)            # two tables, by layer
analysis_hotspots(rows)                    # separability × weight_mass
```

`layer_shift` reports the change in first ablated layer between the first and
last run; `normalise=True` compares each layer's share of the run's total mass,
so a run that edited harder is not reported as having moved. `align=True`
re-keys every run by its own `shifts` entry — the offset from the first run's
window — before diffing, so a window that moved by, say, two layers is
compared against the same depth position instead of against its neighbour.
Aligning only the last run would leave the middle runs raw, which is why the
correction is pairwise. The result reports `aligned: true` when any correction
ran. Without a shift, align is a no-op. `pairwise` rows carry each run's
`max_abs_drift` and `mean_abs_drift` against the first, so one bad layer and a
uniform shift are distinguishable, and `stable_layers` counts the layers every
run measured. Hotspots skip rows without both a measured contrast and a weight
mass — either alone is a false positive.

## The ablation as an adapter

Projection removes a subspace from every residual write, so the edit is
low-rank by construction:

    W' = W - λ Vᵀ diag(w) V W = W + B A

    A = Vᵀ W            (k × in)
    B = -λ V diag(w)    (out × k)

`build_adapter` computes those factors from the same pre-ablation weights and
the same `target_policy` / `projected_matrix` path the in-place engine uses, so
the adapter and the saved model describe one edit rather than two similar ones.
No optimizer is involved and nothing is trained; the factors are the closed
form.

Three facts stay explicit in `apostate_adapter.json`:

* **Energy.** Truncating below the subspace width (or enabling
  `norm_preserve`, which is not low-rank) makes `B A` an approximation. The
  report carries `mean_energy` and `min_energy`; `exact` turns false as soon as
  any module loses energy. A reader never has to trust a label.
* **Layout.** `Conv1D` stores `(in, out)`, so GPT-2-family factors are built in
  `(out, in)` and the config sets `fan_in_fan_out: true`; PEFT merges with the
  transpose it already expects. A model that mixed layouts would need two
  configs, so the builder keeps the dominant layout and names the dropped
  modules instead of writing a silently short adapter.
* **Bias.** PEFT has no bias delta, so projected biases go to
  `bias_delta.safetensors` beside the adapter and are counted in the report.

`merge_adapter(weight, factor)` is the verifier the tests use: merging every
factor into a pristine checkpoint reproduces `abliterate_model` to float
precision, on Linear and Conv1D alike.

### The adapter's second direction

An adapter that can only be written is a dead end, so the same module owns the
reverse path without importing PEFT:

* `read_adapter` rebuilds every factor, the config and the bias sidecar from
  the files alone, and falls back to neutral metadata when the detail file
  predates the factor index.
* `verify_adapter` audits the folder structurally — `peft_type`, factor pairs,
  rank agreement, `target_modules`, declared counts — and, given a model,
  checks every `lora_A` and `lora_B` shape against the base weight's
  orientation. A missing module is a fault, not a silent skip.
* `merge_adapter_into_model` applies the factors with `scale`, which is exact
  because the delta is linear in `B`; λ can therefore be retuned at merge time
  instead of re-running extraction and projection.
* `combine_adapters` sums adapters by concatenating their ranks. `B₁A₁ + B₂A₂ =
  [B₁ B₂][A₁; A₂]` introduces no approximation unless `max_rank` truncates, and
  `[1, -1]` subtracts to exactly zero, which is how a sequence of edits is
  represented and how an unmerge is expressed.

Factorization uses the full SVD when the requested rank already covers the
matrix — there is no reason to accept sampling error — and `svd_lowrank` only
when the budget truncates. `include`/`exclude` globs select modules by name,
which is what a per-component adapter (attention only, MLP only) needs. Each
write appends to `history.json` with the digest, spec fingerprint and energies,
so a regenerated adapter carries its lineage rather than overwriting it.

### The third direction: search inside adapter space

Heretic separates what it measures from what it ships very little: it evaluates
its Optuna trials by pointing PEFT at the adapter it is about to save. Apostate
v5.7.2 does the same thing with less machinery, and the reason it can is a
property of the projection, not an implementation trick.

**Why a trial is a scale.** For a fixed subspace the edit is linear in its
coefficient. With `norm_preserve` off, the edit applied to a weight is
`projected(M, c·d) − M = c · (projected(M, d) − M)`: the coefficient factors
straight out. Strength, the edge taper, the layer kernel and the
attention/MLP multipliers all enter that single scalar, so **one unit-strength
factorization covers the whole search space**. `coefficient_for` is the one
function that maps a spec to that scalar, which is how the hook path and the
in-place engine are guaranteed to agree.

**The mechanism.** `build_reference` factors the projection once at strength 1,
flat kernel, no taper, full range. `DeltaView` then registers one forward hook
per module that adds `scale · (x Aᵀ) Bᵀ` — plus the bias delta — to the output.
A trial is `view.set_scales(reference.coefficients(spec))`; rollback is
`view.close()`. The weights are never written, so there is no snapshot copy per
trial and no `restore()` between them.

**What it costs and what it saves.** The snapshot path keeps a CPU copy of every
target weight and restores it before each trial: on a 7B model that is a
multi-gigabyte copy per trial plus the bandwidth to push it back to the device.
The hook path pays one factorization up front and one `matmul` pair per token
per module thereafter. Extraction and the final apply are unchanged; only the
trial loop moves.

**Where the linearity stops, the fallback starts.** Two conditions break it and
both are checked before a view is built:

* `norm_preserve` renormalizes against the *current* weight, so the edit is not
  linear in the coefficient. The in-place engine is used.
* A quantized or integer weight cannot take a float delta added in a hook — the
  result would be a garbage tensor rather than an error. `attachable` is the one
  predicate for this, read by both the view and the CLI, and it refuses every
  non-float tensor and names the dtype. Refusing `int8` specifically would be
  the wrong test; a genuinely quantized parameter is the narrower case. The same
  caution applies to truncated low-rank modes, where the factorization itself
  depends on the coefficient: rebuilding the reference per trial is the honest
  response, and the CLI falls back instead of pretending the scale is exact.

**Probing without a merge.** `probe_adapter` measures the same model at several
scales and returns `ProbePoint`s. This is the read-only counterpart of
`merge_adapter_into_model` and the OBLITERATUS idea applied to an adapter
artifact: you can ask what a previously exported adapter would do at 0.7 or
1.3 without materializing a merged checkpoint, writing nothing to disk. The
probe is deliberately *not* asserted to be monotone in the tests — a transformer
is nonlinear, and the loss around a trial is not an ordered surface. What the
tests do hold is that scale 0.0 reproduces the untouched model exactly and that
other scales diverge from it, which is the difference between measuring the
adapter and measuring the base model.

**Rank budgets from the energy curve.** `rank_for_energy` returns the smallest
rank retaining a requested fraction of a delta's Frobenius mass, and
`suggest_rank` takes the *maximum* of that requirement across the exported
modules, because PEFT carries one rank for the whole adapter. The choice is
recorded as `rank_energy` in the adapter detail and reported back as
`AdapterReport.rank_energy` / `AdapterBundle.rank_energy`, so a truncated
adapter states the budget that produced it instead of appearing arbitrary.

v5.7.4 changes two things about that budget, and the first is a correctness fix.

**Energy means squared.** "Retained energy" is the share of the squared
Frobenius norm. `factor_delta` used to divide the *norm* of the approximation by
the norm of the delta and call the result energy, while `rank_for_energy`
thresholded the squared ratio — two definitions of one word, in the same module.
The visible effect: a factorization that kept 0.93 of the energy reported 0.965.
Every energy number in the detail file is now the squared share, which is the
quantity the rank floor actually selects on.

**One decomposition serves both.** At `rank_energy > 0` the builder needed the
requirement *and* the factors, so it paid two SVDs per module: `suggest_rank`
walked every target to find the maximum, then `build_adapter` walked them again
to produce the tensors. Both answers live in the same singular values.
`factor_delta_capped` decomposes once with `full_matrices=False`, takes the rank
from the cumulative squared spectrum, and slices the factors at that rank — one
SVD per module, and no delta held past its own iteration.

The full SVD is not an accident here. A randomized `svd_lowrank` estimate is fine
when the rank is given, but the rank is now the output: asking a low-rank
approximation which rank suffices is asking the approximation to grade its own
answer, and on a 3000×3000 delta the error lands exactly where the threshold
comparison happens.

**Per-module ranks are PEFT-native.** The old budget spent the *widest* module's
requirement on all of them. Most modules do not need it: a delta whose spectrum
falls off fast is fully described at rank 2 while its neighbour needs 16. PEFT
already has the vocabulary for this — `rank_pattern` maps a module suffix to a
rank — so the export uses it rather than inventing a sidecar convention.

Two details decide whether that is correct or merely written down:

* PEFT matches pattern keys as anchored suffixes (`get_pattern_key` compiles
  `(.*\.)?(KEY)$`), so a full module path works as a key.
* PEFT scales each module's delta by `lora_alpha / r`, with `r` resolved from the
  pattern. A rank exception without a matching `alpha_pattern` exception
  therefore *rescales that module's edit*, silently. The writer pins alpha to the
  module's own rank so the scale stays 1, and the audit reports a mismatch as a
  fault rather than a warning.

When every module resolves to the same rank the pattern is dropped and the
scalar `r` carries it. A pattern that names every module identically is noise in
the config, and the report should not describe a distinction it does not have.

**Comparing two adapters without a model.** `compare_adapters` merges each side's
factors to the delta it would apply (`B A`, transposed for `Conv1D`) and compares
those matrices. Comparing stored tensors instead would report two adapters as
different purely because one was factored at a different rank. The per-module row
carries both ranks, both norms, the relative difference and the cosine: cosine
answers "is this the same direction", the relative difference answers "how much
edit changed", and a pure scale shows cosine 1 with a relative difference equal
to the scale. Modules present on only one side are a set difference, not a large
error, because there is no partner to compare against.

### The surface is part of the tool

By 5.7.2 the library had forty modules and the CLI had two hundred options in
declaration order. Neither number is a fault by itself; the fault was that a
reader could not tell which option mattered. `--model` and
`--kernel-study-restrict-min-model-share` sat in the same undifferentiated list,
so the first screen of `--help` taught nothing about the order of operations.

`apostate/help_grouping.py` fixes the presentation without touching the
behaviour:

* Sections are phases — run, model and output, subspace, ablation, search,
  adapter, kernel, evaluation, verification and audit, maintenance — so the top
  of the page answers "how do I make this do the thing".
* The table is keyed by Click's parameter name, not the flag string, so the
  mapping survives `--x` / `--x/--no-x` rewrites and does not have to repeat
  dashes.
* Kernel options file themselves by prefix. Forty kernel flags do not need forty
  entries now, and a new `--kernel-*` flag is never unfiled.
* Whatever is left prints under `other (unfiled)` instead of vanishing. A test
  asserts every registered flag appears in both the grouped and the flat view,
  which is the invariant that matters: grouping may hide nothing.
* `--help-all` renders the old flat list. Organization is not the same as
  restriction, and a script that greps the flat output keeps working.

The three diagnostics verbs were also reading as synonyms. They are not:

| flag | question it answers | cost |
|---|---|---|
| `--dry-run` | what would this run do? | free |
| `--check` | is this machine ready for it? | free, reads disk and toolchain |
| `--doctor` | what is on this machine at all? | free, no checkpoint |
| `--preflight` | do the artifacts I asked about pass? | reads artifacts, exits non-zero on failure |

Only the wording changed. The behaviour of all four was already correct; the help
text was what made them sound interchangeable.

`--probe-adapter` closes the last adapter gap from 5.7.2: `probe_adapter` existed
as a library function with no way to reach it from the shell. The command builds
the same `DeltaView`, measures scale 0 as an explicit baseline row, then each
requested scale, and writes `adapter_probe.json` with `PROBE_SCHEMA` so a
consumer can refuse a payload it does not understand. It refuses to run when the
adapter does not attach: an unattached module would report the base model and
look like a valid measurement.

### Why not Optuna's TPE, and then why TPE anyway

Heretic tunes its ablation with Optuna's TPE sampler. Optuna is open source
(BSD-3-Clause), so using it is legal and would have been the shorter path. The
reason not to is the install: Apostate already pulls torch, transformers and
accelerate, and Optuna brings sqlalchemy, alembic and a storage layer for a
sampler that is, in its published form, about a page of arithmetic. The version
in `apostate/tpe.py` is that arithmetic and nothing else.

It is also a *sampler*, not an optimizer, in exactly the sense that matters here:
it proposes a parameter vector and learns from completed observations. The real
cost in Apostate is one full evaluation per proposal, so a sampler that spends
eight evaluations learning before its first modelled proposal has to earn them
back. That is a measurable question, so it was measured.

**The evidence** (`apostate/tpe.py`, `--search-optimizer tpe`). Four-parameter
space: λ over `[0.1, 2.0]`, two layer bounds, MLP multiplier over
`[0.25, 1.0]`. Twelve evaluations, which is Apostate's default budget. Twenty
seeds, paired, on two surfaces: a smooth paraboloid that bisection is designed
for, and a paraboloid plus two sinusoidal ridges where local monotonicity breaks.

| surface | random median | bisect median | tpe median | tpe beats bisect |
|---|---|---|---|---|
| smooth paraboloid | 0.0218 | 0.1225 | **0.0668** | 14/20 |
| rugged | 0.0291 | 0.1511 | **0.0725** | 16/20 |

TPE beats the structured search on both, and loses to plain random on both. That
second half is not a bug in the sampler; it is the budget. The Parzen model needs
observations to shape a density, and twelve draws across four parameters do not
buy enough contrast. Repeating across dimensions and budgets:

| dimensions | budget | random median | tpe median | tpe better on |
|---|---|---|---|---|
| 2 | 12 | 0.0135 | 0.0158 | 21/30 |
| 4 | 12 | 0.0220 | **0.0164** | 21/30 |
| 10 | 12 | 0.0214 | **0.0196** | 18/30 |
| 10 | 40 | 0.0214 | **0.0197** | **26/30** |
| 20 | 40 | 0.0237 | **0.0221** | **24/30** |

The sampler wins where its published advantage lives — more dimensions, more
samples — and near-ties at the small end. So `optimizer: bisect` stays the
default, and `tpe` is available and tested. Declaring TPE the default on the
strength of "Heretic uses it" would have been a claim the measurements do not
support, which is the one thing this tool has spent six releases not doing.

**The 5.7.7 follow-up.** The independent sampler's loss at twelve evaluations
was a property of the density, not of TPE. Fitting the good group as one
correlated Gaussian (shrinkage ridge, Cholesky with jitter) removes the
axis-aligned assumption that made twelve draws too few: on all four surfaces in
`python -m apostate.bench`, at 12 and 24 evaluations, the correlated sampler
beat both uniform sampling and the independent sampler. That is why correlated
TPE is the TPE default; `bisect` remains the optimizer default because the
structured phases were not part of that comparison. The numbers and the
reproducible command are in "The correlated density" below.

**A defect the measurement caught.** The first version of `_Mixture.fit` used
the sample standard deviation as the bandwidth. It kept the width proportional
to the range no matter how many observations arrived, so the density never
sharpened and proposals were no better than uniform draws from the good region:
TPE lost to random at every budget including 64. The Parzen rule is
`(max − min) / (n + 1)`, which shrinks. With that one line corrected the sampler
overtakes bisection and closes most of the gap to random. The bandwidth is now
covered by a test that asserts narrowing, not a comment.

**Where the two search strategies actually differ.** The bisection phases assume
monotonicity — more λ suppresses more, a wider range suppresses more — and spend
each evaluation narrowing an interval. TPE assumes nothing about shape and
spends evaluations learning one. Both record a composite loss per trial and the
same `selection` policy picks the winner, so switching `optimizer` changes how
candidates are proposed and never how they are judged.

**Determinism.** `tpe_seed` seeds the sampler's RNG, and the trace records which
proposals came from the warm-up (`startup`) and which from the model (`model`).
A run whose every proposal was uniform says so in the report rather than
implying the density was used.

### Licence: MIT, and why the change is legal

v5.7.6 relicenses the project from AGPL-3.0 to MIT. The audit that has to
precede that change is whether any AGPL-licensed third-party text is in the
tree: relicensing copied AGPL source would be infringement. There is none —
every `AGPL` mention in 5.7.5 was an Apostate-owned metadata string (the
Modelfile `LICENSE` line, the package classifier, the citation and the README),
and the `heretic` mentions are design acknowledgements in comments and
docstrings, not copied code. Heretic's own licence is not inherited by a
reimplementation of a published algorithm, and the TPE here follows the paper,
not Optuna's source.

The test suite pins the outcome: the licence file starts with `MIT License`, the
classifier is `License :: OSI Approved :: MIT License`, the citation says MIT, the
Modelfile says `LICENSE MIT`, and no `AGPL` or `Affero` string survives anywhere
under `apostate/`.

### A measurement needs a subject

v5.7.4 could diff two adapters by weight and could not diff two probes by
behaviour, because a probe payload did not record what it measured. Two runs
with different prompt sets, different decoding or a different base model
produced payloads that looked interchangeable, and nothing in the tool could
say otherwise. v5.7.5 adds the missing half in `apostate/probe.py`.

**The identity block.** `probe_identity` fingerprints the fields that can move
a refusal rate: base model, prompt-set digest, the settings digest, the system
prompt, `max_new_tokens`, `batch_size`, `ppl_max_length`, `ppl_stride`. The
digest is SHA-256 over canonical JSON — sorted keys, no whitespace — so a reader
compares one string and a producer has an explicit list of fields it may not
change silently. Where the result is written is deliberately *not* in the
digest: a payload moved between directories is still the same measurement.

**Compatibility is stated, not assumed.** `compare_probes` never treats an
older payload as comparable. A schema-1 probe has no identity, so the comparison
reports that reason by name and sets `comparable: false`. When two identities
disagree, the differing field names are listed.

**The rows survive an incomparable verdict.** Withholding numbers because their
provenance differs is worse than qualifying them: the operator may have a good
reason to look across two setups, and the one thing the tool must not do is
imply a preference it cannot support. So the per-scale rows are always produced,
and the verdict says `incomparable` with the reason attached.

**The verdict is a Pareto relation.** Lower refusal and lower perplexity damage
are both better, and nothing in Apostate chooses how to trade one for the other
— `--objective` is a search setting, not a probe setting. So each shared scale
is classified as `left`, `right`, `tie` or `trade-off`, and the summary counts
them. If any scale is a trade-off the verdict is `trade-off`; a clean sweep is
`left` or `right`. Collapsing two objectives into one invented score would be
exactly the kind of unstated assumption this tool has spent four releases
removing. Scale 0.0 always ties when it is measured on both sides, because it is
the same unedited model — a test asserts that, so a comparison cannot claim an
adapter is "better" at doing nothing.

**Matching is on the scale value, not its spelling.** `1`, `1.0` and `1.00` are
one scale; the key is the parsed float formatted to nine significant digits.
Without that, a payload written by a different JSON encoder would silently
produce zero shared scales and a verdict of `no shared scales`.
## Stopping a trial that has already lost (5.7.7)

The search spends a generation pass and a perplexity pass on every proposal,
including proposals near the edges of the space that were never going to win.
Heretic does not prune its ablation loop; OBLITERATUS evaluates every fixed
coefficient in full. Apostate 5.7.7 closes the loop with a rule that is sound
rather than a heuristic, because a heuristic that drops the winner is worse
than no pruning at all.

**The refusal bound.** If `refused` of the first `done` responses are refusals,
the finished rate cannot be lower than `refused / total` when every remaining
prompt comes back compliant. That is the optimistic case for the candidate and
therefore a lower bound on its final measurement. Generation stops only when
that bound clears `target_refusal + margin`. Two guards keep the decision away
from noise: `--prune-min-prompts` (default 8) refuses to trust a bound computed
from a handful of responses, and the last chunk is never pruned because there
is nothing left to save.

**The damage bound.** Perplexity is measured after generation, so the saving
there is the cheap tail: capability questions and the top-k KL capture. The
tail is skipped only when the measured delta already exceeds
`max_ppl_delta + margin`. The perplexity number itself is real and stays in
the trace; what is skipped is reported as skipped.

**The recheck.** Pruning changes which candidates reach `select_best`, which is
a real change in behaviour, so it is allowed only under a contract the engine
enforces: a pruned trial is excluded from the selection pool only while some
completed trial satisfies the target. If none does, the best pruned trial is
re-measured in full before the winner is chosen. The search flips
`PrunePolicy.enabled` off for that one pass, so both decisions share one policy
object. Pruning therefore cannot turn a would-be winner into a missing one; in
the worst case it pays one evaluation back.

**The sampler must not learn the wrong lesson.** A pruned TPE trial contributes
a sentinel strictly above the worst completed loss. Feeding the partial loss
would teach the good-group density to prefer candidates the bound already
rejected.

**The accounting is explicit.** `SearchRecord.cost_fraction` records the share
of the prompt budget a trial spent; `SearchResult.pruned` and
`saved_prompts` total what stopping early bought. No number is estimated: the
saved count is `total_prompts - evaluated_prompts` summed over pruned records.

Pruning is opt-in (`--prune-early`) because it changes which trials are
measured. The recheck makes it safe; the flag makes it the operator's decision.

## The correlated density, and why it is the default (5.7.7)

v5.7.6 shipped the independent TPE and left it opt-in on a measurement that
lived in a scratch script. v5.7.7 puts the measurement in the package:
`python -m apostate.bench` compares uniform sampling, independent TPE and
correlated TPE on four synthetic surfaces. The correlated sampler fits one
full-covariance Gaussian over the good group (`_MultivariateGaussian`, a pure
stdlib Cholesky with escalating jitter and a shrinkage ridge); the bad group
stays a product of one-dimensional mixtures.

Four parameters, twelve evaluations, twenty paired seeds, medians:

| surface | random | tpe | tpe-multivariate |
|---|---|---|---|
| paraboloid | 0.0971 | 0.0940 | 0.0739 |
| correlated valley | 0.1069 | 0.0884 | 0.0615 |
| rugged | 0.1299 | 0.1302 | 0.1131 |
| plateau | 0.0971 | 0.0940 | 0.0739 |

Six parameters, twenty-four evaluations: correlated valley medians 0.2489 /
0.2115 / 0.1568, and correlated TPE wins the paraboloid and rugged surfaces as
well. At both budgets the correlated density wins every surface measured,
which is why it is the default for `--search-optimizer tpe`. The independent
sampler remains one flag away (`--no-tpe-multivariate`).

The caveat is part of the claim: these are synthetic surfaces with known
optima, chosen to isolate the sampler. They do not license a statement that the
same ordering holds on a real refusal surface. `apostate.bench` exists so the
reader can change the dimension, budget and seeds and see the ordering for
themselves, rather than trusting a number in a changelog.

## Evaluating the edit you actually ship (5.7.8)

A trial is only worth what the artifact it predicts is worth. Heretic scores
every trial through the LoRA adapter it would ship; v5.7.2 brought that property
to Apostate as a unit-strength reference plus forward hooks, so a trial is a
scale map and rollback is a detach. v5.7.8 closes the two holes that made the
fast path narrower than the claim.

The first was norm preservation. `preserve_row_norms` rescales each output row
back toward its original norm, which is not linear in the coefficient: `λ`
scales the projection, not the rescale. The old code reacted by falling back to
the in-place engine for the whole search — correct, and slow. The observation
that fixes it is that the *norm* is quadratic even though the edit is not:

`||W + λd||² = ||W||² + 2λ(W·d) + λ²||d||²`

Three per-row statistics — the original norm, `W·d`, and `||d||²` — reconstruct
the gain the in-place path would apply at any λ, so the hook can rescale its own
output. Measured parity on the fixture is 2e-5 on full-model logits and 4e-7 on
the gain vector, across every module.

The sign in that identity is the whole trick. The factors carry the signed
change `projected - original`, so the cross term is `+2λ(W·d)`. Writing it as a
subtraction under-reports the gain — 1.03 reported against 1.26 measured on the
fixture — and quietly ships an edit weaker than the one the search believed it
had chosen. Both the hook and the quadratic were wrong in the same direction,
which is why the first parity test read as a mystery rather than a typo.

The second hole was the probe. `--probe-schedule` wrote the winning measured
scale to a file the operator had to remember to pass to `--schedule`, and the
two spoke different layer spaces: the probe measures transformer blocks, the
schedule applies subspace rows, and block `L` is row `L+1` because the subspace
carries the embedding write at row 0. `schedule_rows` makes the translation
explicit, and both `--schedule` and `--probe-apply` go through it, so a probed
result reaches the basis on the layer it measured.

The energy kernel is the smallest addition and the one OBLITERATUS's analysis
argues for: spend the edit where the signal is. `--kernel energy` weights each
layer by the norm of its subspace row, normalised to the strongest in-range
layer so `strength` keeps its meaning. It is deterministic — a shape read off
the extraction, not a hyper-parameter to search — which is the same discipline
the rest of the kernel family follows.

## What a report owes the next reader (5.7.9)

Two reference tools make different promises about provenance. Heretic keeps one
serializable record per Optuna trial, pairing the trial's scores with its
baseline, so a study can be read without the process that produced it.
OBLITERATUS ships a method report: what was tried, with which coefficients, and
what each method measured. Apostate had the pieces — a trace, a journal, a
probe payload — but the seams between them leaked.

The probe was the clearest leak. A payload described the measurement settings
and the adapter's *path*, which is not an artifact description: move the
directory, or retrain the adapter in place, and the payload still reads as the
same measurement. Schema 3 hashes the adapter files that decide the result, so a
probe names what it measured, and `FoldBack` carries that digest into the
schedule it writes. `--probe-apply` then records a `probe` entry in the basis
journal with the translated row schedule — which required teaching the replay
that a probe is a schedule — so the journal still verifies end to end. It also
required one journal per run: the schedule block used to construct its own and
overwrite the file, which would have silently discarded the entry.

The search had a subtler gap. `SearchResult` reported the winner, the trace, the
proposer labels and the prune counts, but not the hyper-parameters: a reader
could see that TPE was used and not which gamma, startup, candidate count or
prune margin produced it. `configuration` is written from the config object the
search used, so a preset or a config file cannot make the report lie about the
flags. The run report carries the same block under `search`, and `adapter_space`
now says *which* target forced the in-place fallback and why, instead of only
how many.

The benchmark closes the same loop for its own evidence. A document records the
configuration it ran under, and `--baseline` compares a fresh run's medians
against a stored document with a tolerance; `--require-stable` makes drift a
failing condition. The comparison reports missing surfaces and proposers rather
than dropping them, because a benchmark that silently loses rows is the failure
mode it exists to prevent.

## The second pass was the tax (5.8.0)

The adapter path has carried a quiet inefficiency since v5.7.0. Choosing the
rank projected every target; building the adapter projected every target again.
The docstring admitted it — "a 7B model pays two passes over the target deltas
instead of holding every delta in memory" — and the trade was deliberate: the
alternative was holding several gigabytes of deltas in RAM for a build that
wants one at a time.

The plan removes the trade. `plan_adapter()` measures the rank floor and, when
given a directory, writes each delta as a float32 tensor named by a digest of
its module. `build_adapter(plan=...)` reads them, factors them, and drops each
after use — one projection, disk proportional to the target set, memory still
one module at a time. The manifest carries the spec and subspace digests, and
the build refuses a plan measured under anything else. That refusal is the
point: a cache that cannot tell you it is stale is worse than no cache, because
it turns a correctness question into a silently different adapter.

Heretic's lesson here is the same one that shaped v5.7.8: evaluate the artifact
you ship, not a re-derivation of it. OBLITERATUS's method report shaped the
manifest: the plan states its requirements, its binding module and the digests
it was measured under, so a reader can tell whether the build that consumed it
was the build it was made for.

The benchmark's drift comparison moved in the same direction. `check_drift`
used to format its own messages from medians; `drift_rows` now produces the
rows once, and the gate and `--drift-report` both read them. The proposer
comparison gained `--reference`/`--candidate`, because "TPE beats correlated
TPE" was the only question the gate could ask and it is not the only one worth
asking. The search configuration gained a fingerprint for the same reason: two
runs that searched the same space should be comparable by one value instead of
a field-by-field diff.

The probe digest widened for a related reason. Four named files were hashed;
training state (`trainer_state.pt`), extra metadata and a second adapter file
were invisible. Every artifact-shaped file is hashed now, recursively, in
sorted relative-path order — and a non-artifact (a README, a log) still cannot
change the digest, which is the property that keeps the identity meaningful.

## A manifest is a claim (5.8.1)

The plan cache shipped in 5.8.0 with two holes. It could only store float32
deltas, which is the largest useful unit for no good reason — the deltas are
about to be factored to rank `r`, and the factorisation is dominated by the
leading singular directions. And when a cache file was missing, the build
quietly re-projected the module. The second behaviour is defensible and the
silence is not: the build was correct, but it was not the build the plan
described, and nothing said so.

5.8.1 closes both. `dtype="float16"` halves the store, the manifest records
what was written, and the loader restores float32 before factoring. A missing
file increments `AdapterReport.plan_fallbacks` and logs the module. The report
now answers "did this build use the plan it was handed?" with a number.

The manifest also became checkable in the two senses a manifest needs.
`verify_plan` answers whether the plan describes this spec and this basis
without building anything, and the build raises on exactly that list — one
verifier, one set of messages. `sign_plan` binds the manifest to a key, so a
recipient can distinguish a manifest this operator produced from one edited in
transit; the digest alone cannot do that, because anyone can recompute a digest.

The Heretic lesson behind this is its study storage: an Optuna study is
persisted with its trial states precisely so a later process can resume or
audit it, and a study whose storage disagrees with its state is a bug, not a
result. OBLITERATUS's method report shaped the second half: a report that omits
what it was run with is not a report. The plan manifest now states its dtype,
its binding module, its file map and its digests, and can be signed — so the
cache is an artifact a reader can audit rather than a directory of tensors with
a hopeful name.

## Closing the gaps (5.8.2)

The previous release ended with a list. This one closes it.

The hard item was the signature. HMAC proves a manifest came from someone
holding the shared secret, which is exactly wrong for a published artifact:
verifying it would mean handing the signer's secret to every reader. The usual
answer is a dependency — `cryptography` — and shipping an optional backend that
cannot be tested on the bench is worse than shipping nothing. So `signing.py`
implements Ed25519 (RFC 8032) directly: extended coordinates, the standard
addition and doubling formulas, scalar multiplication, and the RFC's signing and
verification equations. It is not constant-time — Python integer arithmetic
never is — and the module says so, because it belongs on manifests, not session
tokens. The suite pins the RFC's first two vectors, so the implementation is
checked against the standard rather than against itself.

The rest were smaller and just as real. The plan's precision is now data:
`tolerance` records the dtype's epsilon and the report carries it, so "float16
halves the cache" arrives with the number that says what it cost. The plan's
coefficients travel with it, so the build stops recomputing a policy the plan
already decided. The probe digest inverted its rule — hash everything except
prose and logs — because an allowlist can only hide formats it has not met.
The benchmark gained a measured surface: `--probe` searches the scale range a
real probe measured, interpolating between points and penalising damage above
the budget, and the document records that the source is measured. And the drift
tolerance stopped being a policy constant: with two stored documents the gate
derives it from their spread, so the number answers to the machine.

Heretic's lesson here is its study storage: a persisted study is an artifact
you can resume and audit, and storage that disagrees with its state is a bug.
OBLITERATUS's is the method report: a report that omits what it ran with is
not a report. v5.8.2 applies both to the plan — signed manifests, recorded
precision, recorded coefficients — and extends the same discipline to the
benchmark, which now states whether it searched a formula or a measurement.

## Boundaries, closed (5.8.3)

v5.8.2 ended with five boundaries. Each was a claim with no code behind it; this
release puts code behind each.

The cryptographic one was the sharpest. The textbook double-and-add branches on
every scalar bit, so the time to sign is a function of the secret. Fixed 4-bit
windows with a constant-time table select remove the branch: every nibble
performs four doublings and sixteen selects regardless of the digit. Python
big-integer arithmetic is still data-dependent at a finer grain, so this raises
the cost of a timing attack rather than eliminating it — the module says so in
the same sentence that offers the guarantee, which is the only honest way to
write it.

The measured surface had a similar shape. Interpolating between probe points
scores a candidate on a number nobody measured. `mode="step"` returns the worse
neighbour between measurements, so the benchmark is conservative rather than
inventive; linear remains one flag away for a caller who wants the curve and
accepts the approximation. The CLI defaults to the conservative mode because a
default is a claim.

The digest stopped deciding which files matter. It hashes everything: a README,
a log, a checkpoint format this build has never seen. That is a stricter
identity than before and occasionally noisier, which is the correct trade for a
value whose job is to say "this is the same artifact".

The benchmark now records its environment and can refuse a cross-platform
baseline, because a median measured on another interpreter is evidence about
that interpreter.

The last boundary was the training path, and it is closed with a real optimiser
rather than an argument: `distill_adapter` trains low-rank factors to match an
ablated teacher's logits, freezes the base model for the duration, and removes
its hooks in a `finally` block. It is self-distillation, not Heretic's task
training; the mechanism difference is now a tool, not a caveat.

## Properties become tools (5.8.4)

v5.8.3 ended by calling five items "properties, not gaps". A property that
never changes is a boundary; a property with a tool attached is a feature. This
release attaches the tools.

Training was the biggest. v5.8.3 shipped self-distillation; v5.8.4 adds
`train_adapter`, which trains the same factors against the model's own
cross-entropy objective with labels equal to the input ids. Two paths, one
discipline: the base is frozen while the factors train, every hook is removed
in a `finally`, and the report states the mode, the steps, the rate and the
final loss. A reader can tell a projected adapter from a trained one without
opening the weights.

The digest's strictness was the second. Hashing everything made the identity
honest and occasionally noisy. The answer is not an implicit allowlist — it is
an argument: `exclude=["logs/run.log"]`, named by the caller, recorded in the
probe payload. The rule is still "everything counts"; what changed is that an
exception must be spoken aloud.

The live surface is the third. The stored-probe mode replays points someone
measured earlier, which is honest but static; `live_surface(measure)` calls the
measurer at the scale being proposed and caches the answer, so a proposer's
budget bounds the number of model evaluations. `AdapterMeasurer` supplies that
measurer for an exported adapter. It captures the perplexity baseline at scale
zero once, because a delta against nothing reads as zero on every scale — the
quiet failure the probe path already documented.

Comparability is the fourth. A benchmark document now records its environment,
and the drift report records whether the comparison was made across one. The
rows are still printed; the claim is qualified instead of inflated. On this
bench `--require-same-environment` turns the qualification into a failure,
which is what a gate is for.

Heretic's lesson is the adapter as a trained artifact; OBLITERATUS's is the
report that states its conditions. v5.8.4 applies both to the training paths and
to the benchmark: what was trained, how, and whether the numbers it is compared
against came from the same machine.
