# Residual passes — measuring the model after the cut

OBLITERATUS runs its pipeline as a loop, not a line: after excision it
re-probes the model (its "Ouroboros" passes) and repeats while the measurement
still finds refusal structure — searching the kernel strength inside that loop
rather than trusting one coefficient. Apostate's pipeline was a line:
extraction measured the base model once, the projection ran once, and nothing
ever looked at the result.

5.4.4 adopted the loop. 5.4.5 adopted the inner search, with Apostate's
constraints intact: deterministic, budgeted, scored by the same measure as
everything else, and reversible when a pass does not pay for itself. 5.4.6
added structural convergence; 5.4.7 makes the refinement after the grid a
real search and lets the loop stop on a gain too small to keep buying.

## One pass

1. **Measure.** Capture residuals from the *current* (already ablated) model
   over the same contrastive pairs, extract the residual subspace with the
   extraction settings, and align its directions.
2. **Trial a strength grid.** For every multiplier in ``iterate_strengths``,
   project the residual at ``iterate_strength_scale × multiplier`` times the
   searched coefficient and evaluate the result. The model is reverted to the
   pass-start state between trials, so every trial measures the same starting
   point.
3. **Score.** Every trial is ranked by the same search objective, policy, and
   [scorer](scorers.md) that chose the original winner. With the ``relative``
   scorer that means improvement over the unedited model, not absolute units.
4. **Accept or revert.** The best strictly-improving trial is committed. If no
   trial beats the pass-start score by more than ``iterate_min_improvement``,
   the loop restores the last accepted state and stops.
5. **Refine.** When ``iterate_bisect_steps > 0`` and a grid trial improved,
   its neighbouring strengths define a bracket. ``iterate_bisect_policy:
   midpoint`` evaluates the midpoint and keeps the better half.
   ``iterate_bisect_policy: golden`` probes the golden-ratio interior point on
   the far side of the winner and collapses the bracket toward the better
   measurement, so successive steps sample points halving would never reach.
   ``iterate_bisect_policy: dual`` evaluates *both* golden interior points in
   one step and keeps the better half — two evaluations per step instead of
   one, and a bracket resolved from both sides, which matters when the score
   is flat between grid points. Each probe competes on the same score;
   ``iterate_refine_tolerance`` stops early when the bracket is already narrow.
   Set ``iterate_bisect_steps: 0`` for the pure grid.

The loop stops on any of: refusal at or below ``iterate_min_refusal``
(``floor``), a repeated residual direction (``converged``), an accepted pass
whose gain is at or below ``iterate_score_tolerance`` (``stalled``), the pass
budget (``budget``), a rejected pass (``rejected``), or a failed probe/pass
(``measure-failed`` / ``pass-failed`` with the error recorded). Every pass and
every trial is in the evidence, accepted or not.

## The stall rule

A pass can improve the score and still not be worth running again. With
``iterate_score_tolerance`` set above ``iterate_min_improvement``, a pass that
is accepted inside that band commits its edit and ends the loop with
``stalled``: the model moved, the direction was real, and the remaining gain
does not justify another extraction and evaluation. The default is ``0.0``,
which disables the rule and preserves the previous release's behaviour.

## Structural convergence

Every measured residual is fingerprinted by content. If a pass extracts a
residual whose digest was already projected this run, the edit is no longer
moving the model — the same direction would be subtracted twice. Instead of
spending the remaining budget on a duplicate, the loop stops with
``converged`` and keeps the passes it already accepted.

This is a structural stop, not a score stop: it fires even when the score
still has room to improve, because repeating a direction is not an
improvement. The digest of every pass is recorded in ``iterate.json``, so a
converged run can be read back and compared with the directions it claimed to
have removed.

## Why it is safe to revert

The residual projection is a deterministic function of the current weights.
The pipeline keeps the base-weight snapshot alive through the loop, records
each accepted residual together with the strength multiplier that earned its
place, and reverts by restoring the snapshot and replaying the main projection
plus every accepted residual. Replaying the same edits on the same weights
reproduces the accepted state bit-exactly — the same property the search
relies on between candidate evaluations.

The snapshot is released only after the coefficient sweep, so determinism
checks, sweeps, and residual passes all share one rollback point.

## Configuration

```yaml
ablation:
  iterate: true
  iterate_passes: 2            # hard cap: 0 disables
  iterate_min_refusal: 0.05    # stop once refusal is this low
  iterate_min_improvement: 0.01
  iterate_strength_scale: 0.5
  iterate_strengths: [0.5, 1.0]
  iterate_bisect_steps: 1      # refinement probes around the winner; 0 disables
  iterate_bisect_policy: midpoint   # or golden
  iterate_refine_tolerance: 0.0     # stop when the bracket is this narrow
  iterate_score_tolerance: 0.0      # stop once an accepted gain is this small
```

```bash
apostate run --model Qwen/Qwen3-8B --iterate \
    --iterate-passes 3 --iterate-min-refusal 0.02 \
    --iterate-strength 0.5 --iterate-strength 0.75 --iterate-strength 1.0 \
    --iterate-bisect-steps 2 --iterate-bisect-policy golden \
    --iterate-refine-tolerance 0.02 --iterate-score-tolerance 0.015
```

Cost: one residual extraction (two residual collections over the pairs) plus
one evaluation per trial and per refinement probe. With two passes, two
strengths and one probe that is at most six evaluations; the loop stops early
on a rejected pass, a converged direction, a stalled gain, or the refusal
floor. A ``golden`` probe costs the same per step as a midpoint; it simply
samples a different strength. The extraction runs on the model as it stands,
so no extra model load is required. Raise the grid or the refinement depth only
when earlier passes are being accepted.

## Evidence

``apostate/iterate.json`` records, per pass: every trial with its strength,
refusal rate, score and whether it was a grid or refinement probe; the accepted
strength; the gain over the pass-start score; the width of the bracket the
refinement left behind; the acceptance decision; and the residual subspace's
content digest. The result also carries ``evaluations``, the number of trial
evaluations actually spent, ``refinement``, the policy that produced the
probes, and the final ``bracket_width``. The run report gains an ``iterate``
block; the manifest covers the file.

The residual subspace is deliberately **not** merged into the saved basis. It
is a property of the ablated model, not of the base contrast, and merging the
two would conflate measurements taken at different points in the pipeline. The
basis journal therefore stays the record of the basis edit; ``iterate.json`` is
the record of the edits made after it.

### The surrogate probe and patience

``surrogate`` is the residual loop's answer to a surrogate optimizer. Heretic
proposes its next trial from a model of the surface; on the one-dimensional
strength axis that model is a parabola fitted to every trial the pass has
measured. The vertex is probed only when the fit is convex and lies strictly
inside the bracket; otherwise the probe falls back to the golden ratio. The
fit is a 3x3 least-squares solve with pivoting, and a singular system is a
refusal rather than a wild vertex. ``PassTrial.stage`` records ``surrogate``
when the proposal came from the fit.

``iterate_patience`` (or ``--iterate-patience``) tolerates N consecutive
sub-tolerance passes before stopping ``stalled``; ``0`` keeps the pre-5.5.1
behaviour of stopping on the first one.

## Relationship to the other phases

Order: extract → winnow → search → refine → project → **verify (residual
passes)**. Winnowing decides *where*, the search decides *how strong*, the
refinement tunes *per-layer coefficients*, and residual passes ask whether the
cut left anything measurable behind — and now, at which strength. Each writes
its own artifact and each is skipped cleanly when disabled.
