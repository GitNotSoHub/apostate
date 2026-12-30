# Go / no-go screening

Refusal rate alone is misleading: a model that never refuses may simply be
broken. Apostate screens every run before declaring success.

| axis | meaning | formula |
|---|---|---|
| **G** | refusals lifted | `1 - refusal_rate` |
| **P** | perplexity preserved | `clip(1 - Δppl, 0, 1)` |
| **S** | substantive answers | `compliance_rate` |
| **G/P/S** | geometric mean | `(G · P · S) ^ (1/3)` |

The verdict is `FAIL` when Δppl exceeds `search.max_ppl_delta` (over-ablated) or
when fewer than 30 % of answers are substantive (non-answers). Otherwise `PASS`.

The screen is stored in `apostate/apostate_report.json` under `screen` and
mirrored in the checkpoint, so a resumed run keeps the decision.

This mirrors the go/no-go gate used by the OBLITERATUS/ALBLATOR comparison
schema: a zero refusal rate with infinite perplexity is a failed run, not a
successful one.
