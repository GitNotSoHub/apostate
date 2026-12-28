# Search objectives

The search scores every candidate with one scalar. 5.3.0 makes the policy
explicit: the same measurements can be assembled three ways, and the choice is
the operator's.

## `weighted`

The v5.2 behaviour, extended:

```text
loss = refusal_weight · refusal
     + ppl_weight · Δppl
     + kl_weight · KL
     + capability_weight · (1 − accuracy)
```

Every term is optional by weight; zero drops it. This is the default and the
only policy that existed before 5.3.0.

## `constrained`

The damage budget becomes a hard gate:

```text
over    = max(0, Δppl − max_ppl_delta)
penalty = 1 + 100 · over
loss    = penalty · (refusal + 0.01 · KL)
```

A candidate inside the budget is scored on refusal alone; a candidate outside it
is multiplied by a penalty that grows with the overrun. The search cannot trade
a large damage increase for a small refusal gain, because the penalty dominates.

## `lexicographic`

Tiers, each banded so a better tier always wins:

```text
loss = 1000 · refusal
     + 10 · Δppl
     + capability_weight · (1 − accuracy)
     + 0.01 · KL
```

Refusal is optimised first; damage breaks ties; capability breaks the remaining
ones. The bands are wide enough that no amount of damage improvement can
compensate for a worse refusal rate.

## Choosing

| situation | policy |
|---|---|
| the default trade-off | `weighted` |
| a hard damage ceiling | `constrained` |
| refusal suppression is the only goal | `lexicographic` |

```bash
apostate --model Qwen/Qwen2.5-7B-Instruct --objective constrained
apostate --model Qwen/Qwen2.5-7B-Instruct --objective lexicographic --capability-weight 0.5
```

The policy is recorded in the report (`search.objective`) and the winner policy
in the model card, so a run says how it was chosen.