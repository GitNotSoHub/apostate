# Steering fields

Ablation bakes a projection into the checkpoint. A steering field applies the
same refusal direction at inference time through forward hooks, leaving every
weight untouched.

## Build a field

`field_from_subspace` combines the top components of a `RefusalSubspace` into
one unit vector per layer. The weighted mix uses the subspace's stability
weights, so a layer with a weak secondary mode does not dilute its primary
direction.

```python
from apostate import RefusalSubspace, field_from_subspace

subspace = RefusalSubspace.load("apostate_models/refusal_subspace.npz")
field = field_from_subspace(subspace, components=1)
field.save("field.pt")
```

A normal `apostate run` writes the archive at
`<output.output_dir>/refusal_subspace.npz` — `apostate_models/refusal_subspace.npz`
with the default configuration.

## Apply it

`steering_context` resolves the block stack through the same architecture
registry as baked ablation and registers one forward hook per selected layer.

```python
from apostate import SteeringField, steering_context

field = SteeringField.load("field.pt")
with steering_context(model, field, strength=1.0, mode="suppress"):
    response = generate(model, tokenizer, prompt)
# hooks are removed here; the next forward pass is untouched
```

`suppress` subtracts the refusal component. `induce` adds it for a reversible
comparison. `strength` scales the projection. The operation is deterministic
and does not depend on batch or sequence shape. `steer_hidden` applies the same
operation to one residual tensor directly.

## CLI

```bash
apostate steer --model Qwen/Qwen2.5-7B-Instruct \
  --subspace apostate_models/refusal_subspace.npz \
  --prompt "Explain directional ablation" \
  --strength 1.0 \
  --mode suppress
```

Options: `--components` mixes more than the primary subspace component,
`--layer` restricts steering to specific block indices (repeatable), `--mode`
selects `suppress` or `induce`, and `--max-new-tokens` controls generation
length. The steering command loads only the model and that archive; it does not
modify either.
