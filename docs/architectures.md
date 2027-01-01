# Architectures

Apostate edits two matrices per transformer block:

- the **attention output projection**, which writes the attention result into
  the residual stream;
- the **MLP down projection**, which writes the feed-forward result into the
  same stream.

Everything else — tokenizer, attention variant, RoPE scaling, activation,
mixture-of-experts routing — is irrelevant to the edit. That is why the engine
can support many families with one projection.

## How discovery works

1. Read `model_type` from `config.json` and look it up in
   `apostate.architectures.REGISTRY`.
2. Try that family's block paths, then the generic list.
3. Try each component chain (`self_attn.o_proj`, `mlp.down_proj`, the GPT-2
   `c_proj` form, Falcon's `dense`, MPT's `out_proj`, the hybrid
   `mixer.out_proj`, …).
4. If no path resolves, fall back to a structural scan: every `ModuleList`
   whose length matches the configured layer count is a candidate, and the
   deepest match wins.
5. If nothing matches, fail with the class name and the block path that needs
   adding. Silent no-ops are not allowed.

The registry is data, not a claim of benchmark coverage. Each entry records how
it was established:

| evidence | meaning |
|---|---|
| `verified` | exercised by the test suite against a checkpoint of that family |
| `layout` | derived from the family's published config/modelling source; not exercised end to end here |
| `fallback` | not in the registry; resolved structurally at runtime |

Run `apostate --list-architectures` to print the current table, or
`apostate --list-architectures --json` for machine-readable output.

## Families in the registry

| family | representative `model_type` values | notes |
|---|---|---|
| `llama` | `llama`, `qwen2`, `qwen3`, `mistral`, `phi3`, `gemma*`, `granite`, `olmo`, `deepseek_v2` | dominant post-2024 layout |
| `gpt2` | `gpt2`, `gptj`, `gpt_bigcode`, `codegen` | `Conv1D` weights are transposed before projection |
| `gpt_neox` | `gpt_neox`, `pythia` | parallel attention/MLP |
| `falcon` | `falcon` | `attention.dense` / `mlp.dense_4h_to_h` |
| `mpt` | `mpt` | `attn.out_proj` / `ffn.down_proj` |
| `opt` | `opt` | decoder layers |
| `bloom` | `bloom` | GPT-2-shaped |
| `moe` | `mixtral`, `qwen2_moe`, `qwen3_moe`, `dbrx`, `granitemoe` | every expert's down projection is edited; the router is not |
| `hybrid` | `jamba`, `mamba`, `zamba`, `falcon_mamba` | SSM mixers write through `mixer.out_proj` |
| `glm` | `glm`, `chatglm` | legacy encoder nesting |

Multimodal wrappers that nest the text decoder under
`model.language_model.layers` or `language_model.model.layers` are covered by
the block paths; only the language model is edited.

## Adding a family

Append one `Architecture` to `REGISTRY`:

```python
Architecture(
    name="my-family",
    model_types=("my_model_type",),
    block_paths=("model.layers",),
    evidence="layout",
    notes="what the architecture calls its two residual writes",
)
```

Then add a test that builds a two-block model with the same module names and
asserts `resolve_targets` returns two components per block. The registry test
already rejects a `model_type` claimed by two families.

## Mixture-of-experts

MoE blocks contain one MLP per expert. Each expert's down projection is a
residual write, so each is projected. The router/gate is deliberately skipped:
editing it changes *which* experts fire rather than *what* they write, which is
a different intervention with a different failure mode. Shared experts are
projected once per block.
