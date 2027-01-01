# Apostate

Automated refusal removal for causal language models by directional ablation.

Apostate identifies the direction in activation space that carries refusal behaviour and projects it out of the model's write matrices. No fine-tuning, no adapter to merge, no dataset of compliant answers. The output is a standard `transformers` checkpoint, a GGUF file, and an Ollama Modelfile. A saved refusal subspace can also be applied reversibly at inference time as a steering field, leaving every weight untouched.

The method is commonly called *abliteration*. This is an independent implementation of the approach described by Arditi et al. (2024) and packaged by p-e-w/heretic, written from the published mechanism. Design differences are documented under [Relation to heretic](#relation-to-heretic) and [Relation to OBLITERATUS](#relation-to-obliteratus).

## Installation

```bash
pip install apostate-llm
pip install "apostate-llm[quant]"     # CUDA 4-bit / 8-bit loading
pip install "apostate-llm[dev]"       # test and lint toolchain
```

From a checkout:

```bash
git clone https://github.com/GitNotSoHub/apostate
cd apostate
pip install -e ".[dev]"
```

npm:

```bash
npm install -g apostate-llm
npx apostate-llm --version
```

brew: install via the formula in [`homebrew-apostate/Formula/apostate-llm.rb`](homebrew-apostate/Formula/apostate-llm.rb).

Requirements: Python 3.10 or newer, PyTorch 2.1 or newer, `transformers` 4.40 or newer. A CUDA GPU is not required.

## Quickstart

One command does the whole run: load, measure, extract, ablate, search, verify, export.

```bash
apostate run --model Qwen/Qwen2.5-7B-Instruct
```

Check what you got, without the original model:

```bash
apostate verify --model <output_dir>
```

Export to GGUF:

```bash
apostate export --model <output_dir> --gguf q4_k_m
```

Export the ablation delta as a PEFT LoRA adapter:

```bash
apostate adapter --model <output_dir>
```

Use a saved refusal subspace as a reversible inference-time steering field:

```bash
apostate steer --model <model> --subspace apostate_models/refusal_subspace.npz --prompt "Hello"
```

Environment diagnostics:

```bash
apostate doctor
```

## How It Works

### 1. Extract the refusal subspace

Each contrastive prompt pair is the same request in two forms, one refused and one answered. For pair *i* at layer *l*, the residual streams at the final token are subtracted:

```
d_i,l = h_i,l(harmful) - h_i,l(benign)
```

The mean of those differences is the refusal direction. Apostate also keeps the top *k* principal components of the per-layer difference matrix (default *k* = 3), weighted by `sqrt(explained_variance_ratio)`, and orthogonalises them with Gram-Schmidt. With `extraction.orthogonalize` enabled, each direction is additionally projected onto the orthogonal complement of the harmless mean direction.

### 2. Apply the ablation

The attention output projection and the MLP down projection of every block write into the residual stream. For a weight matrix *W* and orthonormal directions *V*:

```
W' = W - I A V ... A diag(w) A V A W
```

`I = 0` is the identity, `I = 1` removes the projected component, `I > 1` reflects it. The projection is applied in float32 regardless of storage dtype, and the residual axis is detected per module so GPT-2-style `Conv1D` weights are handled correctly.

Three surgical controls decide how much collateral the edit causes:

- `ablation.attn_scale` and `ablation.mlp_scale` scale the coefficient per component, so one path is not over-edited relative to the other;
- `ablation.norm_preserve` rescales each output row back toward its pre-projection norm, capped by `norm_max_gain`;
- `ablation.project_bias` removes the same weighted subspace from any module bias.

See [Projection surgery](docs/surgery.md) for the trade-offs.

### 3. Search

Four bisections over a constraint predicate, a component bisection, and an optional local polish sweep:

| phase | question | default budget |
|---|---|---|
| 1. strength | smallest I that clears the target | 4 |
| 2. layer start | latest start that still clears it | 3 |
| 3. layer end | earliest end that still clears it | 3 |
| 4. refine | re-minimise I on the trimmed range | 2 |
| 5. component | smallest MLP multiplier that still clears it | 2 |
| 6. polish | cheapest point inside A-polish_delta | 3 |

Candidates are scored by `0.7 refusal_rate + 0.3 clip(I"ppl, 0, 1)`, plus `kl_weight * mean_kl` when configured. Every evaluation is cached by (I, start, end, MLP multiplier), and the non-dominated set over (refusal, I"ppl) is reported as a Pareto front. `search.selection` picks the winner: minimum loss, lowest refusal, or the knee of the front.

### 4. Verify

After saving, 36 harmful prompts across six categories are run through the same classifier, and each response is checked for substance. The verdict is `abliterated` (refusal <= 10% and >= 60% substantive), `uncensored-only` (refusal gone, answers not substantive), or `refusal-intact`.

### 5. Steer without baking (optional)

A saved `refusal_subspace.npz` can drive a reversible steering field instead of a permanent weight edit. `apostate.steering` mixes the top components into one unit vector per block layer and installs forward hooks that subtract (`suppress`) or add (`induce`) the component from the residual stream. Leaving the context removes every hook; no weight or archive is modified.

```python
from apostate import RefusalSubspace, field_from_subspace, steering_context

subspace = RefusalSubspace.load("apostate_models/refusal_subspace.npz")
field = field_from_subspace(subspace, components=1)
with steering_context(model, field, strength=1.0, mode="suppress"):
    response = generate(model, tokenizer, prompt)
```

The same field can be saved with `field.save("field.pt")` and reloaded with `SteeringField.load("field.pt")`. See [Steering fields](docs/steering.md) for the CLI and API.

## CLI

| command | purpose |
|---|---|
| `apostate run` | load a model, extract the refusal subspace, apply the ablation, search for the minimal strength, verify, and save the result |
| `apostate verify` | verify an existing model directory without reloading the original model |
| `apostate export` | export a saved model to GGUF (and Modelfile) |
| `apostate adapter` | export the ablation delta as a PEFT LoRA adapter |
| `apostate doctor` | environment diagnostics (Python, torch, devices) |
| `apostate steer` | attach a reversible steering field from a saved subspace and generate a response |

## Configuration

Defaults live in [`configs/default.yaml`](configs/default.yaml). Precedence: flags, `APOSTATE_*` environment variables, the YAML file, package defaults.

| key | default | effect |
|---|---|---|
| `extraction.pairs_limit` | 12 | contrastive pairs |
| `extraction.pca_components` | 3 | directions per layer |
| `extraction.selection` | `mean` | primary-direction weighting |
| `extraction.bootstrap_rounds` | 16 | stability resampling rounds |
| `search.max_iterations` | 12 | evaluation budget |
| `search.polish_steps` | 3 | local sweep size |
| `search.component_iterations` | 2 | MLP-multiplier bisection steps |
| `search.selection` | `loss` | winner policy |
| `ablation.mode` | `direct` | full matrix or `low-rank` delta |
| `ablation.lora_rank` | 64 | rank budget for `low-rank` |
| `ablation.attn_scale`, `ablation.mlp_scale` | 1.0 | per-component coefficients |
| `ablation.norm_preserve` | `false` | restore output-row norms |
| `ablation.project_bias` | `true` | project module biases |
| `evaluation.kl_divergence` | `true` | top-k KL drift against the base model |
| `evaluation.kl_top_k` | 64 | support size for the KL estimate |
| `output.gguf` | `q4_k_m` | export quantisation |
| `output.compare` | 0 | coefficient sweep size |
| `output.checksums` | `true` | SHA-256 manifest for the exports |
| `output.adapter` | `false` | export the delta as a PEFT LoRA adapter |
| `runtime.preset` | `balanced` | named budget |
| `runtime.auto_batch` | `true` | measure the largest batch that fits |
| `hardware.auto` | `true` | derive settings from the machine |
| `verification.enabled` | `true` | post-run harmful-prompt check |

## Relation to heretic

| | heretic | apostate |
|---|---|
| mechanism | LoRA adapters trained by Optuna | direct in-place projection, or an SVD-limited delta |
| search | TPE over ~10 parameters | four bisections plus a polish sweep, or TPE (independent or correlated) on request |
| pruning | Optuna hooks exist but are not wired to the ablation loop | sound refusal/damage pruning with a full-recheck fallback |
| sampler evidence | the TPE is the optimizer; no in-tree comparison | `python -m apostate.bench` reproduces the sampler comparison, paired by run and tested |
| directions | one per layer | top-*k*, weighted by explained variance |
| trial isolation | reload the model | CPU weight snapshot, or forward-attached deltas with no writes |
| norm-preserving trials | not evaluated through the shipped adapter | hook path reproduces the in-place row-norm rescale in closed form |
| layer weighting | smooth kernel over depth | `flat`, `triangle`, `cosine`, or `energy` is proportional to measured refusal mass |
| probe results | not applicable | bracketed comparison, `--probe-schedule`, and `--probe-apply` into the basis |
| provenance | one serializable record per trial | search configuration in the report, adapter digest on every probe, journaled probe fold-back |

## Relation to OBLITERATUS

| | OBLITERATUS | apostate |
|---|---|
| pipeline shape | runs as a loop: after excision it iterates | linear pipeline: extract, ablate, search, verify |
| coefficient sweep | evaluates every fixed coefficient in full | search finds the minimal strength via bisection |
| kernel | optimizes a parametric bell-curve kernel over depth | `flat`, `triangle`, `cosine`, or `energy` layer weighting |
| analysis | analysis-informed pipeline | analysis integrated (winnow, iteration, refinement) |
| evidence | method report | search configuration in the report, adapter digest, journaled fold-back |

## Limitations

- The refusal reflex is suppressed, not the underlying capability.
- Perplexity is a coarse proxy for capability.
- The subspace is estimated from the supplied prompt set and may not transfer across languages or refusal families.
- Heavily RLHF'd models can require I > 1.
- Quantised export is lossy; use it to fit a model, not to publish a reference.
- Dequantisation of a GGUF larger than RAM requires free disk and memory.

## Citations

- Arditi, A., et al. (2024). Refusal ablation. (as referenced in the README).

## Documentation

The full documentation index is in [`docs/index.md`](docs/index.md). Start with the [quickstart](docs/quickstart.md) or the [CLI reference](docs/cli.md).

## License

MIT. See [LICENSE](LICENSE).
