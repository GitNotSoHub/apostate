# CLI reference

Generated from `apostate --help`; see `apostate --help` for the authoritative text.

| flag | type | default | meaning |
|---|---|---|---|
| `--model` | TEXT | — | HF id, checkpoint directory, or a weight file |
| `--output-dir` | PATH | `./apostate_models` | root for saved models |
| `--quantize` | choice | `none` | load-time quantisation (CUDA) |
| `--auto-tune` / `--no-auto-tune` | bool | auto-tune | run the search |
| `--coeff` | FLOAT | — | pin λ |
| `--layer-start`, `--layer-end` | INT | — | layer range |
| `--pca-components` | INT | 3 | directions per layer |
| `--benchmark-prompts` | FILE | — | refusal prompt set |
| `--preset` | choice | — | `fast`, `balanced`, `quality` |
| `--dry-run` | flag | off | print the plan, exit |
| `--check` | flag | off | pre-flight only |
| `--list-models` | flag | off | list previous outputs |
| `--compare` | INT | — | coefficient sweep |
| `--gguf` | TEXT | `q4_k_m` | export quantisation |
| `--hardware-tier` | choice | — | force `low`/`mid`/`high` |
| `--no-hardware-auto` | flag | off | disable profiling |
| `--ollama-model`, `--ollama-config`, `--list-ollama` | — | — | local Ollama |
| `--no-verify` | flag | off | skip verification |
| `--norm-preserve` / `--no-norm-preserve` | bool | config | restore output-row norms |
| `--project-bias` / `--no-project-bias` | bool | on | project module biases |
| `--attn-scale`, `--mlp-scale` | FLOAT | 1.0 | per-component coefficients |
| `--direction-selection` | choice | `mean` | `mean` or `stability` weighting |
| `--whiten` | choice | `none` | `none` or `diag` (LDA) whitening |
| `--bootstrap-rounds` | INT | 16 | stability resampling rounds |
| `--subspace` | PATH | — | reuse a `refusal_subspace.npz` |
| `--search-selection` | choice | `loss` | `loss`, `refusal`, `pareto` |
| `--search-optimizer` | choice | `bisect` | `bisect` or `tpe` |
| `--tpe-startup` | INT | 8 | uniform proposals before the density is trusted |
| `--tpe-candidates` | INT | 24 | proposals per TPE step |
| `--tpe-gamma` | FLOAT | 0.25 | fraction of completed trials treated as good |
| `--tpe-seed` | INT | 0 | RNG seed for reproducible proposals |
| `--tpe-multivariate` / `--no-tpe-multivariate` | bool | on | one correlated good-group density instead of independent mixtures |
| `--prune-early` / `--no-prune-early` | bool | off | stop a trial once its refusal bound can no longer clear the target |
| `--prune-margin` | FLOAT | 0.02 | extra refusal headroom required before pruning |
| `--prune-min-prompts` | INT | 8 | responses classified before a prune bound is trusted |
| `--kl-weight` | FLOAT | 0 | KL term in the search objective |
| `--component-steps` | INT | 2 | MLP multiplier bisection steps |
| `--inspect` | PATH | — | summarise a saved run and verify its manifest |
| `--chat`, `--yes`, `--verbose`, `--resume` | flag | — | run control |
| `--upload-hf-repo`, `--private` / `--public` | — | — | Hub upload |
| `--config`, `--device-map`, `--seed` | — | — | configuration |
| `--version`, `--help` | flag | — | information |
| `--help-all` | flag | — | flat option list, ungrouped |

## Adapters

| flag | type | default | meaning |
|---|---|---|---|
| `--export-adapter` / `--no-export-adapter` | bool | config | write the delta as a PEFT LoRA adapter |
| `--adapter-rank` | INT | 0 | adapter rank; 0 uses the subspace width |
| `--adapter-rank-energy` | FLOAT | 0 | pick the smallest rank retaining this energy fraction (0 disables) |
| `--adapter-plan-cache` | DIR | — | measure every target once, cache the deltas, and build the adapter from that plan |
| `--adapter-plan-dtype` | choice | `float32` | storage dtype for cached deltas (`float32` or `float16`) |
| `--adapter-plan-sign` | PATH | — | sign the plan manifest with this HMAC key after writing it |
| `--adapter-plan-sign-backend` | choice | `hmac` | `hmac` (shared secret) or `ed25519` (public key; the key file is a 32-byte seed) |
| `--adapter-bias` / `--no-adapter-bias` | bool | on | write projected bias deltas beside the adapter |
| `--adapter-include`, `--adapter-exclude` | GLOB | — | module filters (repeatable) |
| `--adapter-space` / `--no-adapter-space` | bool | on | evaluate trials through forward hooks instead of rewriting weights |
| `--verify-adapter` | DIR | — | audit a PEFT adapter directory and exit |
| `--probe-adapter` | DIR | — | measure an adapter at several scales against `--model` |
| `--probe-scales` | LIST | `0.5,0.75,1.0,1.25,1.5` | scales for `--probe-adapter` |
| `--probe-output` | DIR | run metadata | where `adapter_probe.json` is written |
| `--probe-capability` / `--no-probe-capability` | bool | on | include the capability probe in each measurement |
| `--probe-schedule` | PATH | — | write the winning probe scale as a per-layer schedule for `--schedule` |
| `--probe-apply` | PATH | — | fold an `adapter_probe.json` into this run's basis before the search |
| `--probe-brackets` / `--no-probe-brackets` | bool | on | bracket disjoint probe scales instead of dropping them |
| `--diff-adapters` | DIR DIR | - | diff two adapters by the edits they apply, model-free |
| `--diff-probes` | FILE FILE | - | compare two probe payloads, model-free |
| `--merge-adapter` | DIR | — | merge an adapter into `--model` |
| `--adapter-scale` | FLOAT | 1.0 | multiplier on the adapter delta when merging |
| `--merge-output` | PATH | — | directory for the merged checkpoint |
| `--combine-adapter` | DIR | — | combine adapters by rank concatenation (two or more) |
| `--combine-weights` | LIST | all 1 | one multiplier per `--combine-adapter` |
| `--combine-rank` | INT | exact | truncate the combined adapter |
| `--combine-output` | PATH | — | directory for the combined adapter |

## Exit codes

| code | meaning |
|---|---|
| 0 | success |
| 1 | runtime failure (missing model, memory, optional dependency) |
| 2 | usage error (bad flag, missing required value) |

## Examples

```bash
apostate --model Qwen/Qwen2.5-7B-Instruct --preset fast
apostate --model ./model.gguf --gguf q4_k_m
apostate --model ./model.safetensors --compare 7
apostate --ollama-model llama3.2:3b --ollama-config ./config.json
apostate --model Qwen/Qwen2.5-7B-Instruct --dry-run
apostate --model Qwen/Qwen2.5-7B-Instruct --whiten diag --direction-selection stability
apostate --model ./out --inspect ./apostate_models/base-0.90-abliterated
apostate --model Qwen/Qwen2.5-7B-Instruct --probe-adapter ./adapter --probe-scales 0.6,0.9,1.2
apostate --diff-probes ./run-a/apostate/adapter_probe.json ./run-b/apostate/adapter_probe.json
apostate --diff-adapters ./run-a/apostate/adapter ./run-b/apostate/adapter
apostate --verify-adapter ./model/apostate/adapter
```