# CLI reference

The CLI is a command group. `apostate --help` lists the subcommands; the
authoritative text is the built-in help.

## Commands

| command | options | purpose |
|---|---|---|
| `apostate run` | `--model` (required), `--config` (optional) | load a model, extract the refusal subspace, apply the ablation, search for the minimal strength, verify, and save |
| `apostate verify` | `--model` (required), `--config` (optional) | verify an existing model directory without reloading the original model |
| `apostate export` | `--model` (required), `--gguf` (optional), `--config` (optional) | export a saved model to GGUF (and Modelfile) |
| `apostate adapter` | `--model` (required), `--config` (optional) | export the ablation delta as a PEFT LoRA adapter (reads `<model>/<metadata_dir>/adapter`) |
| `apostate steer` | `--model` (required), `--subspace` (required), `--prompt` (required), `--strength`, `--components`, `--layer`, `--mode`, `--max-new-tokens`, `--config` (optional) | attach a reversible steering field derived from a saved refusal subspace and generate one response |
| `apostate doctor` | `--config` (optional) | environment diagnostics (Python, torch, devices) |

## Global options

| option | meaning |
|---|---|
| `--version` | print the version and exit |
| `--help` | show help and exit |

## `steer`

`apostate steer` loads a base model and a saved `refusal_subspace.npz`, builds
a per-layer `SteeringField` with `field_from_subspace`, installs the hooks for
the duration of one generation, then removes them. Nothing is written to disk
and the base weights are never modified.

| option | default | meaning |
|---|---|---|
| `--model` | required | Hugging Face id or checkpoint directory |
| `--subspace` | required | refusal subspace archive |
| `--prompt` | required | prompt to generate from |
| `--strength` | `1.0` | scalar applied to the projection |
| `--components` | `1` | number of subspace components mixed per layer |
| `--layer` | all | restrict steering to a block index (repeatable) |
| `--mode` | `suppress` | `suppress` subtracts the component; `induce` adds it |
| `--max-new-tokens` | `64` | generation length |
| `--config` | none | YAML configuration file |

## `export --gguf`

Optional quantisation for the GGUF. Defaults to the configured `output.gguf`.
Choices: `none`, `f32`, `f16`, `bf16`, `q2_k`, `q3_k_s`, `q3_k_m`, `q3_k_l`,
`q4_0`, `q4_1`, `q4_k_s`, `q4_k_m`, `q5_0`, `q5_1`, `q5_k_s`, `q5_k_m`,
`q6_k`, `q8_0`.

## Exit codes

| code | meaning |
|---|---|
| 0 | success |
| 1 | runtime failure (missing model, memory, optional dependency) |
| 2 | usage error (bad option, missing required option) |

## Examples

```bash
apostate run --model Qwen/Qwen2.5-7B-Instruct
apostate verify --model ./apostate_models/base-0.90-abliterated
apostate export --model ./out --gguf q4_k_m
apostate adapter --model ./out
apostate steer --model Qwen/Qwen2.5-7B-Instruct --subspace apostate_models/refusal_subspace.npz --prompt "Hello"
apostate doctor
```
