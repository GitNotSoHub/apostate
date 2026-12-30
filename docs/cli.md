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
| `apostate doctor` | `--config` (optional) | environment diagnostics (Python, torch, devices) |

## Global options

| option | meaning |
|---|---|
| `--version` | print the version and exit |
| `--help` | show help and exit |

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
apostate doctor
```
