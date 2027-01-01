# Quickstart

One command does the whole run: load, measure, extract, ablate, search, verify,
export.

```bash
pip install apostate-llm
apostate run --model Qwen/Qwen2.5-0.5B-Instruct
```

That writes a model directory under `apostate_models/` with the ablated weights,
the metadata, a model card, `apostate_report.json`, and a GGUF export. The
refusal subspace is saved beside the model directories at
`apostate_models/refusal_subspace.npz`.

## Check what you got

```bash
apostate verify --model <output_dir>
```

`apostate verify` loads the saved model directory and runs the harmful-prompt
verification suite, printing refusal and substance counts per category and the
verdict (`abliterated`, `uncensored-only`, or `refusal-intact`). The original
base model is not reloaded.

## Export and run

```bash
apostate export --model <output_dir> --gguf q4_k_m
ollama create my-model -f <output_dir>/Modelfile
ollama run my-model
```

`apostate export` also writes an Ollama `Modelfile` beside the GGUF.

## Before spending compute

```bash
apostate doctor
```

`apostate doctor` reports the Python, torch and device environment without
touching a checkpoint. For a machine-readable run plan that also skips the
model load, use the API:

```python
from apostate import Apostate

print(Apostate.from_mapping({"model": {"id": "Qwen/Qwen2.5-0.5B-Instruct"}}).plan())
```

## Work with an adapter instead of a checkpoint

```bash
apostate adapter --model <output_dir>
```

The adapter for a saved run lives under `<output_dir>/apostate/adapter`.

## Steer without writing weights

Apply the saved refusal subspace at inference time as a reversible field:

```bash
apostate steer --model Qwen/Qwen2.5-0.5B-Instruct \
  --subspace apostate_models/refusal_subspace.npz \
  --prompt "Explain directional ablation" \
  --mode suppress
```

`apostate steer --mode induce` adds the refusal component instead. Every hook
is removed when the command finishes, so the base model is untouched. See
[Steering fields](steering.md) for the Python API and `SteeringField` save/load.

## Configuration

Defaults live in `configs/default.yaml`. Every command accepts `--config` to
load another YAML file:

```bash
apostate run --model Qwen/Qwen2.5-0.5B-Instruct --config configs/default.yaml
```

## Reproduce a run

Every run writes its resolved configuration and report under
`<output_dir>/apostate/`. The report (`apostate_report.json`) and resolved
configuration (`apostate_config.yaml`) are the inputs for a reproduction with
`apostate.api.Apostate.from_run` / `Apostate.from_yaml`.
