# Quickstart

One command does the whole run: load, measure, extract, ablate, search, verify,
export.

```bash
pip install apostate-llm
apostate --model Qwen/Qwen2.5-0.5B-Instruct
```

That writes a model directory under `apostate_models/` with the ablated weights,
the metadata, a model card, `apostate_report.json`, and a GGUF export.

## Check what you got

```bash
apostate --model <output_dir> --verify-only
apostate --model <output_dir> --verify-checksums
```

`--verify-only` re-measures the saved model on the same prompts and compares the
numbers with the run report. `--verify-checksums` hashes every artifact against
`checksums.sha256`. Neither one needs the original model.

## Export and run

```bash
apostate --model <output_dir> --export-only --gguf q4_k_m
ollama create my-model -f <output_dir>/Modelfile
ollama run my-model
```

`--export-only` also writes an Ollama `Modelfile` beside the GGUF.

## Before spending compute

```bash
apostate --model <model> --dry-run     # resolved plan, no model load
apostate --model <model> --check       # the plan plus disk and toolchain
apostate --doctor                      # python, torch, devices, presets
```

`--dry-run` is free. `--check` adds environment checks. `--doctor` describes the
machine and exits without touching a checkpoint.

## Know which flag to reach for

`apostate --help` is grouped by phase, so the run flags are one screen and the
kernel-study flags are filed under their own heading. When you want the flat
list — for grep, or because you already know the flag name — use:

```bash
apostate --help-all
```

## Work with an adapter instead of a checkpoint

```bash
# write the delta as a PEFT LoRA adapter
apostate --model <model> --export-adapter

# audit one without loading a model
apostate --verify-adapter <adapter_dir>

# merge it back at a chosen strength
apostate --model <model> --merge-adapter <adapter_dir> --adapter-scale 0.8

# measure what it would do, without writing a merged checkpoint
apostate --model <model> --probe-adapter <adapter_dir> --probe-scales 0.5,0.8,1.0,1.2
```

`--probe-adapter` attaches the adapter as forward hooks, measures scale 0 (the
unedited model) as a baseline, then one row per requested scale, and writes
`apostate/adapter_probe.json`. The base weights never move.

## Reproduce a run

Every run writes its resolved configuration. Point at its report and rerun it:

```bash
apostate --from-report <output_dir>/apostate/apostate_report.json
```

Add `--dry-run` to see what would run first.
