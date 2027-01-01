# Architecture

Apostate is a pipeline of pure functions over tensors and small dataclasses. The CLI
and the `Apostate` façade only sequence them.

```
config.py       Pydantic v2 settings, YAML/env/flag merge, presets, fingerprinting
hardware.py     detection and the low/mid/high profile
extraction.py   contrastive residuals, per-layer PCA, subspace persistence
steering.py     reversible per-layer steering field, forward hooks, save/load
ablation.py     the projection, target discovery, weight snapshots
optimization.py four bisections plus the polish sweep, Pareto front
evaluation.py   refusal classifier, perplexity, capability, composite loss
verification.py post-run harmful-prompt suite and verdict
quantization.py dequantise → project → requantise, load-time quantisation
export.py       GGUF writing (pure Python), config derivation, Modelfile
ollama.py       local Ollama store, GGUF dequantisation, tokenizer export
hooks.py        extension points
api.py          typed façade
checkpoint.py   atomic stage machine and resume validation
hub.py          model card rendering and Hub upload
chat.py         terminal chat
logging.py      Rich output and structured JSON
utils.py        devices, IO, batching, calibration
```

## Data flow

1. `build_settings` merges flags, environment, YAML and defaults, then applies a
   preset if one was selected.
2. `detect_hardware` measures the machine; `apply_profile` fills unset defaults.
3. `load_model` resolves the source (HF id, directory, or single file), applies the
   device map and dtype, and warns if the model is unlikely to fit.
4. `collect_residuals` captures the residual stream per prompt pair and layer;
   `extract_refusal_subspace` reduces it to per-layer directions.
5. `AdaptiveSearch` bisects (λ, start, end), polishes, and records the Pareto front.
6. `abliterate_model` projects the write matrices in place from a snapshot.
7. `evaluate_model` scores refusal, perplexity and capability.
8. `run_verification` runs the harmful-prompt suite and assigns a verdict.
9. `export` writes GGUF; `write_modelfile` writes the Ollama file; `checksums.sha256`
   and `events.jsonl` record what was produced.
10. Separately from the pipeline, `steering_context` attaches `SteeringField`
    hooks to a loaded model for inference-time suppression or induction; nothing
    is saved and the hooks are removed on exit.

## Invariants

- `λ = 0` is bit-exact.
- Restoring a snapshot is bit-exact (`torch.equal`).
- The residual axis is detected per module, never assumed.
- Quantised weights are never projected in packed space.
- A hook failure never aborts a run.
- The report is written last and atomically.
- A steering context leaves the forward pass unchanged once it exits.

## Hooks

`apostate.hooks` exposes `plan`, `before_load`, `after_load`, `extracted`, `ablated`,
`verified`, `saved`, `exported` and `error`. A failing hook is logged and skipped.
