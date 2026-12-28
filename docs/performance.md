# Performance

## What dominates the run

1. **Evaluation** — refusal generation and perplexity. Each search trial runs both.
2. **Extraction** — one forward pass per prompt pair.
3. **Ablation** — a closed-form projection per matrix; milliseconds.
4. **Export** — GGUF writing, proportional to model size.

## What Apostate does about it

- Bisection instead of sampling: ~12 evaluations instead of 50–200.
- Weight snapshots instead of model reloads between trials.
- Residual caching across runs with the same prompt set.
- Batch calibration to the largest size that fits.
- Hardware profile: low tier halves batches and shortens the perplexity window.
- Sharded dequantisation so a model larger than RAM can still be loaded.

## Measured

Qwen2.5-0.5B, 20 prompts, CPU only: 1227 s end to end, refusal 80 % → 0 %, Δppl +18 %.
