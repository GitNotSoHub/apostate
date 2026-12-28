# Low-rank edits

`ablation.mode: low-rank` changes how the projected matrix is written. It does
not change the refusal subspace or the search.

## What it does

The exact projection produces a delta:

```text
ΔW = W_projected − W
```

The low-rank path factors that delta through a truncated SVD:

```text
ΔW ≈ U_k · diag(S_k) · V_kᵀ
W' = W + ΔW
```

with `k = ablation.lora_rank`. Every edited matrix therefore carries at most
`k` independent directions of change instead of a dense update.

## Why

- **A bounded edit.** The rank is a hard budget. A dense projection on a
  heavily RLHF'd model can move a matrix far more than intended; truncation
  makes the size of the edit explicit and inspectable.
- **A measurable loss.** The report records, per module, the fraction of the
  delta's Frobenius norm retained (`energy`). `energy = 1.0` means the rank
  budget was not binding.
- **A smaller working set.** The randomized SVD costs two matrix products per
  target and never materialises a second full-precision copy of the model.

## Configuration

```yaml
ablation:
  mode: low-rank
  lora_rank: 64
```

```bash
apostate --model Qwen/Qwen2.5-7B-Instruct --ablation-mode low-rank --lora-rank 64
```

The default mode is `direct`; existing runs are unchanged unless the flag or
the config key is set.

## Reading the report

`apostate/apostate_report.json` carries the mode and rank at the top level and
per target:

```json
{
  "mode": "low-rank",
  "rank": 64,
  "targets": [
    {"module": "layers.12.attn.o_proj", "rank": 64, "energy": 0.9987, ...}
  ]
}
```

If the mean `energy` is below roughly `0.95`, the rank budget is truncating a
meaningful part of the edit. Raise `lora_rank` or use `direct`. The search is
unaffected either way; it still optimises `(λ, layer_start, layer_end)`.

## Limits

- Requires floating-point weights. Quantized checkpoints use the
  dequantize → project → requantize path, where the rank budget would be
  applied to packed bytes; Apostate refuses that combination instead of
  producing a silently wrong matrix.
- The truncation is deterministic only up to the randomized solver's seed.
  Apostate does not seed it separately; `torch`'s global seed applies. The
  energy number is the check that matters.
- This is not LoRA training. No adapter is trained, no optimizer runs, and no
  gradient is computed. It is a factored projection.
