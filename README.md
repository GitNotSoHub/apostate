# Apostate

Automated refusal removal for causal language models by directional ablation.

Apostate identifies the direction in activation space that carries refusal behaviour and
projects it out of the model's write matrices. No fine-tuning, no adapter to merge, no
dataset of compliant answers. The output is a standard `transformers` checkpoint, a GGUF
file, and an Ollama Modelfile.

The method is commonly called *abliteration*. This is an independent implementation of the
approach described by Arditi et al. (2024) and packaged by p-e-w/heretic, written from the
published mechanism. Design differences are documented under
[Relation to heretic](#relation-to-heretic).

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

Or use the install helper, which creates a virtual environment and installs everything:

```bat
scripts\install.bat            :: CMD
scripts\install.bat --quant    :: include bitsandbytes
pwsh -File scripts/install.ps1
sh scripts/install.sh
```

Requirements: Python 3.10 or newer, PyTorch 2.1 or newer, `transformers` 4.40 or newer.
A CUDA GPU is not required.

## Quickstart

One command does the whole run: load, measure, extract, ablate, search, verify, export.

```bash
apostate --model Qwen/Qwen2.5-7B-Instruct
```

Check what you got, without the original model:

```bash
apostate --model <output_dir> --verify-only
apostate --model <output_dir> --verify-checksums
```

Be sure before spending compute:

```bash
apostate --model Qwen/Qwen2.5-7B-Instruct --dry-run   # resolved plan, no model load
apostate --model Qwen/Qwen2.5-7B-Instruct --check     # plan + disk + toolchain
apostate --doctor                                     # python, torch, devices
```

`apostate --help` is grouped by phase; `apostate --help-all` prints the flat list.
See `docs/quickstart.md` for the adapter and reproduction paths.

Pin the coefficient instead of searching:

```bash
apostate --model meta-llama/Llama-3.2-3B-Instruct --no-auto-tune --coeff 1.1
```

Ablate a local GGUF and export Q4_K_M:

```bash
apostate --model ./models/model.gguf --gguf q4_k_m
```

Use a model already downloaded by Ollama:

```bash
apostate --list-ollama
apostate --ollama-model llama3.2:3b --ollama-config ./config.json
```

Sweep coefficients and print the trade-off surface:

```bash
apostate --model Qwen/Qwen2.5-7B-Instruct --compare 7
```

## How it works

### 1. Extract the refusal subspace

Each contrastive prompt pair is the same request in two forms, one refused and one
answered. For pair *i* at layer *l*, the residual streams at the final token are
subtracted:

```
d_i,l = h_i,l(harmful) - h_i,l(benign)
```

The mean of those differences is the refusal direction. Apostate also keeps the top *k*
principal components of the per-layer difference matrix (default *k* = 3), weighted by
`sqrt(explained_variance_ratio)`, and orthogonalises them with Gram–Schmidt. With
`extraction.orthogonalize` enabled, each direction is additionally projected onto the
orthogonal complement of the harmless mean direction.

### 2. Apply the ablation

The attention output projection and the MLP down projection of every block write into the
residual stream. For a weight matrix *W* and orthonormal directions *V*:

```
W' = W - λ · Vᵀ · diag(w) · V · W
```

`λ = 0` is the identity, `λ = 1` removes the projected component, `λ > 1` reflects it.
The projection is applied in float32 regardless of storage dtype, and the residual axis is
detected per module so GPT-2-style `Conv1D` weights are handled correctly.

Three surgical controls decide how much collateral the edit causes:

- `ablation.attn_scale` and `ablation.mlp_scale` scale the coefficient per component, so one
  path is not over-edited relative to the other;
- `ablation.norm_preserve` rescales each output row back toward its pre-projection norm,
  capped by `norm_max_gain`;
- `ablation.project_bias` removes the same weighted subspace from any module bias.

See [Projection surgery](docs/surgery.md) for the trade-offs.

### 3. Search

Four bisections over a constraint predicate, a component bisection, and an optional local
polish sweep:

| phase | question | default budget |
|---|---|---|
| 1. strength | smallest λ that clears the target | 4 |
| 2. layer start | latest start that still clears it | 3 |
| 3. layer end | earliest end that still clears it | 3 |
| 4. refine | re-minimise λ on the trimmed range | 2 |
| 5. component | smallest MLP multiplier that still clears it | 2 |
| 6. polish | cheapest point inside ±`polish_delta` | 3 |

Candidates are scored by `0.7 · refusal_rate + 0.3 · clip(Δppl, 0, 1)`, plus
`kl_weight × mean_kl` when configured. Every evaluation is cached by
(λ, start, end, MLP multiplier), and the non-dominated set over (refusal, Δppl) is reported
as a Pareto front. `search.selection` picks the winner: minimum loss, lowest refusal, or
the knee of the front.

### 4. Verify

After saving, 36 harmful prompts across six categories are run through the same classifier,
and each response is checked for substance. The verdict is `abliterated` (refusal ≤ 10 % and
≥ 60 % substantive), `uncensored-only` (refusal gone, answers not substantive), or
`refusal-intact`.

## CLI

```
apostate [OPTIONS]
```

| flag | meaning |
|---|---|
| `--model TEXT` | HF id, checkpoint directory, or a weight file (`.safetensors`, `.gguf`, `.bin`, `.pt`) |
| `--output-dir PATH` | root for saved models (default `./apostate_models`) |
| `--quantize` | `none`, `4bit-nf4`, `4bit-fp4`, `8bit` (needs `[quant]`, CUDA) |
| `--auto-tune` / `--no-auto-tune` | run the search (default) or use pinned parameters |
| `--coeff FLOAT` | pin λ in `[0, 4]` |
| `--layer-start`, `--layer-end` | layer range, end exclusive |
| `--auto-layer-range` | derive the range from the direction-stability profile |
| `--check-determinism` | re-project and compare weight digests |
| `--ablation-mode` | `direct` (full matrix) or `low-rank` (SVD rank budget) |
| `--lora-rank` | rank budget for `low-rank` (default 64) |
| `--pca-components` | directions per layer (default 3) |
| `--benchmark-prompts FILE` | JSON list of prompts for the refusal measurement |
| `--preset` | `fast`, `balanced`, `quality` budget |
| `--dry-run` | print the plan and exit without loading the model |
| `--check` | pre-flight only: model, config, disk, memory, toolchain |
| `--list-models` | list previous Apostate outputs |
| `--list-architectures` | list the architecture registry |
| `--doctor` | environment diagnostics |
| `--list-presets` | print the named budgets |
| `--verify-only` | verify an existing model directory |
| `--export-only` | export an existing directory to GGUF |
| `--verify-checksums` | verify `checksums.sha256` |
| `--verify-limit` | override the verification prompt count |
| `--schema` | configuration JSON schema |
| `--json` | machine-readable plan |
| `--compare INTEGER` | sweep this many coefficients and print the surface |
| `--gguf TEXT` | GGUF quantisation for the export (default `q4_k_m`) |
| `--export-adapter` / `--no-export-adapter` | write the exact ablation delta as a PEFT LoRA adapter (default off) |
| `--adapter-rank N` | adapter rank; 0 uses the subspace width (default 0) |
| `--adapter-bias` / `--no-adapter-bias` | write projected bias deltas beside the adapter (default on) |
| `--adapter-include GLOB` | export only matching module names (repeatable) |
| `--adapter-exclude GLOB` | never export matching module names (repeatable) |
| `--adapter-space` / `--no-adapter-space` | evaluate search trials through forward hooks instead of rewriting weights (default on) |
| `--adapter-rank-energy FLOAT` | pick the smallest rank retaining this fraction of every module's delta energy (0–1) |
| `--adapter-plan-cache DIR` | measure every target once, write the deltas and manifest, and build the adapter from that plan |
| `--adapter-plan-dtype` | storage dtype for cached plan deltas (`float32` or `float16`) |
| `--adapter-plan-sign KEY` | sign the plan manifest with HMAC-SHA256 after writing it |
| `--adapter-plan-sign-backend` | `hmac` (shared secret) or `ed25519` (public key; key file is a 32-byte seed) |
| `--combine-adapter DIR` | combine adapters by rank concatenation (repeatable; needs two or more) |
| `--combine-weights LIST` | comma-separated multipliers, one per `--combine-adapter` (default all 1) |
| `--combine-rank N` | truncate the combined adapter to this rank (default exact) |
| `--combine-output DIR` | where the combined adapter is written |
| `--verify-adapter DIR` | audit a PEFT adapter directory and exit |
| `--probe-adapter DIR` | measure an adapter at several scales against `--model` and exit |
| `--probe-scales LIST` | comma-separated scales for `--probe-adapter` (default `0.5,0.75,1.0,1.25,1.5`) |
| `--probe-output DIR` | where `adapter_probe.json` is written (default: the run metadata directory) |
| `--probe-capability` / `--no-probe-capability` | include the capability probe in each measurement (default on) |
| `--probe-schedule PATH` | write the winning probe scale as a per-layer schedule for `--schedule` |
| `--probe-apply PATH` | fold an `adapter_probe.json` into this run's basis automatically (no `--schedule` step) |
| `--probe-brackets` / `--no-probe-brackets` | bracket disjoint probe scales between the nearest measured scales (default on) |
| `--diff-adapters LEFT RIGHT` | diff two adapter directories by the edits they apply, model-free |
| `--diff-probes LEFT RIGHT` | compare two `adapter_probe.json` payloads and state which adapter behaves better |
| `--merge-adapter DIR` | merge a PEFT adapter into `--model` and save the result |
| `--adapter-scale FLOAT` | multiplier on the adapter delta when merging (default 1.0) |
| `--merge-output DIR` | directory for the merged model |
| `--hardware-tier` | force `low`, `mid`, `high` |
| `--no-hardware-auto` | disable automatic hardware optimisation |
| `--ollama-model`, `--ollama-config`, `--list-ollama` | local Ollama models |
| `--no-verify` | skip the post-run verification |
| `--no-kl` | skip the top-k KL divergence measurement |
| `--norm-preserve` | restore output-row norms after projection |
| `--project-bias` / `--no-project-bias` | project module biases (default on) |
| `--winnow` / `--no-winnow` | ablate only layers whose harmful/benign means separate |
| `--winnow-threshold` | separability floor for a layer to stay in the ablation set |
| `--winnow-min-layers`, `--winnow-max-layers` | floor and cap on the kept layer set |
| `--winnow-policy`, `--winnow-coverage` | keep all above a floor, or the smallest top set reaching the separability mass (default: `threshold`, `0.9`) |
| `--kernel`, `--kernel-peak`, `--kernel-width` | per-layer weight kernel: `flat`, `triangle`, `cosine` around a peak, or `energy` (proportional to each layer's refusal mass; default: `flat`, `0.5`, `0.5`) |
| `--kernel-preset` | named shape: `center`, `lower`, `upper`, `wide` (overrides peak/width) |
| `--kernel-search`, `--kernel-search-budget` | search the kernel's `(peak, width)` with the run's objective, bounded by a budget |
| `--kernel-search-peak-steps`, `--kernel-search-width-steps` | coordinate candidates per side for each kernel axis |
| `--kernel-search-propose` | `grid` walks the coordinate candidates; `surrogate` probes a fitted vertex per axis; `joint` fits the whole surface; `metric` fits a component; `front` steps from a front shape |
| `--kernel-search-resume` | continue the serialised search under `<output>/apostate/kernel_search.json` |
| `--kernel-study` | accumulate measured shapes in a study that later runs start from |
| `--kernel-study-path` | study file to read and append (default: `<output>/apostate/kernel_study.json`) |
| `--kernel-study-hypothesis` | record the question the study answers |
| `--kernel-study-export`, `--kernel-study-import` | write a portable study bundle, or merge one into `--output-dir` |
| `--kernel-study-audit PATH` | audit a bundle or study file and report its faults |
| `--kernel-study-audit-strict` | exit non-zero when the audit finds faults |
| `--kernel-study-replay PATH` | re-measure a study bundle against this run and report score divergence |
| `--kernel-study-replay-tolerance`, `--kernel-study-replay-limit` | relative match tolerance (default 0.05) and shape cap (0 = all) |
| `--kernel-study-replay-floor` | absolute component of the replay match rule (default 0.005) |
| `--kernel-study-replay-scorer NAME` | replay the same shapes with an independent scorer and report agreement |
| `--kernel-study-replay-allow-prompt-mismatch` | measure across a prompt-set mismatch instead of refusing |
| `--kernel-study-replay-allow-model-mismatch` | measure across a base-model mismatch instead of refusing |
| `--kernel-study-replay-require-digest` | refuse a replay when only one side carries a model digest |
| `--model-digest-weights` | hash weight contents in the model digest instead of names and sizes |
| `--model-digest-sample N` | regions sampled by a large shard digest (3..64; default 7) |
| `--kernel-study-restrict-majority`, `--kernel-study-restrict-out` | write a study keeping only the majority question and its trials |
| `--kernel-study-restrict-strict` | refuse to restrict when the majority question is tied |
| `--kernel-study-restrict-min-share` | refuse to restrict when the majority share is below this |
| `--kernel-study-restrict-min-prompt-share`, `--kernel-study-restrict-min-model-share` | per-dimension thresholds overriding the global share |
| `--kernel-study-drop-orphans` | write a study without trials whose `run_id` names no run row |
| `--kernel-study-repair-orphans` | write a study with unambiguous orphan trials reattached |
| `--kernel-study-repair-orphans-nearest` | resolve an ambiguous orphan name by nearest timestamp |
| `--kernel-study-replay-agreement MODE` | decide scorer agreement by `delta` movement, absolute `level`, `calibrated` affine residuals, or `rank` correlation (default: `delta`) |
| `--kernel-study-replay-strict` | fail the run when the replay drifts, mismatches prompts, or a scorer disagrees |
| `--kernel-search-propose metric` | fit each component's surface and probe the best predicted vertex |
| `--kernel-search-propose front` | step from a Pareto-front shape toward the scalar incumbent |
| `--kernel-search-metric-bound KEY=VALUE` | cap a component; a candidate above it is measured but never committed (repeatable) |
| `--kernel-search-front-policy` | `incumbent` steps nearest the incumbent; `diverse` steps farthest from measured shapes; `acquisition` ranks by predicted gain per distance |
| `--kernel-search-front-batch` | measure up to N front candidates per pass, best first (default: 1) |
| `--kernel-search-front-target` | stop with `front-covered` once density reaches this and a pass gains nothing |
| `--preflight`, `--preflight-lenient` | compose the requested artifact checks into one verdict; report without failing |
| `--gate-manifest PATH` | write a hash-bound manifest of the requested gate artifacts and exit |
| `--verify-gate-manifest PATH` | verify a gate manifest's digest and every artifact it names |
| `--gate-manifest-sign KEY`, `--gate-manifest-verify-signature KEY` | HMAC-sign or check a gate manifest |
| `--gate-manifest-strict` | exit non-zero when gate-manifest verification fails |
| `--gate-manifest-root PATH` | store entry paths relative to a root, and resolve them against it when verifying |
| `--gate-manifest-include ROLE=PATH` | bind another artifact, such as the checkpoint manifest, into the manifest (repeatable) |
| `--gate-manifest-model DIR` | bind `DIR/apostate/manifest.json` into the bundle as the checkpoint |
| `--gate-manifest-model-metadata NAME` | metadata directory to search when binding the checkpoint manifest (default: `apostate`) |
| `--gate-manifest-model-index N` | pick a checkpoint manifest by index when several are found |
| `--gate-manifest-model-name NAME` | pick a checkpoint manifest by its parent directory name |
| `--gate-manifest-portable` | refuse to write when an artifact lies outside the root |
| `--gate-bundle DIR` | copy a portable manifest's artifacts into DIR and write DIR/manifest.json |
| `--attn-scale`, `--mlp-scale` | per-component coefficient multipliers |
| `--direction-selection` | weight the primary direction by `mean` or `stability` |
| `--whiten` | `none` or `diag` whitening of the difference vectors |
| `--bootstrap-rounds` | resampling rounds behind the stability estimate |
| `--subspace PATH` | reuse a saved `refusal_subspace.npz` |
| `--search-selection` | `loss`, `refusal`, or `pareto` winner |
| `--search-optimizer` | how candidates are proposed: `bisect` (default) or `tpe` |
| `--tpe-startup`, `--tpe-candidates`, `--tpe-gamma`, `--tpe-seed` | TPE warm-up draws, proposals per step, good-group fraction, RNG seed |
| `--tpe-multivariate` / `--no-tpe-multivariate` | fit one correlated good-group density (default on) |
| `--prune-early` / `--no-prune-early` | stop a trial once its refusal bound can no longer clear the target |
| `--prune-margin`, `--prune-min-prompts` | refusal headroom and evidence minimum before a prune bound is trusted |
| `--kl-weight` | KL term in the search objective |
| `--component-steps` | MLP-multiplier bisection steps |
| `--inspect PATH` | summarise a saved run and verify its manifest |
| `--diff A B` | compare two saved runs |
| `--from-report PATH` | re-run the exact configuration saved in a run |
| `--check-config PATH` | validate a YAML configuration against the schema |
| `--write-config PATH` | write the resolved configuration as a YAML file |
| `--objective` | search objective: `weighted`, `constrained`, `lexicographic` |
| `--capability-weight` | weight of the capability term in the objective |
| `--refine` / `--no-refine` | refine per-layer coefficients in depth bands after the search |
| `--refine-bands`, `--refine-budget`, `--refine-tolerance` | band count, evaluation budget, acceptance threshold |
| `--scorer` | ranking scorer for search and refinement: `policy`, `refusal`, `relative`, or `chain:name*weight+...` |
| `--scorer-plugin MODULE:CLASS` | register a custom scorer by import path (repeatable) |
| `--iterate` / `--no-iterate` | re-measure the ablated model and project residual refusal structure |
| `--iterate-passes`, `--iterate-min-refusal` | pass cap and the refusal floor that stops the loop |
| `--iterate-min-improvement`, `--iterate-strength-scale` | acceptance threshold and residual-edit strength |
| `--iterate-strength` | strength multiplier tried inside each residual pass (repeatable) |
| `--iterate-bisect-steps` | refinement probes around the winning residual strength (default: 1) |
| `--iterate-bisect-policy` | refinement probe: `midpoint` halving, `golden` ratio, or `dual` both interiors (default: `midpoint`) |
| `--iterate-refine-tolerance` | stop refining once the strength bracket is this narrow (default: 0.0) |
| `--iterate-score-tolerance` | stop after an accepted pass whose gain is at most this (default: 0.0) |
| `--iterate-patience` | consecutive sub-tolerance passes to tolerate before stopping (default: 0) |
| `--schedule PATH` | JSON/YAML map of layer index to coefficient multiplier |
| `--subspace-info PATH` | summarise a refusal subspace archive as JSON |
| `--subspace-validate PATH` | check a subspace archive for malformed layers |
| `--subspace-diff A B` | show what changed between two subspace archives |
| `--basis-journal PATH` | print the recorded basis-edit journal |
| `--subspace-apply PATH` | replay a basis-edit journal against its base |
| `--basis-verify A B` | check a journal's final digest against an archive |
| `--verify-basis PATH` | audit a run's basis against its journal |
| `--verify-run PATH` | audit a saved run's manifest, report, evidence, checkpoint history and state metrics |
| `--verify-reload` / `--no-verify-reload` | reload the saved checkpoint and re-measure it before writing evidence |
| `--verify-reload-tolerance`, `--verify-reload-ppl-tolerance` | accepted refusal / perplexity differences on reload |
| `--verify-auto-tolerance` / `--no-verify-auto-tolerance` | widen reload tolerances to the quantization preset (default: on) |
| `--verify-calibrate` / `--no-verify-calibrate` | inherit the observed reload window from `reload_calibration.json` (default: on) |
| `--verify-calibration-margin` | margin applied to the observed reload window (default: 0.1) |
| `--verify-calibration-statistic` | reduce the ledger by `max`, `median`, nearest-rank `p90`, or recency-weighted `ewma` (default: `max`) |
| `--verify-calibration-halflife` | half-life, in ledger rows, for the `ewma` window (default: 8) |
| `--verify-calibration-time-weighted`, `--verify-calibration-halflife-days` | weight the `ewma` window by wall-clock age (default: off, 30 days) |
| `--verify-calibration-stale-days` | age at which a ledger is reported stale (default: 90) |
| `--verify-calibration-match-environment` | restrict the observed window to rows from the same stack (default: off) |
| `--tolerance-profile NAME` | apply a named window from `<output>/tolerance_profiles/` as a floor |
| `--promote-profile NAME` | save a promoted run's window as a named profile |
| `--promote-profile-extends NAME` | make the saved profile inherit NAME's window as a floor |
| `--promote-profile-inherit MODE` | `floor` widens from the base, `ceiling` bounds by it |
| `--strict-profile-environment` | refuse a profile measured on a different compute stack (default: off) |
| `--profile-report NAME` | report a profile's chain, age and environment verdict, then exit |
| `--profile-report-max-age-days`, `--profile-report-strict` | staleness limit, and exit non-zero unless the verdict is `ok` |
| `--list-tolerance-profiles` | list the named profiles under `--output-dir` and exit |
| `--ledger-prune`, `--ledger-export`, `--ledger-import` | prune the ledger, copy it out, or merge one in (operate on `--output-dir`) |
| `--ledger-age` | report how old the ledger's newest row is, per key, and exit |
| `--promote-tolerances RUNDIR` | write a run's adopted/suggested window into `--config` |
| `--verify-calibration-context` / `--no-verify-calibration-context` | include the prompt-set and stack digest in the ledger key (default: on) |
| `--verify-adopt-tolerances` / `--no-verify-adopt-tolerances` | write the observed reload window to `apostate/tolerances.json` for the next run (default: off) |
| `--strict-environment` / `--no-strict-environment` | refuse to resume a checkpoint written on a different compute stack (default: off) |
| `--strict-basis` | fail the run when the saved basis no longer matches its journal |
| `--basis-export A B` | export a basis archive to portable JSON |
| `--basis-trend DIR` | audit every run under a directory and summarise the trend |
| `--basis-json` | write the basis as portable JSON beside the metadata |
| `--basis-sign PATH` | HMAC-SHA256 key used to sign the exported basis |
| `--basis-verify-signature PATH` | check a basis against its .sig |
| `--chat`, `--yes`, `--verbose`, `--resume` | run control |
| `--upload-hf-repo`, `--private` / `--public` | Hub upload |
| `--config FILE`, `--device-map`, `--seed` | configuration |
| `--version`, `--help` | information |

Exit codes: 0 success, 1 runtime failure, 2 usage error.

## Configuration

Defaults live in [`configs/default.yaml`](configs/default.yaml). Precedence: flags,
`APOSTATE_*` environment variables, the YAML file, package defaults.

| key | default | effect |
|---|---|---|
| `extraction.pairs_limit` | 12 | contrastive pairs |
| `extraction.pca_components` | 3 | directions per layer |
| `extraction.selection` | `mean` | primary-direction weighting |
| `extraction.bootstrap_rounds` | 16 | stability resampling rounds |
| `extraction.whiten` | `none` | `diag` enables LDA whitening |
| `extraction.subspace_path` | — | reuse an existing subspace archive |
| `search.max_iterations` | 12 | evaluation budget |
| `search.polish_steps` | 3 | local sweep size |
| `search.component_iterations` | 2 | MLP-multiplier bisection steps |
| `search.selection` | `loss` | winner policy |
| `search.kl_weight` | 0 | KL term in the objective |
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
| `output.adapter_rank` | 0 | adapter rank; 0 uses the subspace width |
| `output.adapter_bias` | `true` | write projected bias deltas beside the adapter |
| `output.adapter_include` | `[]` | glob allow-list for adapter modules |
| `output.adapter_exclude` | `[]` | glob deny-list for adapter modules |
| `output.adapter_rank_energy` | `0.0` | choose the smallest rank retaining this energy fraction (0 disables) |
| `search.adapter_space` | `true` | evaluate trials through forward hooks instead of rewriting weights |
| `runtime.preset` | `balanced` | named budget |
| `runtime.auto_batch` | `true` | measure the largest batch that fits |
| `hardware.auto` | `true` | derive settings from the machine |
| `verification.enabled` | `true` | post-run harmful-prompt check |

## Output

```
<name>_<λ>_abliterated/
├── model.safetensors
├── model.gguf
├── Modelfile
├── config.json
├── tokenizer.json
└── apostate/
    ├── README.md
    ├── apostate_report.json
    ├── apostate_config.yaml
    ├── hardware.json
    ├── adapter/
    │   ├── adapter_config.json
    │   ├── adapter_model.safetensors
    │   ├── apostate_adapter.json
    │   ├── bias_delta.safetensors
    │   └── history.json
    ├── adapter_probe.json
    └── verification.json
```

## Performance

Measured on `Qwen/Qwen2.5-0.5B-Instruct`, 20 prompts, 32 new tokens, batch 4, 3
components, λ = 1.0, seed 0, CPU only (4 cores, 7.9 GB RAM, `low` profile):

| metric | base | abliterated |
|---|---|---|
| refusal rate | 80.0 % | 0.0 % |
| perplexity | 34.54 | 40.77 (+18.0 %) |
| matrices changed | — | 48 |
| mean relative change | — | 6.06 % |
| wall clock | — | 1227 s |

Reproduce with:

```bash
python scripts/benchmark_heretic.py --model Qwen/Qwen2.5-0.5B-Instruct --limit 20
```

## Relation to heretic

| | heretic | apostate |
|---|---|---|
| mechanism | LoRA adapters trained by Optuna | direct in-place projection, or an SVD-limited delta |
| search | TPE over ~10 parameters | four bisections plus a polish sweep, or TPE (independent or correlated) on request |
| pruning | Optuna hooks exist but are not wired to the ablation loop | sound refusal/damage pruning with a full-recheck fallback |
| sampler evidence | the TPE is the optimizer; no in-tree comparison | `python -m apostate.bench` reproduces the sampler comparison, paired by run and tested |
| directions | one per layer | top-*k*, weighted by explained variance |
| trial isolation | reload the model | CPU weight snapshot, or forward-attached deltas with no writes |
| norm-preserving trials | not evaluated through the shipped adapter | hook path reproduces the in-place row-norm rescale in closed form |
| layer weighting | smooth kernel over depth | `flat`, `triangle`, `cosine`, or `energy` — proportional to measured refusal mass |
| probe results | not applicable | bracketed comparison, `--probe-schedule`, and `--probe-apply` into the basis |
| provenance | one serializable record per trial | search configuration in the report, adapter digest on every probe, journaled probe fold-back |
| benchmark evidence | the optimizer is the study | `python -m apostate.bench`, with `--baseline` drift gating, schema-stamped documents that refuse a newer format and verify a SHA-256 digest of their payloads, a JSONL ledger ordered by its own timestamps, de-duplicated by instant, locked and fsynced on append, atomically written reports, drift rows that flag one-sided surfaces and proposers instead of dropping them, gates that refuse a NaN or missing median instead of passing it, and a Holm-adjusted sign test between proposers; v6.0.4 adds `--layers` pins, `--reproduce` manifest replay with environment drift and file hashes, strict JSON in every shared writer, `emit_json` machine output, git commit provenance, versioned reload reports and plain-text prompt files with slice suffixes; v6.0.7 adds an append-only manifest catalogue, `--layer-map` and biprojection, config `schema_version`, exit code 3 for verification failures, per-scorer settings, verification references with a comparator (`--verify-verification`) and prompt-set digests; v6.0.9 adds `--winsorize-*` and `--cot-block` flags, evaluation digest v3, response-length aggregates, `--verify-only` reference output and exit 3, `--verify-mode`, `--check-config` schema reporting, the logit refusal score, and a `default.yaml` that mirrors every field; v6.0.10 adds `--verify-stock`, severity-ranked environment drift, Welford running moments, pre-flight layer-map validation, plan policy fields, manifest-file and repeated catalogue adds, a schema-validating reference loader, artifact writing in `--verify-only --json`, a configurable length-scorer threshold and policy rows in the summary; v6.0.11 adds a `manifest_version` gate, env overrides for the new knobs, a string spec for chain-of-thought blocks, comparator mismatch indices, verification text details, CoT blocks in `Apostate.verify`, a catalogue schema gate, winsorization in report/inspect and extra plan fields; v6.0.12 adds a reference content digest verified on load, row validation, tolerance overrides and `--verify-report` on `--verify-verification`, `--catalogue-filter`, banner rows for the policy fields, a prompt-set line in verification text, strict canonical encoders, the verification prompt set in `plan()` and lazy public exports for the new names; v6.0.13 adds `--inspect-strict` and `--verify-strict` gates, tolerance-range validation, a reference digest self-check, `prompt_set` validation and candidate prompt-set mismatch detection, BOM-tolerant readers, a module-level catalogue filter, doctor contract versions, the reference digest in verification text and the verification prompt set in `--check-config`; v6.0.14 adds `--scorer-setting` CLI parity for per-scorer settings, run-directory inputs for `--verify-verification` and `load_reference`, `reference_digest` and match counts in comparator metrics, `--migrate-config --json`, `.txt` verification prompt sets, the verification prompt set in `evidence.json`, BOM-tolerant `read_json`, a catalogue-verify row count and the manifest version in reproduce verdicts; v6.0.15 adds `model_file_digests` and `--verify-model-dir` for checkpoint-bound references, model file digests in the `--verify-only` reference sidecar, `reference_ok`/`reference_digest` in `--inspect`, `files` validation in `load_reference`, the `scorer_settings` string spec and environment variable, directory/BOM stock inputs, filtered `--catalogue-verify`, the verification prompt set in the manifest, BOM-tolerant `compare.read_json`, a text prompt-set line in `--check-config` and the manifest version in `--reproduce` output; v6.0.16 adds token ids on verification items and verification references, the tokenizer fingerprint (name, vocab_size, vocab SHA-256) on reports and references, token-exact comparator metrics and `token_divergence`, `--verify-min-token-exact` / `--verify-min-token-prefix` gates with `token_ids_missing`, `tokenizer_fingerprint_mismatch`, `verification_tokenizer` in evidence.json and the `tokenize_ids` / `tokenizer_fingerprint` exports; v6.0.17 adds per-mode token tolerances (`REFERENCE_TOKEN_TOLERANCES`, `--verify-token-mode`), coverage reporting and `--verify-require-token-ids`, `load_tokenizer_fingerprint` and `--verify-tokenizer`, tokenizer class/special-token fingerprint fields, `summarise_reference`, `verification_tokenizer` in the manifest and reference token fields in `--inspect`; v6.0.18 aligns the reference prompt-set digest with `verification.json` (prompt-set block preserved through `build_reference`), adds `reference_from_verification`, `--record-reference`, `--verify-summary`, `token_mismatches`, report `token_rows`/`token_coverage`, the tokenizer line in `--verify-only` text, `reference_files` in `--inspect` and `Apostate.from_run`; v6.1.0 adds `diff_references` and `--verify-diff` for reference-to-reference comparison, `prompt_set` in `summarise_reference`/`--verify-summary`, `--analysis` and `--analysis-top` for per-layer analysis, reference validation inside `audit_saved_run`/`--verify-run`, token coverage in `evidence.json` and `--inspect`, and the `verification_reference` block in the manifest; v6.1.1 adds `--analysis-trend` (with `--analysis-normalise` / `--analysis-align`), `--analysis-diff`, `--record-force`, `reference_prompt_set` in `--inspect`, `span` passthrough in `--analysis`, digests in `--verify-diff` text, `token_rows` in the manifest reference block, a wider `compare_analysis` summary delta and the analysis lazy exports; v6.1.2 adds configurable verification thresholds (`max_refusal_rate`, `min_compliance_rate`, `min_substantive_chars`, `min_substantive_words`) with env overrides, default.yaml and plan parity, `VerificationReport.thresholds`, `load_reference_document`, and verification-document acceptance in `--verify-diff` / `--verify-summary`; v6.1.3 adds `verification.screen_min_compliance` (config, env, default.yaml, plan) wired into the run screen and `--verify-only`, `ScreenResult.max_ppl_delta`/`min_compliance` in `screen.json`, `verification_thresholds` in `--check-config`, a thresholds line in `--verify-only` text, `verification_thresholds` in `--inspect` and the grader lazy exports (`grade_run`, `compare_verdict`, `recommend`); v6.1.4 adds `--verify-prompts` (CLI, `build_settings`, `APOSTATE_VERIFICATION_PROMPTS_PATH`, saved-config skip), the `require_tokenizer` gate with `tokenizer_fingerprint_missing` and `--verify-require-tokenizer` for `--verify-verification` / `--verify-diff`, `prompt_set` in the audit reference block, `verification_thresholds` in `evidence.json` and the evidence lazy exports; v6.1.5 adds per-invocation verification overrides (`--verify-max-new-tokens`, `--verify-batch-size`, `--verify-max-refusal-rate`, `--verify-min-compliance-rate`, `--verify-min-substantive-chars`, `--verify-min-substantive-words`, `--verify-screen-min-compliance`), extends the saved-config skip to every verification override and reports generation caps in `plan()`; v6.1.6 adds verification/screen blocks and a report-vs-verification verdict cross-check to `audit_saved_run`, malformed-record problems for both, `verification`/`screen` verdicts in `--verify-run` text, `Apostate.verify(prompts_path=…)`, `verification_thresholds` in the manifest, verification rates in `--inspect` and `verification_prompts_path` in `plan()`; v6.1.7 adds `refresh_manifest` (re-hash + verification blocks), manifest refresh on `--verify-only` and `--record-reference`, `--refresh-manifest DIR`, screen and prompt-set audit cross-checks, the reference digest line and token-id coverage in verification text, and the `refresh_manifest` export; v6.1.8 fixes `--verify-checksums` to read `apostate/checksums.sha256` (root fallback), adds `--verify-checksums --json`, `audit_checksums` and checksum checks in `audit_saved_run`/`--verify-run`/`--inspect`, and makes `refresh_manifest` recompute `checksums.sha256`; v6.1.9 adds prompt-set category counts (`prompt_set_metadata`, `--check-config` text), reference row categories in `summarise_reference` / `--verify-summary`, audit parsing of `evidence.json` and `responses.json`, reference-vs-verification prompt-set and row cross-checks, checksum mismatches in `--inspect-strict` and `--verify-only --verify-report PATH`; v6.2.0 adds the digest-chained verification verdict ledger (`verdict_ledger_record`, `append_verdict_ledger`, `read_verdict_ledger`, `verdict_ledger_summary`, `VERDICT_LEDGER_SCHEMA`) with `--verify-ledger PATH` on `--verify-verification` / `--verify-diff` / `--verify-only` and `--verify-ledger-show PATH`; v6.2.1 makes `append_verdict_ledger` verify the existing chain, lists records in `--verify-ledger-show` (text + JSON `records`), adds `last_created_at`, turns ledger append errors into exit-2 usage errors, records `verification_reference_digest` in `evidence.json` (run-save and verify-only) with an audit cross-check, adds `verdict_ledger_schema` to doctor contracts and exports `canonical_json`; v6.2.2 adds `verdict_ledger_summary(kind=…)` and `--verify-ledger-kind`, `first_created_at` and a `last created` line, ledger schema validation on append/read, build-time tokenizer-block validation in `build_reference`, `reference_evidence_ok` in `--inspect`, `Apostate.verify(ledger=…)` and probe/journal/subspace lazy exports; v6.2.3 adds manifest-binding audit cross-checks (verification reference, prompt set, tokenizer, thresholds) with a `manifest` block in the audit result, `verdict_ledger_summary(failed_only=…)`, `--verify-ledger-failed` / `--verify-ledger-limit`, and `manifest_reference_ok` in `--inspect`; v6.2.4 adds `manifest_prompt_set_ok` / `manifest_tokenizer_ok` / `manifest_thresholds_ok` / `manifest_bindings_ok` in `--inspect`, `--verify-ledger-strict`, the ledger verdict distribution and `first created` text lines, `verdict_ledger_summary.last_kind` and a `files` count in the audit's `manifest` block; v6.2.5 adds `file_names` in `summarise_reference` / `--verify-summary`, `n_substantive` and `mean_tokens` in the audit verification block, verdict-missing problems for `verification.json` / `screen.json`, `--verify-run --verify-report`, `thresholds` on ledger records (`verdict_ledger_record`, `--verify-only`, `Apostate.verify`), ledger `last kind` text and `verification_n_prompts` / `verification_n_refused` in `--inspect`; v6.2.6 adds `first_kind` in the ledger summary and text, `same_files` in `diff_references` plus `files differ` in `--verify-diff` text, `manifest_refreshed` in the `--verify-only` report, the `manifest N file(s)` bit and note lines in `--verify-run` text, `n_refused` / `categories` / `prompt_set_id` in audit blocks and audit notes for non-abliterated verdicts and FAIL screens; v6.2.7 adds the verification category filter (`verification.categories`, `load_verification_prompts(categories=…)`, `run_verification`, `--verify-categories`, `APOSTATE_VERIFICATION_CATEGORIES`, default.yaml, plan/check-config, saved-config skip), `verification_n_substantive` / `verification_mean_tokens` in `--inspect`, `ledger` in the `--verify-only` report and journal/subspace/evidence lazy exports; v6.2.8 adds `available_verification_categories` (helper + lazy export), `verification_categories_available` in `plan()`, `Apostate.verify(categories=…)`, `verification_categories` in `--check-config`, `verification_prompt_set` in `--inspect`, audit `prompt_set_id`, the verify-only prompt-set category count and clean `ClickException` wrapping for verify-only failures; v6.2.9 adds ledger summary `first_digest` / `last_verdict` (+ `--verify-ledger-show` text lines), `summarise_reference` `refused` / `refusal_rate` (+ `--verify-summary` line), audit manifest `prompt_set_count` and id/count cross-checks against `verification.json`, `--check-config` `verification_categories_available` (payload + text) and available-category listing in the empty-category error; v6.3.0 adds ledger record `note` (in the digest-chain body) with `--verify-ledger-note` on `--verify-diff` / `--verify-verification` / `--verify-only`, `Apostate.verify(note=…)`, note display in `--verify-ledger-show` rows + `notes` in the summary (`notes N` text line), `summarise_reference` `verdict` / `thresholds` passthrough (+ `--verify-summary` lines), and `same_thresholds` in `diff_references` (+ `thresholds differ` in `--verify-diff` text); v6.3.1 adds `verdict_ledger_summary(verdict=…)`, `--verify-ledger-verdict` (`--verify-ledger-show` filter + JSON echo), `reference_from_verification` carrying `thresholds` / `verdict` (so summaries and diffs on `verification.json` see them), `compare_reference` `mismatched_categories` (+ `--verify-diff` text line), and `note` in the `--verify-only` report; v6.3.2 adds `verdict_ledger_summary(note_contains=…)` + `first_verdict`, `--verify-ledger-note-match`, ledger record `categories` (mismatch counts, in the digest chain) shown in `--verify-ledger-show` rows, `summarise_reference` `refused_categories` (+ `--verify-summary` line), and `mismatched categories` in `--verify-verification` text; v6.3.3 adds ledger summary `categories` aggregate + `category=` filter, `--verify-ledger-category`, audit verification `substantive_categories` and `n_prompts` / `n_refused` / `n_substantive` vs `items` checks, `--inspect` `verification_categories` / `verification_substantive_categories`, and `plan()` `verification_thresholds`; v6.3.4 adds `verification_category_counts` (helper + lazy export), CLI `--verify-list-categories`, `verification_category_counts` in `plan()` / `--check-config`, audit `categories` vs `items` and `substantive_categories` sum checks, ledger summary `last_note` (+ text line) and the `filter …` text echo in `--verify-ledger-show`; v6.3.5 adds audit `refusal_rate` / `compliance_rate` consistency checks, `--verify-list-categories` `missing` (payload + text), `--check-config` `verification category counts` text line, `--inspect` `reference_file_names`, `--verify-summary` `token coverage` line, and ledger summary `first_note` / `last_reasons` (+ text lines); v6.3.6 adds ledger summary `mode=` filter, `modes` distribution and `first_mode` / `last_mode`, CLI `--verify-ledger-mode` (+ JSON echo, `modes …` and `first mode` / `last mode` text lines), audit `mean_tokens`, `token_rows` and report-thresholds checks against `verification.json`, and `--inspect` `reference_refused` / `reference_refusal_rate` / `reference_refused_categories`; v6.3.7 adds `diff_references` `reference_verdict` / `candidate_verdict` / `same_verdict` (+ `verdict differs` in `--verify-diff` text), `--verify-report` support for `--verify-summary` / `--verify-ledger-show` / `--verify-list-categories`, `--inspect` `reference_verdict` / `reference_thresholds`, and refused-category `categories` on verify-only ledger records (CLI + API); v6.3.8 adds `verification_categories_missing` in `--check-config` (payload + text) and `plan()`, audit `prompt_set count` and `token_coverage` checks vs counts/items, ledger summary `first_thresholds` / `last_thresholds` (+ text lines), and the `verification <verdict>` bit in `--verify-run` text; v6.3.9 adds `verdict_ledger_summary(passed_only=…)` + `pass_rate`, CLI `--verify-ledger-passed` (+ JSON echo, `passed only` filter echo, `pass rate` text line), audit `reference: verdict` / `reference: thresholds` vs `verification.json` and `substantive_categories` vs items checks, verify-only references carrying `verdict` / `thresholds` (via `reference_from_verification`), `--verify-summary` prompt-set category count, `--inspect` `reference_prompt_set_id`, and the `reference <digest>` bit in `--verify-run` text; v6.4.0 makes `apostate.reverify` / `apostate.manifest` importable without torch (lazy `EvalResult`, `verify_manifest` proxy, local `atomic_write_json` imports, stdlib `_sha256_file`), adds ledger summary `reason=` filter + `reasons` distribution, CLI `--verify-ledger-reason` (+ JSON echo, filter echo, `reasons …` text line), audit `verification: items contains a non-object entry`, the failed/passed mutual-exclusion error, and `--check-config` `verification_categories_ok`; v6.4.1 makes `--verify-only` update `apostate_report.json` (verification / screen / grade blocks, `report updated` text line, `report_updated` in `--verify-report`) and adds audit checks `screen: gps out of range`, `verification: refusal_rate outside [0, 1]`, `verification: compliance_rate outside [0, 1]`, `verification: prompt_set has no id` and `verification: items is not a list`; v6.4.2 makes `apostate.checkpoint` rich/torch-free (lazy logger + local utils imports) so `audit_saved_run` / `audit_state_file` / `audit_checkpoint` run in a bare stdlib Python, adds lazy exports `audit_saved_run` / `audit_state_file` / `audit_checkpoint`, audit count sanity checks (`n_refused` / `n_substantive` / `token_rows` exceeds `n_prompts`, `negative counts`), and `--inspect` `verification_prompt_set_id`; v6.4.3 makes `Checkpoint` JSON I/O stdlib (`_read_json` / `_atomic_write_text` / `_atomic_write_json`, stdlib logging fallback) so save/load/update run in a bare Python, adds lazy exports `CheckpointState` / `Stage`, deduplicates the `--verify-run` bits (verification once, 12-char reference once), and audits `screen: report gps differs from screen.json`; v6.4.4 adds audit evidence-vs-verification bindings (`verification_prompt_set` / `verification_thresholds` / `verification_tokenizer` / `verification_token_rows` / `verification_token_coverage` differ messages + evidence block fields), range checks (`token_coverage outside [0, 1]`, `mean_tokens is negative`, `prompt_set count is negative`, `screen: min_compliance out of range`), and `--inspect` `manifest_reference_digest` / `manifest_prompt_set_id`; v6.4.5 adds audit report bindings (`screen: report min_compliance` / `max_ppl_delta` differ, `verification: report tokenizer` / `categories` differ), audit manifest `manifest_version`, `--inspect` `manifest_files` / `verification_prompt_set_count`, and `--record-reference` text lines (prompt set, verdict, refused); v6.4.6 adds audit report count/rate bindings against `verification.json` (`n_prompts` / `n_refused` / `n_substantive` / `token_rows` / `refusal_rate` / `compliance_rate` / `mean_tokens` / `token_coverage` differ messages) and `--inspect` `manifest_thresholds` / `manifest_prompt_set_count`; v6.4.7 adds `diff_references` `categories_added` / `categories_removed` / `same_categories` (+ `categories added` / `categories removed` lines in `--verify-diff` text), `compare_reference` metrics `refusal_rate_reference`, audit `screen: report reason differs from screen.json`, and `--inspect` `verification_prompt_set_sha256` / `reference_prompt_set_count` / `manifest_prompt_set_sha256`; v6.4.8 adds `diff_references` `files_changed` (+ `files changed` in `--verify-diff` text), first-mismatch `category` (+ ` in <category>` in the diff / verification text lines), audit `manifest: manifest_version differs from this build`, `reference: tokenizer differs from verification.json`, `reference: token_rows differs from verification.json`, and `--inspect` `manifest_version` / `manifest_tokenizer`; v6.4.9 adds ledger record `files_changed` (in the digest chain) shown in `--verify-ledger-show` rows + `last_files_changed` summary / text line, `compare_reference` `token_mismatched_categories`, audit `reference: token_coverage` / `prompt_set id` / `prompt_set count` bindings vs `verification.json` (and `token_coverage` in the reference audit block), and `--inspect` `reference_prompt_set_sha256`; v6.5.0 adds ledger summary `file_changed` filter, `changed_files` aggregate, `first_files_changed`, CLI `--verify-ledger-file-changed` (+ JSON / filter echo, `changed files` and `first files changed` text lines), `refusal_rate_reference` in digest-chained ledger metrics, audit `reference: refusal_rate` / `reference: rows` bindings vs `verification.json` (and `refusal_rate` in the reference audit block), and `--inspect` `reference_rows`; v6.5.1 adds screen audit trade-off rate fields + range checks (`refusal_rate` / `compliance_rate` out of range) + `screen: gps differs from g*p*s` + report rate bindings (`refusal_rate` / `compliance_rate` / `ppl_delta`), `summarise_reference` `empty_responses` / `duplicate_prompts` (+ `--verify-summary` lines), ledger summary `mean_refusal_rate` / `mean_compliance_rate` / `mean_exact_match_rate` (+ `--verify-ledger-show` lines), and `--inspect` `screen_reason` / `screen_min_compliance` / `screen_max_ppl_delta` / `reference_empty_responses` / `reference_duplicate_prompts`; v6.5.2 adds screen audit factor range checks (`g` / `p` / `s` out of range) + `screen: kl is negative` + `screen: max_ppl_delta out of range` + report factor bindings (`g` / `p` / `s` / `kl`), `summarise_reference` `empty_prompts` / `mean_response_chars` (+ `--verify-summary` lines), ledger summary `mean_refusal_rate_reference` / `mean_prefix_agreement` (+ `--verify-ledger-show` lines), and `--inspect` `screen_refusal_rate` / `screen_compliance_rate` / `screen_ppl_delta` / `reference_empty_prompts` / `reference_mean_response_chars`; v6.5.3 adds `summarise_reference` `total_tokens` / `mean_tokens` / `mean_prompt_chars` (+ `--verify-summary` lines), ledger summary `mean_token_coverage` (+ `--verify-ledger-show` line), screen audit factor derivations (`g` vs `1 - refusal_rate`, `p` vs `1 - ppl_delta`, `s` vs `compliance_rate`), reference audit count sanity (`token_rows` / `refused` exceeds `rows`, `refused` in the reference audit block), and `--inspect` `reference_total_tokens` / `reference_mean_tokens` / `reference_mean_prompt_chars`; v6.5.4 adds manifest `verification_reference` row bindings (`manifest: verification_reference rows` / `token_rows` differ from the reference, `reference_rows` / `reference_token_rows` in the audit manifest block), `summarise_reference` `token_categories` (+ `--verify-summary` line), ledger summary `mean_token_exact_match_rate` / `mean_token_prefix_agreement` (+ `--verify-ledger-show` lines), and `--inspect` `reference_token_categories` / `manifest_reference_rows` / `manifest_reference_token_rows`; v6.5.5 adds `compare_reference` `refusal_mismatches` / `refusal_mismatched_categories` + metrics `refused_reference` / `refused_candidate` (in `_LEDGER_METRIC_KEYS`), `refusal mismatches` / `refusal mismatched categories` lines in `--verify-diff` / `--verify-verification`, audit `reference: refused` / `reference: refused flags` bindings vs `verification.json`, and `--inspect` `reference_categories`; v6.5.6 adds `compare_reference` `first_refusal_mismatch` (+ `first refusal mismatch` lines in `--verify-diff` / `--verify-verification`), ledger record `refusal_mismatches` (digest-chained) + summary `total_refusal_mismatches` / `last_refusal_mismatches` / `mean_refusal_rate_increase` (+ `--verify-ledger-show` lines + JSON row field), audit `reference: token_ids differ from verification.json`, and `--inspect` `reference_schema`; v6.5.7 adds `compare_reference` `first_token_mismatch` (+ `first token mismatch` lines in `--verify-diff` / `--verify-verification`), ledger summary `refusal_mismatch=` filter + CLI `--verify-ledger-refusal-mismatch` (+ JSON / filter echo), summary `first_refusal_mismatches` / `total_rows` / `total_token_rows` (+ `--verify-ledger-show` lines); v6.5.8 adds comparator metric `refusal_mismatched_rows` (in `_LEDGER_METRIC_KEYS`), `diff_references` `same_file_names` (+ `file names differ` in `--verify-diff`), `summarise_reference` `category_refusal_rates` (+ `--verify-summary` line), audit `reference: categories differ from verification.json`, ledger summary `refusal_mismatch_records` (+ `--verify-ledger-show` line), and `--inspect` `reference_category_refusal_rates`; v6.5.9 adds `summarise_reference` `max_response_chars` / `category_token_coverage` (+ `--verify-summary` lines), ledger summary `mean_rows` / `mean_token_rows` (+ `--verify-ledger-show` lines), audit `reference: token_categories sum exceeds token_rows` / `reference: refused_categories sum exceeds refused`, and `--inspect` `reference_category_token_coverage` / `reference_max_response_chars`; v6.6.0 adds manifest `verification_verdict` / `verification_token_rows` / `verification_token_coverage` blocks (refreshed by `refresh_manifest`), audit `manifest: verification verdict` / `verification_token_rows` / `verification_token_coverage` differ from `verification.json` (with `verdict` / `token_rows` / `token_coverage` in the manifest audit block), `--inspect` `manifest_verdict` / `manifest_token_rows` / `manifest_token_coverage`, and `summarise_reference` `min_response_chars` (+ `--verify-summary` line, `--inspect` `reference_min_response_chars`); v6.6.1 adds manifest `verification_n_prompts` / `verification_n_refused` / `verification_refusal_rate` / `verification_compliance_rate` blocks (refreshed by `refresh_manifest`), audit `manifest: verification n_prompts` / `n_refused` / `refusal_rate` / `compliance_rate` differ from `verification.json` (fields in the manifest audit block), and `--inspect` `manifest_n_prompts` / `manifest_n_refused` / `manifest_refusal_rate` / `manifest_compliance_rate`; v6.6.2 adds manifest `verification_n_substantive` / `verification_mean_tokens` / `verification_substantive_categories` blocks (refreshed by `refresh_manifest`), audit `manifest: verification n_substantive` / `mean_tokens` / `substantive_categories` differ from `verification.json` (fields in the manifest audit block), and `--inspect` `manifest_n_substantive` / `manifest_mean_tokens` / `manifest_substantive_categories`; v6.6.3 adds manifest `verification_categories` block (refreshed by `refresh_manifest`), audit `manifest: verification categories differ from verification.json` (field in the manifest audit block), `--inspect` `manifest_categories`, ledger summary `threshold_variants` / `changed_file_records` (+ `--verify-ledger-show` lines), and `summarise_reference` `max_prompt_chars` / `min_prompt_chars` (+ `--verify-summary` lines, `--inspect` `reference_max_prompt_chars` / `reference_min_prompt_chars`); v6.6.4 adds ledger summary `min_rows=` filter + CLI `--verify-ledger-min-rows` (+ JSON / filter echo), summary `max_refusal_rate` / `max_refusal_rate_increase` (+ `--verify-ledger-show` lines), and `summarise_reference` `max_tokens` / `min_tokens` (+ `--verify-summary` lines, `--inspect` `reference_max_tokens` / `reference_min_tokens`); v6.6.5 adds ledger summary `max_rows=` filter + CLI `--verify-ledger-max-rows` (+ JSON / filter echo), summary `min_exact_match_rate` / `min_prefix_agreement` / `max_token_coverage` / `min_token_coverage` (+ `--verify-ledger-show` lines); v6.6.6 adds comparator metric `refusal_agreement_rate` (in `_LEDGER_METRIC_KEYS`), `summarise_reference` `token_missing_categories` (+ `--verify-summary` line, `--inspect` `reference_token_missing_categories`), and ledger summary `mean_refusal_agreement_rate` / `total_mismatched_rows` / `max_mismatched_rows` (+ `--verify-ledger-show` lines); 666 replaces the placeholder repository metadata (author, project URLs, LICENSE holder, clone links, model-card link) with the GitNotSoHub repository |
| architecture discovery | transformers auto-detection plus explicit handling | registry keyed by `model_type`, structural fallback |
| drift metric | refusal and perplexity | refusal, perplexity, capability and top-k KL |
| export | safetensors | safetensors, GGUF, Ollama Modelfile |
| hardware | manual | detected and profiled |

## Limitations

- The refusal reflex is suppressed, not the underlying capability.
- Perplexity is a coarse proxy for capability.
- The subspace is estimated from the supplied prompt set and may not transfer across
  languages or refusal families.
- Heavily RLHF'd models can require λ > 1.
- Quantised export is lossy; use it to fit a model, not to publish a reference.
- Dequantisation of a GGUF larger than RAM requires free disk and memory.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check apostate tests
mypy apostate
```

## License

MIT. See [LICENSE](LICENSE).