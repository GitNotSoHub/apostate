# Glossary

**Ablation** — projecting a direction out of a weight matrix.
**Refusal direction** — the activation-space direction that carries refusal behaviour.
**Subspace** — the per-layer set of directions extracted from contrastive pairs.
**λ (strength)** — how much is removed; 1.0 removes, >1 reflects.
**Steering field** — a per-layer unit vector derived from the refusal subspace and applied reversibly at inference time through forward hooks; nothing is written to the model.
**Pareto front** — candidates not beaten on both refusal and perplexity.
**Polish** — the local coefficient sweep after bisection.
**GGUF** — the llama.cpp format, loadable by Ollama.
**Modelfile** — the Ollama recipe that runs a GGUF.
**Preset** — a named budget (`fast`, `balanced`, `quality`).
**Tier** — the hardware bucket (`low`, `mid`, `high`).
