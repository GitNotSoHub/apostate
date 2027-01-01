# Deployment

## Local

```bash
apostate run --model <id>
```

## Docker

```dockerfile
FROM python:3.12-slim
RUN pip install apostate-llm
ENTRYPOINT ["apostate"]
```

## Model registry

Every run writes a self-describing directory:

```
<name>_<λ>_abliterated/
├── model.safetensors
├── model.gguf
├── Modelfile
└── apostate/
    ├── checksums.sha256
    ├── apostate_report.json
    └── verification.json
```

Verify a copy with `apostate verify --model <dir>`.

## Upgrades

`pip install -U apostate-llm`. Configurations are forward compatible; new keys fall
back to their defaults.

## Verification

`apostate verify --model <dir>` re-runs the harmful-prompt suite against the
saved directory and prints the verification table and verdict.

To test refusal removal without shipping a modified checkpoint, run
`apostate steer --model <id> --subspace apostate_models/refusal_subspace.npz
--prompt "Hello"`; the steering hooks are removed after one response and the
model stays byte-identical.
