# Deployment

## Local

```bash
apostate --model <id> --preset balanced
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

Verify a copy with `apostate --model <dir> --verify-checksums`.

## Upgrades

`pip install -U apostate-llm`. Configurations are forward compatible; new keys fall
back to their defaults.

## Verification

`apostate --model <dir> --verify-only` re-runs the harmful-prompt suite and writes
`apostate/verification.json`.
