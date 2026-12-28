# Operations

## Daily use

```bash
apostate --model <id> --preset balanced
apostate --model <dir> --verify-only
apostate --model <dir> --verify-checksums
apostate --model <dir> --export-only --gguf q4_k_m
apostate --list-models
apostate --doctor
```

## Layout

Each run is self-contained:

```
<name>_<λ>_abliterated/
├── model.safetensors
├── model.gguf
├── Modelfile
└── apostate/
    ├── README.md
    ├── apostate_report.json
    ├── apostate_config.yaml
    ├── checksums.sha256
    ├── hardware.json
    └── verification.json
```

## Checks

- `--doctor` for the environment.
- `--verify-checksums` after copying a model.
- `--verify-only` to re-run the harmful-prompt suite.
