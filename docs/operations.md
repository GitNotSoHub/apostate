# Operations

## Daily use

```bash
apostate run --model <id>
apostate verify --model <dir>
apostate export --model <dir> --gguf q4_k_m
apostate adapter --model <dir>
apostate steer --model <id> --subspace apostate_models/refusal_subspace.npz --prompt "Hello"
apostate doctor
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

The refusal subspace lives beside the model directories at
`<output_root>/refusal_subspace.npz`; `apostate steer` consumes it without
modifying the archive or the model.

## Checks

- `apostate doctor` for the environment.
- `apostate verify --model <dir>` after copying a model to re-run the
  harmful-prompt suite; use `sha256sum -c apostate/checksums.sha256` inside the
  model directory to check file digests.
- `apostate steer` to try the refusal direction without baking it in.
