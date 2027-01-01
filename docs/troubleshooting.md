# Troubleshooting

**`SafetensorError: device disk is invalid`**
`device_map="auto"` on a CPU-only host. Resolved in 1.0.1; upgrade.

**`DefaultCPUAllocator: not enough memory`**
The model is larger than the free RAM. Close applications, raise the page file, or ablate
a smaller quant.

**`bitsandbytes is not importable`**
Install the extra: `pip install "apostate-llm[quant]"`. CUDA is required for 4-bit.

**`no such host` during `ollama pull`**
The VPN's DNS policy is blocking the CDN. Pause it or pass the repository as
`apostate run --model <repo>`.

**`Unrecognized model … should have a model_type`**
A GGUF-only repository. Apostate derives the config from the GGUF metadata during
`apostate export --model <dir>`.

**`unknown steering mode`**
`apostate steer --mode` accepts `suppress` or `induce`; omit it for the default
`suppress`.

**`checksum verification failed`**
A file changed after export. Run `sha256sum -c apostate/checksums.sha256` from
the model directory, then re-run the export or restore from the source.
