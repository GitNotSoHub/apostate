# FAQ

**Does Apostate need a GPU?**
No. A 1B model ablates on CPU in minutes; a 4B model needs about 8 GB of RAM in fp16.

**Why is perplexity worse after ablation?**
Ablation removes a direction the model used for refusal; the capability cost is the
trade-off. The adaptive search exists to reduce it.

**Can I ablate a GGUF?**
Yes. The config is derived from the file's metadata; pass `--ollama-config` to override.

**Why does the run stop with "not enough memory"?**
The model is larger than the free RAM. Close applications, increase the page file, or
ablate a smaller quant.

**Where are the reports?**
In the `apostate/` sub-directory of the output folder.

**How do I verify a download?**
`sha256sum -c apostate/checksums.sha256` from the model directory.

**How do I see what a run will do?**
`apostate --model ... --dry-run` (add `--json` for a machine-readable plan).

**How do I check a downloaded model?**
`apostate --model <dir> --verify-checksums`.

**How do I export an existing model?**
`apostate --model <dir> --export-only`.
