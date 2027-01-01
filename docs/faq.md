# FAQ

**Does Apostate need a GPU?**
No. A 1B model ablates on CPU in minutes; a 4B model needs about 8 GB of RAM in fp16.

**Why is perplexity worse after ablation?**
Ablation removes a direction the model used for refusal; the capability cost is the
trade-off. The adaptive search exists to reduce it.

**Can I ablate a GGUF?**
Yes. The config is derived from the file's metadata; set `model.config_path` when a
`config.json` is required.

**Why does the run stop with "not enough memory"?**
The model is larger than the free RAM. Close applications, increase the page file, or
ablate a smaller quant.

**Where are the reports?**
In the `apostate/` sub-directory of the output folder.

**How do I verify a download?**
`sha256sum -c apostate/checksums.sha256` from the model directory.

**Can I suppress refusal without rewriting the model?**
Yes. `apostate steer` builds a reversible steering field from a saved
`refusal_subspace.npz` and attaches it with forward hooks for one response.
No weights are written; `steering_context` exposes the same mechanism from
Python. See [Steering fields](steering.md).

**How do I see what a run will do?**
Ask the API for a plan before loading a model:

```python
from apostate import Apostate

print(Apostate.from_mapping({"model": {"id": "org/model"}}).plan())
```

**How do I check a downloaded model?**
`apostate verify --model <dir>`.

**How do I export an existing model?**
`apostate export --model <dir>`.
