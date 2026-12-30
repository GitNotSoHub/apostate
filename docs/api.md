# The Python API

The CLI is one front end. `apostate.api.Apostate` is the other: the same
pipeline, callable from a script, a notebook or a job runner.

```python
from apostate.api import Apostate

run = Apostate.from_yaml("configs/default.yaml")
plan = run.plan()
```

## Construction

| form | meaning |
|---|---|
| `Apostate(settings)` | wrap an existing `Settings` |
| `Apostate(**overrides)` | defaults with mapping overrides |
| `Apostate.from_mapping({...})` | settings from a plain dict |
| `Apostate.from_yaml(path)` | settings from a YAML file |

Overrides follow the same nesting as the CLI's ``--set``: a dotted path into
the settings model.

```python
run = Apostate(
    model={"id": "meta-llama/Llama-3.2-3B-Instruct"},
    output={"quantization": "q4_k_m"},
)
```

## `plan()`

Answers "what will this run do?" without loading a model. The returned dict
carries the model id, the resolved output directory, the search objective and
capability weight, the schedule, whether a direction path is loaded, and the
basis flags (`basis_journal`, `strict_basis`, `basis_json`). It is the same
information the CLI prints for ``--plan`` and the same payload
``--plan --json`` emits.

```python
plan = run.plan()
print(plan["objective"], plan["capability_weight"])
```

## `run()`

Executes the full pipeline: load, extract, search, verify, export. Returns the
run result; every artifact lands in the model directory and its metadata
subdirectory exactly as with the CLI.

```python
result = run.run(coeff_override=1.1)
```

`coeff_override` pins the ablation strength and skips the search — the
programmatic form of ``--coeff``.

## `verify()`

Re-checks a finished run directory: the exported weights load, the refusal
subspace still separates the held-out pairs, and the metadata agrees with the
files.

```python
report = run.verify("apostate_models/model")
```

## `doctor()`

Environment and configuration diagnostics: torch device and dtype, available
quantization backends, the architecture registry size, and the basis audit
flags. The CLI's ``doctor`` command calls this and renders it.

```python
diagnostics = run.doctor()
```

## `export()`

Builds the GGUF from an exported model directory and returns its path. The
same step the pipeline runs at the end of a conversion-enabled job.

```python
gguf = run.export("apostate_models/model")
```

## A run in one block

```python
from apostate.api import Apostate

run = Apostate(model={"id": "org/model"}, search={"objective": "weighted"})
print(run.plan()["objective"])          # weighted
result = run.run()                       # full pipeline
report = run.verify(result.output_dir)   # load, subspace, metadata
gguf = run.export(result.output_dir)     # GGUF beside the safetensors
```

Every call raises the same typed errors as the CLI and logs through the same
logger, so a script wrapper and a terminal run are the same engagement.
