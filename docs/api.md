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
| `Apostate(**overrides)` | replace top-level `Settings` fields with already-typed section objects |
| `Apostate.from_mapping({...})` | validate a nested plain dict over the defaults |
| `Apostate.from_yaml(path)` | settings from a YAML file |
| `Apostate.from_run(path)` | settings recorded by a previous run |

Use `from_mapping` when building settings from plain dictionaries:

```python
run = Apostate.from_mapping(
    {
        "model": {"id": "meta-llama/Llama-3.2-3B-Instruct"},
        "output": {"gguf": "q4_k_m"},
    }
)
```

## `plan()`

Answers "what will this run do?" without loading a model. The returned dict
carries the model id, the resolved output directory, the search objective and
capability weight, the schedule, whether a direction path is loaded, and the
basis flags (`basis_journal`, `strict_basis`, `basis_json`).

```python
plan = run.plan()
print(plan["objective"], plan["capability_weight"])
```

## `run()`

Executes the full pipeline: load, extract, search, verify, export. Returns a
`RunArtifacts` record; the saved model directory is `result.out_dir`. Every
artifact lands in the model directory and its metadata subdirectory exactly as
with the CLI.

```python
result = run.run(coeff_override=1.1)
```

`coeff_override` pins the ablation strength and skips the search.

## `verify()`

Loads an existing model directory and runs the verification prompt suite,
returning the `VerificationReport`. Optional keyword arguments override the
limit, prompt path, categories, verdict ledger and note.

```python
report = run.verify("apostate_models/model", limit=100)
print(report.verdict)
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

## Steering

`apostate.steering` is the reversible counterpart to a baked ablation. Build a
field from a saved subspace, optionally save it, and attach it to a loaded model
with a context manager:

```python
from apostate import RefusalSubspace, SteeringField, field_from_subspace, steering_context

subspace = RefusalSubspace.load("apostate_models/refusal_subspace.npz")
field = field_from_subspace(subspace, components=1)
field.save("field.pt")

with steering_context(model, SteeringField.load("field.pt"), strength=1.0, mode="suppress"):
    response = generate(model, tokenizer, prompt)
```

`mode="suppress"` subtracts the refusal component; `mode="induce"` adds it.
`steer_hidden(hidden, vector, strength=..., mode=...)` applies the same
projection to a single residual tensor. The hooks are removed on exit, so the
next forward pass is unchanged.

## A run in one block

```python
from apostate.api import Apostate

run = Apostate.from_mapping({"model": {"id": "org/model"}, "search": {"objective": "weighted"}})
print(run.plan()["objective"])        # weighted
result = run.run()                    # full pipeline
report = run.verify(result.out_dir)   # verification suite on the saved model
gguf = run.export(result.out_dir)     # GGUF beside the safetensors
```

Every call raises the same typed errors as the CLI and logs through the same
logger, so a script wrapper and a terminal run are the same engagement.
