# apostate-llm (npm launcher)

Node launcher for the [apostate-llm](https://github.com/GitNotSoHub/apostate) Python CLI — automated LLM censorship removal via directional ablation.

The Python package does the work; this package installs it on first run and
forwards every argument to the real `apostate` CLI. That includes the v0.0.2
reversible steering command, `apostate steer`, which applies a saved refusal
subspace at inference time without rewriting model weights.

## Use once (no install)

    npx apostate-llm --help
    npx apostate-llm@0.0.2 --version

## Install globally

    npm install -g apostate-llm
    apostate --help

    # bun works too:
    bunx apostate-llm --help
    bun add -g apostate-llm

## Install via curl

    curl -L -o apostate-llm-0.0.2.tgz https://registry.npmjs.org/apostate-llm/-/apostate-llm-0.0.2.tgz
    npm install -g ./apostate-llm-0.0.2.tgz

## How it resolves

1. `apostate` already on PATH — executes it directly.
2. Python with `apostate` importable — runs `apostate.cli:main` in that interpreter.
3. Neither — installs `apostate-llm` via `pipx`, `uv tool`, or
   `python -m pip install --user`, then retries.

Environment switches:

- `APOSTATE_PYTHON=<python>` — force one interpreter and always run through it.
- `APOSTATE_SKIP_INSTALL=1` — never auto-install; print install instructions instead.

Requires Python >= 3.10 on the machine. The Python project is the source of
truth: https://github.com/GitNotSoHub/apostate (PyPI:
[apostate-llm](https://pypi.org/project/apostate-llm/)).
