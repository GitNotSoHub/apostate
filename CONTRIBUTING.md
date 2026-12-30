# Contributing

Thanks for considering a contribution.

## Getting set up

```bash
git clone https://github.com/GitNotSoHub/apostate
cd apostate
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install
```

## Before opening a pull request

```bash
pytest
ruff check apostate tests
ruff format --check apostate tests
mypy apostate
```

The test suite runs against a real four-block GPT-2 fixture, so no network access or GPU
is required.

## Guidelines

- Keep numerical code in pure functions; the pipeline in `cli.py` only sequences them.
- Every new module needs a module docstring and full type hints.
- No `print()` in the package; output goes through `apostate.logging`.
- Add a test for every fixed defect. A regression test that fails before the fix is the
   only acceptable proof.
- Update `CHANGELOG.md` under an *Unreleased* heading.
- Keep commits focused; one logical change per commit.

## Versioning

The current release is `0.0.1`. The `0.0.1` release is frozen; new work targets the next
version and must not edit `0.0.1` release artifacts.

## Reporting a bug

Open an issue with the model, the exact command, the full output, and the versions of
Python, PyTorch and transformers (`apostate --version` plus `pip freeze | grep -E "torch|transformers"`).

## Security

Do not open a public issue for a security problem. See [SECURITY.md](SECURITY.md).