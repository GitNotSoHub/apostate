# Changelog

All notable changes to Apostate are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.0.2 - 2027-01-01

Second clean release.

### Added

- Reversible inference-time steering (`apostate.steering`): derive a per-layer
  steering field from a `RefusalSubspace`, attach it to a loaded model with
  forward hooks, and switch between `suppress` and `induce` without changing
  saved weights.
- `apostate steer` CLI command for testing a saved refusal subspace against a
  model, with `--mode suppress|induce`, component mixing, and per-layer
  selection.
- `apostate verify` now renders the verification table and verdict returned by
  the API instead of exiting silently.
- Architecture registry handling for bitsandbytes 4-bit linear layers during
  target discovery.
- GGUF config derivation now detects a missing `output.weight` and preserves
  embedding tying, preventing a random `lm_head` on GGUF-only repositories.
- Runtime stats and checkpoint JSON writers accept non-finite metrics produced
  by extreme quantized runs.

### Changed

- Version bumped to `0.0.2` across the package metadata, npm package and
  Homebrew formula, with the package descriptions and citation metadata
  updated.
- Steering documentation added across the README, docs index, CLI reference,
  API guide, architecture map, subspace guide, operations, deployment,
  troubleshooting, quickstart, FAQ and glossary.
- The generated model card and default configuration use the current
  `apostate run` command form.
- QuantState requantization is compatible with bitsandbytes 0.51.

## 0.0.1 - 2026-12-30

First clean release of the reset repository.

### Changed

- Version reset to `0.0.1` across `pyproject.toml` (dynamic via
  `apostate/__init__.py`), `apostate/__init__.py`, `npm/package.json`,
  `homebrew-apostate/Formula/apostate-llm.rb`, and `CITATION.cff`.
- Removed all ARG/joke clutter and fake version history: hidden
  directories, version-numbered test files, and root junk files.
- Moved the bundled model card template into the package
  (`apostate/templates/model_card.md.j2`).
- Rewrote `README.md` from scratch.
