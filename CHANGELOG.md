# Changelog

All notable changes to Apostate are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
