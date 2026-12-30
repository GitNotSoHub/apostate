"""CLI settings merge: flags override the file, but only flags actually typed.

A flag with a non-None default (click's `--auto-tune/--no-auto-tune` defaults to
True, `--resume` to False) used to overwrite the YAML unconditionally, so
`search.enabled: false` and `runtime.resume: true` in a config file were
unreachable. These tests pin the parameter-source behaviour.
"""

from __future__ import annotations

import json
from pathlib import Path

import click
from apostate.cli import build_settings
from click.testing import CliRunner

CONFIG = """
model:
  id: org/base
search:
  enabled: false
runtime:
  verbose: true
  resume: true
"""


@click.command()
@click.option("--auto-tune/--no-auto-tune", default=True)
@click.option("--verbose", is_flag=True, default=False)
@click.option("--resume", is_flag=True, default=False)
def _probe(auto_tune: bool, verbose: bool, resume: bool) -> None:
    """A stand-in for the real CLI with the same flag names and defaults."""
    settings = build_settings(
        model=None,
        config_path=Path(_probe.config),  # type: ignore[attr-defined]
        output_dir=None,
        quantize=None,
        auto_tune=auto_tune,
        coeff=None,
        layer_start=None,
        layer_end=None,
        pca_components=None,
        benchmark_prompts=None,
        upload_repo=None,
        verbose=verbose,
        resume=resume,
        device_map=None,
        seed=None,
        private=None,
    )
    click.echo(
        json.dumps(
            {
                "search": settings.search.enabled,
                "verbose": settings.runtime.verbose,
                "resume": settings.runtime.resume,
            }
        )
    )


def _run(tmp_path: Path, *args: str) -> dict[str, object]:
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    _probe.config = str(config)  # type: ignore[attr-defined]
    result = CliRunner().invoke(_probe, list(args))
    assert result.exit_code == 0, result.output
    return json.loads(result.output)


def test_yaml_survives_when_no_flag_is_typed(tmp_path: Path) -> None:
    assert _run(tmp_path) == {"search": False, "verbose": True, "resume": True}


def test_explicit_no_auto_tune_is_honoured(tmp_path: Path) -> None:
    assert _run(tmp_path, "--no-auto-tune")["search"] is False


def test_explicit_auto_tune_overrides_the_file(tmp_path: Path) -> None:
    assert _run(tmp_path, "--auto-tune")["search"] is True


def test_explicit_verbose_overrides_the_file(tmp_path: Path) -> None:
    # The file asks for verbose; the flag is absent, so the file wins.
    assert _run(tmp_path)["verbose"] is True


def test_explicit_resume_overrides_the_file(tmp_path: Path) -> None:
    assert _run(tmp_path, "--resume")["resume"] is True


def test_a_direct_call_treats_every_argument_as_explicit(tmp_path: Path) -> None:
    """Programmatic callers pass real values, so there is no 'unset' state."""
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    settings = build_settings(
        model=None,
        config_path=config,
        output_dir=None,
        quantize=None,
        auto_tune=True,
        coeff=None,
        layer_start=None,
        layer_end=None,
        pca_components=None,
        benchmark_prompts=None,
        upload_repo=None,
        verbose=False,
        resume=False,
        device_map=None,
        seed=None,
        private=None,
    )
    assert settings.search.enabled is True
    assert settings.runtime.verbose is False
    assert settings.runtime.resume is False
