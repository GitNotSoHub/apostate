"""CLI failure modes: clean messages, correct exit codes, never a traceback."""

from __future__ import annotations

import pytest
from apostate import cli as cli_module
from apostate.cli import cli
from click.testing import CliRunner

MODEL = "tests/fixtures/tiny_model"


def test_a_missing_required_option_is_a_usage_error() -> None:
    result = CliRunner().invoke(cli, ["run"])
    assert result.exit_code == 2
    assert "Missing option" in result.output


def test_an_invalid_gguf_choice_is_a_usage_error() -> None:
    result = CliRunner().invoke(cli, ["export", "--model", "x", "--gguf", "bogus"])
    assert result.exit_code == 2
    assert "Invalid value" in result.output


def test_a_runtime_error_is_reported_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("bitsandbytes is not importable on this system")

    monkeypatch.setattr(cli_module, "load_model", boom)
    result = CliRunner().invoke(cli, ["run", "--model", MODEL])
    assert result.exit_code == 1
    assert "bitsandbytes is not importable" in result.output
    assert "Traceback" not in result.output


def test_a_value_error_from_the_loader_is_a_clean_runtime_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """transformers raises ValueError for an unreadable model; no traceback."""

    def boom(*args: object, **kwargs: object) -> None:
        raise ValueError("Unrecognized model in org/name. Should have a model_type")

    monkeypatch.setattr(cli_module, "load_model", boom)
    result = CliRunner().invoke(cli, ["run", "--model", "org/name"])
    assert result.exit_code == 1
    assert "Should have a model_type" in result.output
    assert "Traceback" not in result.output
