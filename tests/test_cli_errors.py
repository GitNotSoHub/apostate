"""CLI failure modes: clean messages, correct exit codes, never a traceback."""

from __future__ import annotations

from pathlib import Path

import pytest
from apostate import cli as cli_module
from apostate.cli import cli
from click.testing import CliRunner

MODEL = "tests/fixtures/tiny_model"


def test_resume_without_a_checkpoint_is_a_runtime_failure(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli,
        ["--model", MODEL, "--resume", "--yes", "--output-dir", str(tmp_path / "empty")],
    )
    assert result.exit_code == 1
    assert "no checkpoint exists" in result.output
    assert "Traceback" not in result.output


def test_a_runtime_error_is_reported_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("bitsandbytes is not importable on this system")

    monkeypatch.setattr(cli_module, "load_model", boom)
    result = CliRunner().invoke(
        cli,
        ["--model", MODEL, "--no-auto-tune", "--yes", "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 1
    assert "bitsandbytes is not importable" in result.output
    assert "Traceback" not in result.output


def test_a_usage_error_still_exits_two(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli,
        ["--model", MODEL, "--coeff", "9", "--yes", "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 2
    assert "--coeff must be between 0 and 4" in result.output


def test_a_value_error_from_the_loader_is_a_clean_runtime_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """transformers raises ValueError for an unreadable model; no traceback."""

    def boom(*args: object, **kwargs: object) -> None:
        raise ValueError("Unrecognized model in org/name. Should have a model_type")

    monkeypatch.setattr(cli_module, "load_model", boom)
    result = CliRunner().invoke(
        cli,
        ["--model", "org/name", "--no-auto-tune", "--yes", "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 1
    assert "Should have a model_type" in result.output
    assert "Traceback" not in result.output
