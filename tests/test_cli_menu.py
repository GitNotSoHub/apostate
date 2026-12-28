"""Post-run menu, the non-interactive prompt fallback, and the lazy package surface."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import apostate
import pytest
from apostate import cli as cli_module
from apostate.cli import post_run_menu
from apostate.utils import timed_prompt


def _artifacts(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(out_dir=tmp_path)


def test_a_non_interactive_prompt_returns_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert timed_prompt(["S", "U"], "S", timeout=0.1) == "S"


def test_the_default_is_upper_cased(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert timed_prompt(["s", "u"], "s", timeout=0.1) == "S"


def test_the_menu_defaults_to_save_when_not_interactive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert post_run_menu(_artifacts(tmp_path), timeout=0.1) == "S"


def test_quit_reports_the_saved_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.setattr(cli_module, "timed_prompt", lambda *a, **k: "Q")
    assert post_run_menu(_artifacts(tmp_path)) == "Q"
    assert "exiting" in capsys.readouterr().out


def test_upload_dispatches_to_the_upload_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    monkeypatch.setattr(cli_module, "timed_prompt", lambda *a, **k: "U")
    monkeypatch.setattr(cli_module, "_upload", lambda artifacts, repo: seen.append("upload"))
    assert post_run_menu(_artifacts(tmp_path)) == "U"
    assert seen == ["upload"]


def test_chat_dispatches_to_the_chat_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(cli_module, "timed_prompt", lambda *a, **k: "T")
    monkeypatch.setattr(cli_module, "_chat", lambda artifacts: seen.append("chat"))
    assert post_run_menu(_artifacts(tmp_path)) == "T"
    assert seen == ["chat"]


def test_benchmark_dispatches_to_the_benchmark_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    monkeypatch.setattr(cli_module, "timed_prompt", lambda *a, **k: "B")
    monkeypatch.setattr(cli_module, "_benchmark", lambda artifacts: seen.append("bench"))
    assert post_run_menu(_artifacts(tmp_path)) == "B"
    assert seen == ["bench"]


# ---------------------------------------------------------------------------
# Lazy package surface
# ---------------------------------------------------------------------------


def test_the_lazy_attribute_resolves_a_real_symbol() -> None:
    from apostate.config import Settings

    assert apostate.Settings is Settings


def test_an_unknown_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError, match="no attribute"):
        apostate.NotAThing  # noqa: B018


def test_dir_lists_the_public_surface() -> None:
    listing = dir(apostate)
    assert "__version__" in listing
    assert "Settings" in listing
    assert "abliterate_model" in listing


def test_the_version_is_a_string() -> None:
    assert isinstance(apostate.__version__, str)
    assert apostate.__version__
    assert apostate.__version__.split(".")[0].isdigit()


# ---------------------------------------------------------------------------
# Upload failures must not break a finished run
# ---------------------------------------------------------------------------


def test_upload_failure_warns_instead_of_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    from apostate.cli import _upload

    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("no Hugging Face credentials")

    monkeypatch.setattr("apostate.hub.upload_model", boom)
    artifacts = SimpleNamespace(
        out_dir=tmp_path,
        settings=SimpleNamespace(
            output=SimpleNamespace(upload_repo="org/model", private=False, push_to_hub_token=None)
        ),
    )
    _upload(artifacts, None)
    assert "upload failed" in capsys.readouterr().out


def test_upload_without_a_repo_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    from apostate.cli import _upload

    artifacts = SimpleNamespace(
        out_dir=tmp_path,
        settings=SimpleNamespace(
            output=SimpleNamespace(upload_repo=None, private=False, push_to_hub_token=None)
        ),
    )
    monkeypatch.setattr("builtins.input", lambda *a: "")
    _upload(artifacts, None)
    assert "upload skipped" in capsys.readouterr().out
