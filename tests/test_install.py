"""The install helpers must stay in sync with pyproject and actually run."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import tomllib

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def _requirements(path: Path) -> list[str]:
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            lines.append(stripped)
    return lines


def test_requirements_match_pyproject() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    runtime = data["project"]["dependencies"]
    assert _requirements(ROOT / "requirements.txt") == runtime


def test_dev_requirements_include_runtime_and_dev() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lines = _requirements(ROOT / "requirements-dev.txt")
    assert "-r requirements.txt" in lines
    # the file must install the package itself, not only its dependencies
    assert "-e ." in lines
    for dependency in data["project"]["optional-dependencies"]["dev"]:
        assert dependency in lines
    for dependency in data["project"]["optional-dependencies"]["quant"]:
        assert dependency in lines


@pytest.mark.parametrize("name", ["install.bat", "install.ps1", "install.sh"])
def test_install_script_exists_and_uses_the_dev_extra(name: str) -> None:
    path = SCRIPTS / name
    assert path.exists(), name
    text = path.read_text(encoding="utf-8")
    assert ".[dev]" in text
    assert ".[dev,quant]" in text
    # the operator must be told when the console script is not on PATH
    assert "PATH" in text


def test_install_sh_check_runs() -> None:
    from shutil import which

    if which("sh") is None:
        pytest.skip("no POSIX shell available")
    result = subprocess.run(
        ["sh", str(SCRIPTS / "install.sh"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "check only" in result.stdout


def test_install_sh_is_executable() -> None:
    if sys.platform == "win32":
        pytest.skip("POSIX mode bits are not meaningful on Windows")
    mode = (SCRIPTS / "install.sh").stat().st_mode
    assert mode & 0o111, "install.sh should be executable"


def test_install_ps1_parses() -> None:
    """A syntax check only; the real install is exercised in CI."""
    pwsh = None
    for candidate in ("pwsh", "powershell"):
        from shutil import which

        pwsh = which(candidate)
        if pwsh:
            break
    if pwsh is None:
        pytest.skip("PowerShell not available")
    result = subprocess.run(
        [
            pwsh,
            "-NoProfile",
            "-Command",
            "& { $null = [System.Management.Automation.Language.Parser]::ParseFile('"
            + str(SCRIPTS / "install.ps1").replace("\\", "\\\\")
            + "', [ref]$null, [ref]$err); if ($err) { exit 1 } }",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_a_bare_word_is_reported_as_a_mistake() -> None:
    """`apostate harden` is not a subcommand; the error must say so."""
    from apostate.cli import cli
    from click.testing import CliRunner

    result = CliRunner().invoke(cli, ["harden"])
    assert result.exit_code == 2
    assert "takes flags, not subcommands" in result.output
    assert "--help" in result.output
