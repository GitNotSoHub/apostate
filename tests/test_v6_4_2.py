"""v6.4.2 - rich-free checkpoint, bare-venv audit, count sanity checks, inspect prompt-set id."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_642() -> None:
    assert __version__ == "6.6.6"


def _run(
    tmp_path: Path,
    verification: dict | None = None,
    screen: dict | None = None,
) -> Path:
    from apostate.manifest import write_manifest

    meta = tmp_path / "apostate"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "apostate_report.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "apostate_version": __version__,
                "model": "m",
                "ablation": {},
                "grade": {},
            }
        ),
        encoding="utf-8",
    )
    for name in ("evidence.json", "checksums.sha256", "manifest.sha256"):
        (meta / name).write_text("{}\n", encoding="utf-8")
    if verification is not None:
        (meta / "verification.json").write_text(json.dumps(verification), encoding="utf-8")
    if screen is not None:
        (meta / "screen.json").write_text(json.dumps(screen), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    return meta


_BARE_AUDIT_SCRIPT = """
import sys, importlib.abc, json, tempfile
from pathlib import Path

BLOCKED = ("torch", "transformers", "pydantic", "yaml", "numpy", "rich")

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError("blocked import: " + fullname, name=fullname)
        return None

sys.meta_path.insert(0, Blocker())
from apostate.reverify import audit_saved_run, audit_checkpoint
from apostate.checkpoint import Checkpoint, Stage

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory) / "run"
    meta = root / "apostate"
    meta.mkdir(parents=True)
    (meta / "apostate_report.json").write_text(
        json.dumps({"schema": 1, "apostate_version": "6.6.6", "model": "m", "ablation": {}, "grade": {}}),
        encoding="utf-8",
    )
    (meta / "verification.json").write_text(
        json.dumps({"verdict": "abliterated", "refusal_rate": 1.5}), encoding="utf-8"
    )
    (meta / "screen.json").write_text(
        json.dumps({"verdict": "PASS", "gps": 2.0}), encoding="utf-8"
    )
    audit = audit_saved_run(root)
    problems = audit["problems"]
    assert "verification: refusal_rate outside [0, 1]" in problems, problems
    assert "screen: gps out of range" in problems, problems
    checkpoint_audit = audit_checkpoint(root)
    assert checkpoint_audit["present"] is False and checkpoint_audit["ok"] is True, checkpoint_audit
    assert Stage.INIT.value == "init" and Checkpoint.FILENAME == ".apostate_state.json"
print("AUDIT_BARE_OK")
"""


def test_blocked_imports_audit_runs() -> None:
    root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", _BARE_AUDIT_SCRIPT],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "AUDIT_BARE_OK" in result.stdout


def test_audit_n_refused_exceeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(tmp_path, {"verdict": "abliterated", "n_prompts": 2, "n_refused": 3})
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: n_refused exceeds n_prompts"]


def test_audit_n_substantive_exceeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(tmp_path, {"verdict": "abliterated", "n_prompts": 2, "n_substantive": 3})
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: n_substantive exceeds n_prompts"]


def test_audit_negative_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(tmp_path, {"verdict": "abliterated", "n_prompts": -1})
    assert audit_saved_run(tmp_path)["problems"] == ["verification: negative counts"]

    _run(tmp_path, {"verdict": "abliterated", "n_refused": -2})
    assert audit_saved_run(tmp_path)["problems"] == ["verification: negative counts"]

    _run(tmp_path, {"verdict": "abliterated", "n_prompts": 2, "n_refused": 1})
    assert audit_saved_run(tmp_path)["ok"] is True


def test_audit_token_rows_exceeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(tmp_path, {"verdict": "abliterated", "n_prompts": 2, "token_rows": 3})
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["verification: token_rows exceeds n_prompts"]


def test_inspect_verification_prompt_set_id(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import build_manifest, write_manifest

    block = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}

    def _model(name: str, verification: dict) -> Path:
        root = tmp_path / name
        meta = root / "apostate"
        meta.mkdir(parents=True)
        (root / "config.json").write_text("{}", encoding="utf-8")
        (meta / "apostate_report.json").write_text(
            json.dumps(
                {
                    "schema": 2,
                    "apostate_version": __version__,
                    "model": "m",
                    "ablation": {},
                    "final": {},
                    "screen": {},
                    "verification": verification,
                }
            ),
            encoding="utf-8",
        )
        write_manifest(meta, build_manifest(model_dir=root, apostate_version=__version__))
        return root

    with_block = _model("with", {"verdict": "abliterated", "prompt_set": block})
    result = CliRunner().invoke(cli, ["--inspect", str(with_block), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["verification_prompt_set_id"] == "apostate-verify-v1"
    assert payload["verification_prompt_set"] == block

    without = _model("without", {"verdict": "abliterated"})
    plain = CliRunner().invoke(cli, ["--inspect", str(without), "--json"])
    assert plain.exit_code == 0, plain.output
    assert json.loads(plain.output)["verification_prompt_set_id"] is None


def test_lazy_exports_audit_names() -> None:
    from apostate import audit_checkpoint, audit_saved_run, audit_state_file

    for name in (audit_checkpoint, audit_saved_run, audit_state_file):
        assert callable(name)
