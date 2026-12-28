"""v6.4.3 - stdlib checkpoint save/load, screen gps report check, deduped verify-run bits."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_643() -> None:
    assert __version__ == "6.6.6"


_CHECKPOINT_BARE_SCRIPT = """
import sys, importlib.abc, tempfile, json
from pathlib import Path

BLOCKED = ("torch", "transformers", "pydantic", "yaml", "numpy", "rich")

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError("blocked import: " + fullname, name=fullname)
        return None

sys.meta_path.insert(0, Blocker())
from apostate.checkpoint import Checkpoint, CheckpointState, Stage

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory) / "run"
    checkpoint = Checkpoint(root, fingerprint="fp1", model="org/model", version="6.6.6")
    state = checkpoint.create()
    checkpoint.save(state)
    assert checkpoint.exists()
    loaded = checkpoint.load()
    assert loaded is not None
    assert loaded.fingerprint == "fp1" and loaded.model == "org/model"
    assert loaded.stage is Stage.INIT
    checkpoint.update(loaded, stage=Stage.SEARCHED)
    again = checkpoint.load()
    assert again is not None and again.stage is Stage.SEARCHED
    assert len(again.history) == 1 and again.history[0]["stage"] == "searched"
    checkpoint.path.write_text("not json", encoding="utf-8")
    assert checkpoint.load() is None
    checkpoint.path.write_text('{"version": "6.6.6", "fingerprint": "fp1", "model": "org/model", "stage": "init", "updated_at": NaN}', encoding="utf-8")
    assert checkpoint.load() is None
print("CHECKPOINT_BARE_OK")
"""


def test_checkpoint_roundtrip_bare_python() -> None:
    root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", _CHECKPOINT_BARE_SCRIPT],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CHECKPOINT_BARE_OK" in result.stdout


def test_checkpoint_roundtrip_in_process(tmp_path: Path) -> None:
    from apostate.checkpoint import Checkpoint, Stage

    checkpoint = Checkpoint(tmp_path / "run", fingerprint="fp1", model="m1")
    state = checkpoint.create()
    assert state.stage is Stage.INIT
    checkpoint.save(state)
    loaded = checkpoint.load()
    assert loaded is not None and loaded.fingerprint == "fp1"
    checkpoint.update(loaded, stage=Stage.APPLIED)
    again = checkpoint.load()
    assert again is not None and again.stage is Stage.APPLIED
    assert again.history and again.history[0]["fields"] == ["stage"]

    other = Checkpoint(tmp_path / "run", fingerprint="fp2", model="m1")
    assert other.load() is None
    with pytest.raises(RuntimeError, match="fingerprint"):
        other.load(strict=True)

    leftovers = [path.name for path in (tmp_path / "run").iterdir() if path.name.endswith(".tmp")]
    assert leftovers == []


def _run(tmp_path: Path, verification: dict | None = None, screen: dict | None = None,
         report: dict | None = None, reference: dict | None = None) -> Path:
    from apostate.manifest import write_manifest

    meta = tmp_path / "apostate"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "apostate_report.json").write_text(
        json.dumps(
            report
            or {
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
    if reference is not None:
        (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, {"manifest_version": 1, "files": {}})
    return meta


def test_audit_screen_report_gps_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    report = {
        "schema": 1,
        "apostate_version": __version__,
        "model": "m",
        "ablation": {},
        "grade": {},
        "screen": {"verdict": "PASS", "gps": 0.9},
    }
    _run(tmp_path, screen={"verdict": "PASS", "gps": 0.5}, report=report)
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["screen: report gps differs from screen.json"]

    report["screen"] = {"verdict": "PASS", "gps": 0.5}
    _run(tmp_path, screen={"verdict": "PASS", "gps": 0.5}, report=report)
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_cli_verify_run_bits_deduplicated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    reference = build_reference(
        [{"prompt": "p", "response": "r", "refused": False, "category": "cyber"}]
    )
    _run(tmp_path, verification={"verdict": "abliterated"}, reference=reference)
    text = CliRunner().invoke(cli, ["--verify-run", str(tmp_path)])
    assert text.exit_code == 0, text.output
    flattened = " ".join(text.output.split())
    assert flattened.count("verification abliterated") == 1
    assert flattened.count(f"reference {reference['digest'][:12]}") == 1
    assert "reference " not in flattened.replace(f"reference {reference['digest'][:12]}", "")


def test_lazy_exports_checkpoint_state_stage() -> None:
    from apostate import Checkpoint, CheckpointState, Stage
    from apostate.checkpoint import Checkpoint as ModuleCheckpoint

    assert Checkpoint is ModuleCheckpoint
    assert Stage.INIT.value == "init"
    state = CheckpointState(version="1", fingerprint="fp", model="m")
    assert state.stage is Stage.INIT
