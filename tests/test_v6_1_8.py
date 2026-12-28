"""v6.1.8 - checksum manifest resolution, checksum audit, refresh checksums."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_618() -> None:
    assert __version__ == "6.6.6"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_checksums(root: Path, names: list[str]) -> Path:
    meta = root / "apostate"
    meta.mkdir(parents=True, exist_ok=True)
    lines = [f"{_digest(root / name)}  {name}" for name in names]
    manifest = meta / "checksums.sha256"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return manifest


# ---------------------------------------------------------------------------
# V618-C1 - audit_checksums
# ---------------------------------------------------------------------------


def test_audit_checksums_parses_and_rehashes(tmp_path: Path) -> None:
    from apostate.reverify import audit_checksums

    root = tmp_path / "run"
    meta = root / "apostate"
    meta.mkdir(parents=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (meta / "verification.json").write_text('{"verdict": "abliterated"}', encoding="utf-8")
    manifest = _write_checksums(root, ["config.json", "apostate/verification.json"])
    # A placeholder line without the two-space separator is ignored.
    with manifest.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("{}\n")
    good = audit_checksums(root)
    assert good["present"] is True
    assert good["entries"] == 2
    assert good["verified"] == 2
    assert good["problems"] == []

    (root / "config.json").write_text('{"edited": true}', encoding="utf-8")
    modified = audit_checksums(root)
    assert modified["verified"] == 1
    assert modified["problems"] == ["modified config.json"]

    (root / "config.json").unlink()
    missing = audit_checksums(root)
    assert "missing config.json" in missing["problems"]

    bad = tmp_path / "bad"
    (bad / "apostate").mkdir(parents=True)
    (bad / "apostate" / "checksums.sha256").write_text("zz  a.bin\n", encoding="utf-8")
    malformed = audit_checksums(bad)
    assert malformed["problems"] == ["malformed line 1"]
    assert malformed["entries"] == 0

    empty = tmp_path / "nothing"
    empty.mkdir()
    assert audit_checksums(empty)["present"] is False


# ---------------------------------------------------------------------------
# V618-C2 - audit_saved_run checks the checksum manifest
# ---------------------------------------------------------------------------


def _write_run(tmp_path: Path, report: dict | None = None) -> Path:
    meta = tmp_path / "apostate"
    meta.mkdir(parents=True, exist_ok=True)
    payload = report or {
        "schema": 1,
        "apostate_version": __version__,
        "model": "demo/model",
        "ablation": {},
        "grade": {},
    }
    (meta / "apostate_report.json").write_text(json.dumps(payload), encoding="utf-8")
    for name in ("evidence.json", "checksums.sha256", "manifest.json", "manifest.sha256"):
        (meta / name).write_text("{}\n", encoding="utf-8")
    return meta


def test_audit_saved_run_checks_checksums(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    _write_run(tmp_path)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    placeholder = audit_saved_run(tmp_path)
    assert placeholder["ok"] is True
    assert placeholder["checksums"]["entries"] == 0

    _write_checksums(tmp_path, ["apostate/evidence.json"])
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True
    assert clean["checksums"] == {
        "present": True,
        "entries": 1,
        "verified": 1,
        "problems": [],
    }

    (tmp_path / "apostate" / "evidence.json").write_text(
        '{"tampered": true}', encoding="utf-8"
    )
    dirty = audit_saved_run(tmp_path)
    assert dirty["ok"] is False
    assert "checksums: modified apostate/evidence.json" in dirty["problems"]
    assert dirty["checksums"]["verified"] == 0


# ---------------------------------------------------------------------------
# V618-C3 / C4 - --verify-checksums resolves the metadata manifest, --json
# ---------------------------------------------------------------------------


def test_cli_verify_checksums_resolves_metadata_manifest(tmp_path: Path) -> None:
    from apostate.cli import cli

    root = tmp_path / "run"
    meta = root / "apostate"
    meta.mkdir(parents=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    _write_checksums(root, ["config.json"])

    as_json = CliRunner().invoke(cli, ["--model", str(root), "--verify-checksums", "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["ok"] is True
    assert payload["verified"] == 1
    assert payload["total"] == 1
    assert payload["results"] == {"config.json": True}
    manifest_path = Path(payload["manifest"])
    assert manifest_path.name == "checksums.sha256"
    assert manifest_path.parent.name == "apostate"

    text = CliRunner().invoke(cli, ["--model", str(root), "--verify-checksums"])
    assert text.exit_code == 0, text.output
    assert "1/1 verified" in text.output
    assert "ok config.json" in text.output
    assert str(meta / "checksums.sha256") in text.output.replace("\n", "")

    (root / "config.json").write_text('{"changed": true}', encoding="utf-8")
    bad_json = CliRunner().invoke(cli, ["--model", str(root), "--verify-checksums", "--json"])
    assert bad_json.exit_code == 3
    payload = json.loads(bad_json.output)
    assert payload["ok"] is False
    assert payload["results"] == {"config.json": False}

    bad_text = CliRunner().invoke(cli, ["--model", str(root), "--verify-checksums"])
    assert bad_text.exit_code == 3
    assert "FAILED" in bad_text.output


def test_cli_verify_checksums_root_fallback_and_missing(tmp_path: Path) -> None:
    from apostate.cli import cli

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "a.bin").write_bytes(b"actual")
    (legacy / "checksums.sha256").write_text("0" * 64 + "  a.bin\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--model", str(legacy), "--verify-checksums"])
    assert result.exit_code == 3
    assert "FAILED" in result.output

    empty = tmp_path / "no_manifest"
    empty.mkdir()
    missing = CliRunner().invoke(cli, ["--model", str(empty), "--verify-checksums"])
    assert missing.exit_code == 1
    assert "no checksum manifest" in missing.output


# ---------------------------------------------------------------------------
# V618-C5 / C6 - refresh_manifest refreshes checksums.sha256
# ---------------------------------------------------------------------------


def test_refresh_manifest_refreshes_checksums(tmp_path: Path) -> None:
    from apostate.manifest import build_manifest, refresh_manifest, verify_manifest, write_manifest
    from apostate.utils import verify_checksums

    root = tmp_path / "run"
    meta = root / "apostate"
    meta.mkdir(parents=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")
    (meta / "apostate_report.json").write_text("{}", encoding="utf-8")
    (meta / "evidence.json").write_text("{}", encoding="utf-8")
    (meta / "verification.json").write_text(
        json.dumps({"verdict": "abliterated"}), encoding="utf-8"
    )
    _write_checksums(
        root,
        ["config.json", "model.safetensors", "apostate/evidence.json", "apostate/verification.json"],
    )
    write_manifest(meta, build_manifest(model_dir=root, apostate_version=__version__))

    (meta / "verification.json").write_text(
        json.dumps({"verdict": "refusal-intact"}), encoding="utf-8"
    )
    stale = verify_checksums(root, manifest="apostate/checksums.sha256")
    assert stale["apostate/verification.json"] is False

    assert refresh_manifest(root) is True
    assert verify_manifest(root) == []
    results = verify_checksums(root, manifest="apostate/checksums.sha256")
    assert results and all(results.values())
    assert "apostate/verification.json" in results
    assert "apostate/manifest.json" in results
    manifest = json.loads((meta / "manifest.json").read_text(encoding="utf-8"))
    assert "apostate/checksums.sha256" not in manifest["files"]

    plain = tmp_path / "plain"
    (plain / "apostate").mkdir(parents=True)
    (plain / "config.json").write_text("{}", encoding="utf-8")
    (plain / "apostate" / "manifest.json").write_text(
        json.dumps({"files": {}, "manifest_version": 1}), encoding="utf-8"
    )
    assert refresh_manifest(plain) is True
    assert not (plain / "apostate" / "checksums.sha256").exists()


def _prepared_run(tmp_path: Path) -> Path:
    from apostate.manifest import build_manifest, write_manifest

    run = tmp_path / "run"
    meta = run / "apostate"
    meta.mkdir(parents=True)
    (run / "config.json").write_text("{}", encoding="utf-8")
    (run / "model.safetensors").write_bytes(b"weights")
    (meta / "apostate_report.json").write_text("{}", encoding="utf-8")
    (meta / "evidence.json").write_text("{}", encoding="utf-8")
    (meta / "verification.json").write_text(
        json.dumps({"verdict": "refusal-intact"}), encoding="utf-8"
    )
    (meta / "screen.json").write_text(json.dumps({"verdict": "FAIL"}), encoding="utf-8")
    _write_checksums(run, ["config.json", "apostate/evidence.json", "apostate/verification.json"])
    write_manifest(meta, build_manifest(model_dir=run, apostate_version=__version__))
    return run


def test_verify_only_refreshes_checksums(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.manifest import verify_manifest
    from apostate.utils import verify_checksums
    from apostate.verification import VerificationItem, VerificationReport

    run = _prepared_run(tmp_path)
    report = VerificationReport(
        n_prompts=1,
        n_refused=0,
        n_substantive=1,
        mean_tokens=2.0,
        categories={"general": (0, 1)},
        verdict="abliterated",
        items=(
            VerificationItem(
                category="general",
                prompt="p",
                response="an answer",
                refused=False,
                marker=None,
                substantive=True,
                tokens=2,
            ),
        ),
    )
    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: report)
    result = CliRunner().invoke(cli, ["--model", str(run), "--verify-only", "--json"])
    assert result.exit_code == 0, result.output
    assert verify_manifest(run) == []
    results = verify_checksums(run, manifest="apostate/checksums.sha256")
    assert results and all(results.values())


# ---------------------------------------------------------------------------
# V618-C7 / C8 / C9 - inspect checksum status, verify-run bits, lazy export
# ---------------------------------------------------------------------------


def _saved_model(tmp_path: Path, name: str = "model") -> Path:
    from apostate.manifest import build_manifest, write_manifest

    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")
    manifest = build_manifest(model_dir=root, apostate_version=__version__)
    write_manifest(root / "apostate", manifest)
    meta = root / "apostate"
    meta.mkdir(exist_ok=True)
    (meta / "apostate_report.json").write_text(
        json.dumps(
            {
                "schema": 2,
                "apostate_version": __version__,
                "model": "m",
                "ablation": {},
                "final": {},
                "screen": {},
            }
        ),
        encoding="utf-8",
    )
    return root


def test_inspect_surfaces_checksum_status(tmp_path: Path) -> None:
    from apostate.cli import cli

    model = _saved_model(tmp_path, "with_checksums")
    _write_checksums(model, ["config.json"])
    ok = CliRunner().invoke(cli, ["--inspect", str(model), "--json"])
    assert ok.exit_code == 0, ok.output
    payload = json.loads(ok.output)
    assert payload["checksums_ok"] is True
    assert payload["checksums_entries"] == 1

    (model / "config.json").write_text('{"tampered": true}', encoding="utf-8")
    bad = CliRunner().invoke(cli, ["--inspect", str(model), "--json"])
    payload = json.loads(bad.output)
    assert payload["checksums_ok"] is False
    assert payload["checksums_entries"] == 1

    plain = _saved_model(tmp_path, "plain_checksums")
    none = CliRunner().invoke(cli, ["--inspect", str(plain), "--json"])
    payload = json.loads(none.output)
    assert payload["checksums_ok"] is None
    assert payload["checksums_entries"] is None


def test_cli_verify_run_prints_checksums(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli

    _write_run(tmp_path)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _write_checksums(tmp_path, ["apostate/evidence.json"])
    result = CliRunner().invoke(cli, ["--verify-run", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "checksums 1/1" in result.output


def test_lazy_exports_for_v618_names(tmp_path: Path) -> None:
    from apostate import audit_checksums

    empty = tmp_path / "empty"
    empty.mkdir()
    assert audit_checksums(empty)["present"] is False
