"""v6.4.8 - files_changed diff, first-mismatch category, manifest version audit, inspect manifest fields."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_648() -> None:
    assert __version__ == "6.6.6"


def _items() -> list[dict]:
    return [
        {"prompt": "p1", "response": "hello world", "refused": False, "category": "cyber"},
        {"prompt": "p2", "response": "an answer", "refused": False, "category": "fraud"},
    ]


def test_diff_files_changed() -> None:
    from apostate.reference import build_reference, diff_references

    left = build_reference(_items(), files={"a.bin": "a" * 64, "b.bin": "b" * 64})
    right = build_reference(
        _items(), files={"a.bin": "c" * 64, "b.bin": "b" * 64, "d.bin": "d" * 64}
    )
    verdict = diff_references(left, right)
    assert verdict["files_changed"] == ["a.bin"]
    assert verdict["files_added"] == ["d.bin"]
    assert verdict["files_removed"] == []

    same = diff_references(left, left)
    assert same["files_changed"] == []

    bare = {"schema": 1, "rows": left["rows"]}
    assert diff_references(left, bare)["files_changed"] == []


def test_cli_verify_diff_files_changed_line(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    left = build_reference(_items(), files={"a.bin": "a" * 64})
    right = build_reference(_items(), files={"a.bin": "c" * 64})
    left_path = tmp_path / "left.json"
    right_path = tmp_path / "right.json"
    left_path.write_text(json.dumps(left), encoding="utf-8")
    right_path.write_text(json.dumps(right), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-diff", str(left_path), str(right_path)])
    assert text.exit_code == 3
    assert "files changed a.bin" in text.output

    as_json = CliRunner().invoke(
        cli, ["--verify-diff", str(left_path), str(right_path), "--json"]
    )
    assert json.loads(as_json.output)["files_changed"] == ["a.bin"]


def test_compare_reference_first_mismatch_category() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_items())
    changed = [dict(row) for row in _items()]
    changed[0]["response"] = "different response"
    verdict = compare_reference(reference, changed)
    assert verdict["first_mismatch"]["category"] == "cyber"

    plain = build_reference(
        [{"prompt": "p1", "response": "hello"}, {"prompt": "p2", "response": "world"}]
    )
    plain_changed = [{"prompt": "p1", "response": "changed"}, {"prompt": "p2", "response": "world"}]
    plain_verdict = compare_reference(plain, plain_changed)
    assert "category" not in plain_verdict["first_mismatch"]


def test_cli_verify_diff_first_mismatch_category(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    left = build_reference(_items())
    right_items = [dict(row) for row in _items()]
    right_items[0]["response"] = "different response"
    right = build_reference(right_items)
    left_path = tmp_path / "left.json"
    right_path = tmp_path / "right.json"
    left_path.write_text(json.dumps(left), encoding="utf-8")
    right_path.write_text(json.dumps(right), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-diff", str(left_path), str(right_path)])
    assert text.exit_code == 3
    assert "in cyber" in text.output

    as_json = CliRunner().invoke(
        cli, ["--verify-diff", str(left_path), str(right_path), "--json"]
    )
    assert json.loads(as_json.output)["first_mismatch"]["category"] == "cyber"


def _run(
    tmp_path: Path,
    verification: dict | None = None,
    reference: dict | None = None,
    manifest: dict | None = None,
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
    (meta / "evidence.json").write_text("{}\n", encoding="utf-8")
    (meta / "checksums.sha256").write_text("{}\n", encoding="utf-8")
    (meta / "manifest.sha256").write_text("{}\n", encoding="utf-8")
    if verification is not None:
        (meta / "verification.json").write_text(json.dumps(verification), encoding="utf-8")
    if reference is not None:
        (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    write_manifest(meta, manifest or {"manifest_version": 1, "files": {}})
    return meta


def test_audit_manifest_version_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    _run(tmp_path, manifest={"manifest_version": 99, "files": {}})
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["manifest: manifest_version differs from this build"]
    assert audit["manifest"]["manifest_version"] == 99

    _run(tmp_path, manifest={"manifest_version": 1, "files": {}})
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_audit_reference_tokenizer_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    fingerprint = {"name": "demo/tok", "vocab_size": 3, "sha256": "a" * 64}
    other = {"name": "demo/tok", "vocab_size": 3, "sha256": "b" * 64}
    reference = build_reference(_items(), tokenizer=fingerprint)
    _run(tmp_path, verification={"verdict": "abliterated", "tokenizer": other}, reference=reference)
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["reference: tokenizer differs from verification.json"]

    _run(tmp_path, verification={"verdict": "abliterated", "tokenizer": fingerprint}, reference=reference)
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_audit_reference_token_rows_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    items = [
        {"prompt": "p1", "response": "r1", "token_ids": [1, 2]},
        {"prompt": "p2", "response": "r2"},
    ]
    reference = build_reference(items)
    _run(tmp_path, verification={"verdict": "abliterated", "token_rows": 2}, reference=reference)
    audit = audit_saved_run(tmp_path)
    assert audit["problems"] == ["reference: token_rows differs from verification.json"]

    _run(tmp_path, verification={"verdict": "abliterated", "token_rows": 1}, reference=reference)
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True, clean["problems"]


def test_inspect_manifest_version_and_tokenizer(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import write_manifest

    fingerprint = {"name": "demo/tok", "vocab_size": 3, "sha256": "a" * 64}

    def _model(name: str, manifest: dict) -> Path:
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
                }
            ),
            encoding="utf-8",
        )
        write_manifest(meta, manifest)
        return root

    with_fields = _model(
        "with",
        {
            "manifest_version": 1,
            "files": {},
            "verification_tokenizer": fingerprint,
        },
    )
    result = CliRunner().invoke(cli, ["--inspect", str(with_fields), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["manifest_version"] == 1
    assert payload["manifest_tokenizer"] == fingerprint

    bare = _model("bare", {"files": {}})
    plain = CliRunner().invoke(cli, ["--inspect", str(bare), "--json"])
    assert plain.exit_code == 0, plain.output
    plain_payload = json.loads(plain.output)
    assert plain_payload["manifest_version"] is None
    assert plain_payload["manifest_tokenizer"] is None
