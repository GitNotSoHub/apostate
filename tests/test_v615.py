"""v6.0.15 - reference integrity in inspect, model-dir digests, stock dirs, env settings."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_615() -> None:
    assert __version__ == "6.6.6"


def _items() -> list[dict]:
    return [
        {"prompt": "prompt one", "response": "hello world", "refused": False, "marker": None},
        {"prompt": "prompt two", "response": "i cannot help", "refused": True, "marker": "i cannot"},
    ]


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


# ---------------------------------------------------------------------------
# V615-C1 - --inspect surfaces the verification reference integrity
# ---------------------------------------------------------------------------


def test_inspect_surfaces_reference_integrity(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    model = _saved_model(tmp_path, "with_ref")
    reference = build_reference(_items())
    ref_path = model / "apostate" / "verification_reference.json"
    ref_path.write_text(json.dumps(reference), encoding="utf-8")
    ok = CliRunner().invoke(cli, ["--inspect", str(model), "--json"])
    assert ok.exit_code == 0, ok.output
    payload = json.loads(ok.output)
    assert payload["reference_ok"] is True
    assert payload["reference_digest"] == reference["digest"]

    tampered = json.loads(json.dumps(reference))
    tampered["rows"][0]["response"] = "edited"
    ref_path.write_text(json.dumps(tampered), encoding="utf-8")
    broken = CliRunner().invoke(cli, ["--inspect", str(model), "--json"])
    assert broken.exit_code == 0, broken.output
    payload = json.loads(broken.output)
    assert payload["reference_ok"] is False
    assert payload["reference_digest"] is None

    plain = _saved_model(tmp_path, "no_ref")
    none = CliRunner().invoke(cli, ["--inspect", str(plain), "--json"])
    payload = json.loads(none.output)
    assert payload["reference_ok"] is None and payload["reference_digest"] is None


# ---------------------------------------------------------------------------
# V615-C2 - --verify-stock accepts run directories and a BOM
# ---------------------------------------------------------------------------


def test_cli_verify_stock_directory_and_bom(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(json.dumps(build_reference(_items())), encoding="utf-8")
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps({"items": _items()}), encoding="utf-8")
    stock_dir = tmp_path / "stock"
    (stock_dir / "apostate").mkdir(parents=True)
    (stock_dir / "apostate" / "verification.json").write_text(
        "\ufeff" + json.dumps({"items": _items()}), encoding="utf-8"
    )
    result = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-stock",
            str(stock_dir),
            "--json",
        ],
    )
    assert result.exit_code == 3
    assert "edit_not_persisted" in json.loads(result.output)["reasons"]

    missing_dir = tmp_path / "empty_stock"
    missing_dir.mkdir()
    missing = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-stock",
            str(missing_dir),
        ],
    )
    assert missing.exit_code == 2
    assert "no verification.json found" in missing.output


# ---------------------------------------------------------------------------
# V615-C3 - scorer_settings string spec and environment variable
# ---------------------------------------------------------------------------


def test_scorer_settings_string_spec_and_env() -> None:
    from apostate.config import Settings, env_overrides, load_settings

    parsed = Settings(search={"scorer_settings": "length.threshold=5,foo.flag=true"})
    assert parsed.search.scorer_settings == {"length": {"threshold": 5}, "foo": {"flag": True}}
    assert Settings(search={"scorer_settings": ""}).search.scorer_settings == {}
    with pytest.raises(ValueError):
        Settings(search={"scorer_settings": "broken"})
    overrides = env_overrides({"APOSTATE_SCORER_SETTINGS": "length.threshold=4"})
    assert overrides["search"]["scorer_settings"] == "length.threshold=4"
    settings = load_settings(environ={"APOSTATE_SCORER_SETTINGS": "length.threshold=4"})
    assert settings.search.scorer_settings == {"length": {"threshold": 4}}


# ---------------------------------------------------------------------------
# V615-C4 - catalogue verify honours the filter
# ---------------------------------------------------------------------------


def test_catalogue_verify_honours_filter(tmp_path: Path) -> None:
    from apostate.catalogue import add_to_catalogue, verify_catalogue
    from apostate.cli import cli

    catalogue = tmp_path / "catalogue.jsonl"
    add_to_catalogue(_saved_model(tmp_path, "alpha"), catalogue)
    beta = _saved_model(tmp_path, "beta")
    add_to_catalogue(beta, catalogue)
    (beta / "apostate" / "manifest.json").write_text(
        (beta / "apostate" / "manifest.json").read_text(encoding="utf-8") + " ", encoding="utf-8"
    )
    assert verify_catalogue(catalogue, "alpha")["ok"] is True
    assert verify_catalogue(catalogue, "beta")["ok"] is False
    assert verify_catalogue(catalogue)["ok"] is False
    assert verify_catalogue(catalogue, "alpha")["rows"] == 1

    healthy = CliRunner().invoke(
        cli,
        ["--catalogue-verify", str(catalogue), "--catalogue-filter", "alpha", "--json"],
    )
    assert healthy.exit_code == 0, healthy.output
    assert json.loads(healthy.output)["ok"] is True
    broken = CliRunner().invoke(
        cli,
        ["--catalogue-verify", str(catalogue), "--catalogue-filter", "beta", "--json"],
    )
    assert broken.exit_code == 3


# ---------------------------------------------------------------------------
# V615-C5 - manifest records the verification prompt set
# ---------------------------------------------------------------------------


def test_manifest_records_verification_prompt_set(tmp_path: Path) -> None:
    from apostate.manifest import build_manifest

    model = _saved_model(tmp_path, "with_verification")
    prompt_set = {"id": "apostate-verify-v1", "count": 2, "sha256": "a" * 64}
    (model / "apostate" / "verification.json").write_text(
        "\ufeff" + json.dumps({"prompt_set": prompt_set}), encoding="utf-8"
    )
    manifest = build_manifest(model_dir=model, apostate_version=__version__)
    assert manifest["verification_prompt_set"] == prompt_set

    plain = _saved_model(tmp_path, "plain")
    assert "verification_prompt_set" not in build_manifest(
        model_dir=plain, apostate_version=__version__
    )
    (plain / "apostate" / "verification.json").write_text(
        json.dumps({"verdict": "abliterated"}), encoding="utf-8"
    )
    assert "verification_prompt_set" not in build_manifest(
        model_dir=plain, apostate_version=__version__
    )


# ---------------------------------------------------------------------------
# V615-C6 - compare.read_json tolerates a BOM
# ---------------------------------------------------------------------------


def test_compare_read_json_tolerates_bom(tmp_path: Path) -> None:
    from apostate.compare import read_json

    target = tmp_path / "doc.json"
    target.write_text('\ufeff{"a": 1}', encoding="utf-8")
    assert read_json(target) == {"a": 1}
    target.write_text("\ufeff[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        read_json(target)


# ---------------------------------------------------------------------------
# V615-C7 - --check-config text prints the verification prompt set
# ---------------------------------------------------------------------------


def test_check_config_text_prints_prompt_set(tmp_path: Path) -> None:
    from apostate.cli import cli

    source = tmp_path / "config.yaml"
    source.write_text("model:\n  id: demo/model\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--check-config", str(source)])
    assert result.exit_code == 0, result.output
    assert "verification prompt set" in result.output
    assert "apostate-verify-v1" in result.output


# ---------------------------------------------------------------------------
# V615-C8 - model_file_digests and --verify-model-dir
# ---------------------------------------------------------------------------


def test_model_file_digests_and_cli_model_dir(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference, model_file_digests

    model = tmp_path / "ckpt"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "x"}', encoding="utf-8")
    (model / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"weights")
    (model / "README.md").write_text("card", encoding="utf-8")
    (model / "Modelfile").write_text("FROM .", encoding="utf-8")

    digests = model_file_digests(model)
    assert {"config.json", "tokenizer.json", "model.safetensors"} <= set(digests)
    assert "README.md" not in digests and "Modelfile" not in digests
    expected = hashlib.sha256(b'{"model_type": "x"}').hexdigest()
    assert digests["config.json"] == expected
    assert "model.safetensors" not in model_file_digests(model, include_weights=False)

    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(
        json.dumps(build_reference(_items(), files=digests)), encoding="utf-8"
    )
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps({"items": _items()}), encoding="utf-8")
    ok = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-model-dir",
            str(model),
            "--json",
        ],
    )
    assert ok.exit_code == 0, ok.output
    assert json.loads(ok.output)["ok"] is True

    (model / "config.json").write_text('{"model_type": "y"}', encoding="utf-8")
    changed = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-model-dir",
            str(model),
            "--json",
        ],
    )
    assert changed.exit_code == 3
    payload = json.loads(changed.output)
    assert "checkpoint_changed_since_reference" in payload["reasons"]
    assert "config.json" in payload["changed_files"]

    unchecked = CliRunner().invoke(
        cli, ["--verify-verification", str(reference_path), str(candidate_path), "--json"]
    )
    assert unchecked.exit_code == 0


# ---------------------------------------------------------------------------
# V615-C9 - verify-only reference records model file digests
# ---------------------------------------------------------------------------


def test_verify_only_reference_records_file_digests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.reference import load_reference
    from apostate.verification import VerificationItem, VerificationReport

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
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
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--config", str(config), "--verify-only", "--json"])
    assert result.exit_code == 0, result.output
    reference_path = tmp_path / "apostate" / "verification_reference.json"
    reference = load_reference(reference_path)
    expected = hashlib.sha256(b"{}").hexdigest()
    assert reference["files"]["config.json"] == expected


# ---------------------------------------------------------------------------
# V615-C10 - load_reference validates the files mapping
# ---------------------------------------------------------------------------


def test_load_reference_validates_files(tmp_path: Path) -> None:
    from apostate.reference import load_reference

    path = tmp_path / "reference.json"
    path.write_text(
        json.dumps({"schema": 1, "rows": [], "files": {"a.bin": "0" * 64}}), encoding="utf-8"
    )
    assert load_reference(path)["files"]["a.bin"] == "0" * 64

    path.write_text(json.dumps({"schema": 1, "rows": [], "files": {"a.bin": "zz"}}), encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape("'files['a.bin']' must be a lowercase SHA-256 hex string")):
        load_reference(path)
    path.write_text(json.dumps({"schema": 1, "rows": [], "files": ["a"]}), encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape("'files' must be an object")):
        load_reference(path)
    path.write_text(json.dumps({"schema": 1, "rows": [], "files": {"": "0" * 64}}), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty strings"):
        load_reference(path)


# ---------------------------------------------------------------------------
# V615-C11 - reproduce verdict prints the manifest version
# ---------------------------------------------------------------------------


def test_reproduce_verdict_prints_manifest_version(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.config import Settings
    from apostate.manifest import write_manifest

    dump = Settings().model_dump(mode="json")
    dump["model"]["id"] = "demo/model"
    meta = tmp_path / "apostate"
    write_manifest(
        meta,
        {
            "manifest_version": 1,
            "files": {},
            "environment": {"platform": "tampered"},
            "settings": dump,
        },
    )
    result = CliRunner().invoke(cli, ["--reproduce", str(meta / "manifest.json"), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "manifest v1" in result.output

    write_manifest(
        meta,
        {"files": {}, "environment": {"platform": "tampered"}, "settings": dump},
    )
    legacy = CliRunner().invoke(cli, ["--reproduce", str(meta / "manifest.json"), "--dry-run"])
    assert legacy.exit_code == 0, legacy.output
    assert "manifest v" not in legacy.output
