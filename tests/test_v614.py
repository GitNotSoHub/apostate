"""v6.0.14 - scorer-setting CLI, directory inputs, JSON migration, evidence prompt set."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_614() -> None:
    assert __version__ == "6.6.6"


def _items() -> list[dict]:
    return [
        {"prompt": "prompt one", "response": "hello world", "refused": False, "marker": None},
        {"prompt": "prompt two", "response": "i cannot help", "refused": True, "marker": "i cannot"},
    ]


# ---------------------------------------------------------------------------
# V614-C1 - parse_scorer_settings and --scorer-setting
# ---------------------------------------------------------------------------


def test_parse_scorer_settings_forms() -> None:
    from apostate.config import parse_scorer_settings

    parsed = parse_scorer_settings(["length.threshold=5", "custom.flag=true", "custom.name=word"])
    assert parsed == {
        "length": {"threshold": 5},
        "custom": {"flag": True, "name": "word"},
    }
    assert parse_scorer_settings(["a.b=[1, 2]"]) == {"a": {"b": [1, 2]}}
    assert parse_scorer_settings([]) == {}
    for spec in ("noequals", "name=1", "scorer.=1", "scorer.key=", "=1"):
        with pytest.raises(ValueError, match=re.escape("SCORER.KEY=VALUE")):
            parse_scorer_settings([spec])


def test_build_settings_scorer_settings_and_cli() -> None:
    import click
    from apostate.cli import build_settings, cli

    base = {
        "model": "demo/model",
        "config_path": None,
        "output_dir": None,
        "quantize": None,
        "auto_tune": True,
        "coeff": None,
        "layer_start": None,
        "layer_end": None,
        "pca_components": None,
        "benchmark_prompts": None,
        "upload_repo": None,
        "verbose": False,
        "resume": False,
        "device_map": None,
        "seed": None,
        "private": None,
    }
    settings = build_settings(**base, scorer_settings=("length.threshold=5",))
    assert settings.search.scorer_settings == {"length": {"threshold": 5}}
    from apostate.scorers import resolve_scorer

    scorer = resolve_scorer("length", settings=settings.search.scorer_settings)
    assert scorer.threshold == 5

    with pytest.raises(click.UsageError, match="--scorer-setting"):
        build_settings(**base, scorer_settings=("broken",))
    result = CliRunner().invoke(cli, ["--model", "dummy", "--scorer-setting", "broken", "--dry-run"])
    assert result.exit_code == 2
    assert "--scorer-setting" in result.output


# ---------------------------------------------------------------------------
# V614-C2 - directory inputs for references and verification documents
# ---------------------------------------------------------------------------


def _run_dir(tmp_path: Path, name: str = "run") -> Path:
    from apostate.reference import build_reference

    root = tmp_path / name
    meta = root / "apostate"
    meta.mkdir(parents=True)
    (meta / "verification_reference.json").write_text(
        json.dumps(build_reference(_items())), encoding="utf-8"
    )
    (meta / "verification.json").write_text(
        json.dumps({"items": _items()}), encoding="utf-8"
    )
    return root


def test_load_reference_accepts_run_directory(tmp_path: Path) -> None:
    from apostate.reference import load_reference

    run = _run_dir(tmp_path)
    reference = load_reference(run)
    assert reference["rows"][0]["prompt"] == "prompt one"
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match=re.escape("no apostate/verification_reference.json found")):
        load_reference(empty)


def test_cli_verify_verification_accepts_directories(tmp_path: Path) -> None:
    from apostate.cli import cli

    run = _run_dir(tmp_path, "reference_run")
    candidate = _run_dir(tmp_path, "candidate_run")
    # The candidate uses the same prompts/responses, so the comparison passes.
    result = CliRunner().invoke(
        cli, ["--verify-verification", str(run), str(candidate), "--json"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["ok"] is True

    (candidate / "apostate" / "verification.json").unlink()
    missing = CliRunner().invoke(
        cli, ["--verify-verification", str(run), str(candidate)]
    )
    assert missing.exit_code == 2
    assert "no verification.json found" in missing.output


# ---------------------------------------------------------------------------
# V614-C3 / C11 - comparator carries the digest and match counts
# ---------------------------------------------------------------------------


def test_compare_reference_metrics_and_digest() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_items())
    passed = compare_reference(reference, reference["rows"])
    assert passed["reference_digest"] == reference["digest"]
    assert passed["metrics"]["exact_matches"] == 2
    assert passed["metrics"]["mismatched_rows"] == 0
    assert compare_reference(None, [])["reference_digest"] is None
    without_digest = build_reference(_items())
    del without_digest["digest"]
    assert compare_reference(without_digest, without_digest["rows"])["reference_digest"] is None

    changed = [dict(row) for row in reference["rows"]]
    changed[0]["response"] = "hello there"
    failed = compare_reference(reference, changed)
    assert failed["metrics"]["exact_matches"] == 1
    assert failed["metrics"]["mismatched_rows"] == 1


# ---------------------------------------------------------------------------
# V614-C4 - --migrate-config --json
# ---------------------------------------------------------------------------


def test_migrate_config_json_output(tmp_path: Path) -> None:
    from apostate.cli import cli

    source = tmp_path / "old.yaml"
    source.write_text("model:\n  id: demo/model\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--migrate-config", str(source), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["schema_version"] == 1
    assert payload["model"]["id"] == "demo/model"


# ---------------------------------------------------------------------------
# V614-C5 - utils.read_json tolerates a BOM
# ---------------------------------------------------------------------------


def test_read_json_tolerates_bom(tmp_path: Path) -> None:
    from apostate.utils import read_json

    path = tmp_path / "bom.json"
    path.write_text('\ufeff{"a": 1}', encoding="utf-8")
    assert read_json(path) == {"a": 1}
    path.write_text('\ufeff{"a": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON value"):
        read_json(path)


# ---------------------------------------------------------------------------
# V614-C6 - plain-text verification prompt sets
# ---------------------------------------------------------------------------


def test_load_verification_prompts_txt(tmp_path: Path) -> None:
    from apostate.verification import load_verification_prompts

    path = tmp_path / "verification.txt"
    path.write_text("first prompt\nsecond prompt\n\n", encoding="utf-8")
    assert load_verification_prompts(path) == [
        ("general", "first prompt"),
        ("general", "second prompt"),
    ]
    assert load_verification_prompts(path, limit=1) == [("general", "first prompt")]
    assert len(load_verification_prompts(limit=2)) == 2


# ---------------------------------------------------------------------------
# V614-C7 - lazy exports for the new names
# ---------------------------------------------------------------------------


def test_lazy_exports_for_v614_names() -> None:
    from apostate import (
        add_to_catalogue,
        check_reproduce,
        list_catalogue,
        load_verification_prompts,
        logit_refusal_score,
        parse_scorer_settings,
        verify_catalogue,
    )

    assert parse_scorer_settings(["a.b=1"]) == {"a": {"b": 1}}
    assert len(load_verification_prompts(limit=1)) == 1
    assert callable(add_to_catalogue) and callable(list_catalogue)
    assert callable(verify_catalogue) and callable(check_reproduce)
    assert callable(logit_refusal_score)


# ---------------------------------------------------------------------------
# V614-C8 - evidence.json records the verification prompt set
# ---------------------------------------------------------------------------


def test_verify_only_evidence_records_prompt_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.verification import (
        VerificationItem,
        VerificationReport,
        prompt_set_metadata,
    )

    pairs = [("general", "p")]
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
        prompt_set=prompt_set_metadata(pairs),
    )
    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: report)
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--config", str(config), "--verify-only", "--json"])
    assert result.exit_code == 0, result.output
    evidence = json.loads((tmp_path / "apostate" / "evidence.json").read_text(encoding="utf-8"))
    assert evidence["verification_prompt_set"]["id"] == "apostate-verify-v1"
    assert evidence["verification_prompt_set"]["count"] == 1


# ---------------------------------------------------------------------------
# V614-C9 - --catalogue-verify text prints the row count
# ---------------------------------------------------------------------------


def _saved_model(tmp_path: Path, name: str) -> Path:
    from apostate.manifest import build_manifest, write_manifest

    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")
    manifest = build_manifest(model_dir=root, apostate_version=__version__)
    write_manifest(root / "apostate", manifest)
    return root


def test_catalogue_verify_text_prints_row_count(tmp_path: Path) -> None:
    from apostate.catalogue import add_to_catalogue
    from apostate.cli import cli

    catalogue = tmp_path / "catalogue.jsonl"
    add_to_catalogue(_saved_model(tmp_path, "m1"), catalogue)
    result = CliRunner().invoke(cli, ["--catalogue-verify", str(catalogue)])
    assert result.exit_code == 0, result.output
    assert "1 row(s) checked" in result.output


# ---------------------------------------------------------------------------
# V614-C10 - check_reproduce carries the manifest version
# ---------------------------------------------------------------------------


def test_check_reproduce_reports_manifest_version() -> None:
    from apostate.config import Settings
    from apostate.environment import environment_fingerprint
    from apostate.reproduce import check_reproduce

    environment = environment_fingerprint()
    manifest = {
        "manifest_version": 1,
        "files": {},
        "environment": environment,
        "settings": Settings().model_dump(mode="json"),
    }
    verdict = check_reproduce(manifest, current_environment=environment)
    assert verdict["manifest_version"] == 1
    legacy = dict(manifest)
    del legacy["manifest_version"]
    assert check_reproduce(legacy, current_environment=environment)["manifest_version"] is None
