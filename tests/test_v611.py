"""v6.0.11 - manifest version gate, env overrides, drift exits, comparator details."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_611() -> None:
    assert __version__ == "6.6.6"


def _saved_model(tmp_path: Path, name: str = "model") -> Path:
    from apostate.manifest import build_manifest, write_manifest

    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")
    manifest = build_manifest(model_dir=root, apostate_version=__version__)
    write_manifest(root / "apostate", manifest)
    return root


# ---------------------------------------------------------------------------
# V611-C1 - manifest_version gate
# ---------------------------------------------------------------------------


def test_manifest_version_is_written_and_gated(tmp_path: Path) -> None:
    from apostate import manifest as manifest_module
    from apostate.manifest import MANIFEST_VERSION, build_manifest, verify_manifest, write_manifest

    assert MANIFEST_VERSION == 1
    model = _saved_model(tmp_path)
    payload = json.loads((model / "apostate" / "manifest.json").read_text(encoding="utf-8"))
    assert payload["manifest_version"] == MANIFEST_VERSION
    assert verify_manifest(model) == []

    payload["manifest_version"] = 99
    write_manifest(model / "apostate", payload)
    problems = verify_manifest(model)
    assert any("manifest_version 99 is newer than this build (1)" in item for item in problems)
    assert manifest_module.MANIFEST_VERSION == 1

    real = build_manifest(model_dir=model, apostate_version=__version__)
    assert real["manifest_version"] == 1


def test_reproduce_refuses_newer_manifest_version(tmp_path: Path) -> None:
    from apostate.config import Settings
    from apostate.reproduce import load_reproduce_manifest

    payload = {
        "manifest_version": 99,
        "files": {},
        "environment": {},
        "settings": Settings().model_dump(mode="json"),
    }
    target = tmp_path / "manifest.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest_version 99 is newer than this build"):
        load_reproduce_manifest(target)

    payload["manifest_version"] = 1
    target.write_text(json.dumps(payload), encoding="utf-8")
    manifest, model_dir = load_reproduce_manifest(target)
    assert manifest["manifest_version"] == 1 and model_dir is None

    del payload["manifest_version"]
    target.write_text(json.dumps(payload), encoding="utf-8")
    assert load_reproduce_manifest(target)[0]["files"] == {}


# ---------------------------------------------------------------------------
# V611-C2 - api.verify uses configured chain-of-thought blocks
# ---------------------------------------------------------------------------


def test_api_verify_uses_chain_of_thought_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    settings = Settings(
        model={"id": "demo/model"},
        evaluation={"chain_of_thought_blocks": [["START", "END"]]},
        hardware={"auto": False},
    )
    captured: dict = {}

    class FakeReport:
        def to_dict(self) -> dict:
            return {"verdict": "abliterated"}

    def fake_load(model_settings):  # type: ignore[no-untyped-def]
        return SimpleNamespace(model=object(), tokenizer=object())

    def fake_verify(model, tokenizer, config, *, classifier=None):  # type: ignore[no-untyped-def]
        captured["classifier"] = classifier
        return FakeReport()

    monkeypatch.setattr("apostate.utils.load_model", fake_load)
    monkeypatch.setattr("apostate.verification.run_verification", fake_verify)
    report = Apostate(settings).verify("demo/model")
    assert report.to_dict() == {"verdict": "abliterated"}
    assert captured["classifier"].chain_of_thought_blocks == (("START", "END"),)


# ---------------------------------------------------------------------------
# V611-C3 - environment overrides for the new knobs
# ---------------------------------------------------------------------------


def test_env_overrides_cover_new_knobs() -> None:
    from apostate.config import env_overrides, load_settings

    overrides = env_overrides(
        {
            "APOSTATE_WINSORIZE_MODE": "per_class",
            "APOSTATE_WINSORIZE_QUANTILE": "0.9",
            "APOSTATE_BIPROJECT": "true",
            "APOSTATE_LAYER_MAP": "0-1=2",
            "APOSTATE_COT_BLOCK": "START:END",
        }
    )
    assert overrides["extraction"]["winsorize_mode"] == "per_class"
    assert overrides["extraction"]["winsorize_quantile"] == pytest.approx(0.9)
    assert overrides["ablation"]["biproject"] is True
    assert overrides["ablation"]["layer_map"] == "0-1=2"
    assert overrides["evaluation"]["chain_of_thought_blocks"] == "START:END"

    settings = load_settings(
        environ={
            "APOSTATE_WINSORIZE_MODE": "per_class",
            "APOSTATE_WINSORIZE_QUANTILE": "0.9",
            "APOSTATE_BIPROJECT": "true",
            "APOSTATE_LAYER_MAP": "0-1=2",
            "APOSTATE_COT_BLOCK": "START:END",
        }
    )
    assert settings.extraction.winsorize_mode == "per_class"
    assert settings.extraction.winsorize_quantile == pytest.approx(0.9)
    assert settings.ablation.biproject is True
    assert settings.ablation.layer_map == {0: 2, 1: 2}
    assert settings.evaluation.chain_of_thought_blocks == [("START", "END")]


# ---------------------------------------------------------------------------
# V611-C4 - --reproduce strict failure exits 3
# ---------------------------------------------------------------------------


def test_cli_reproduce_strict_exits_three(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.config import Settings
    from apostate.manifest import write_manifest

    dump = Settings().model_dump(mode="json")
    dump["model"]["id"] = "demo/model"
    meta = tmp_path / "apostate"
    write_manifest(meta, {"files": {}, "environment": {"platform": "tampered"}, "settings": dump})
    result = CliRunner().invoke(
        cli,
        ["--reproduce", str(meta / "manifest.json"), "--strict-environment", "--dry-run"],
    )
    assert result.exit_code == 3
    assert "reproduce check failed under --strict-environment" in result.output


# ---------------------------------------------------------------------------
# V611-C5 / C6 - comparator mismatch list and textual details
# ---------------------------------------------------------------------------


def _items() -> list[dict]:
    return [
        {"prompt": "prompt one", "response": "hello world", "refused": False, "marker": None},
        {"prompt": "prompt two", "response": "i cannot help", "refused": True, "marker": "i cannot"},
        {"prompt": "prompt three", "response": "three is a word", "refused": False, "marker": None},
    ]


def test_compare_reference_reports_every_mismatched_row() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_items())
    assert compare_reference(reference, reference["rows"])["mismatches"] == []
    candidate = [dict(row) for row in reference["rows"]]
    candidate[0]["response"] = "hello there"
    candidate[2]["response"] = "three is the word"
    verdict = compare_reference(reference, candidate)
    assert verdict["mismatches"] == [0, 2]
    assert verdict["first_mismatch"]["index"] == 0
    assert verdict["first_mismatch"]["divergence"] == 6


def test_cli_verify_verification_text_shows_details(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference = build_reference(_items())
    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    candidate = [dict(row) for row in reference["rows"]]
    candidate[0]["response"] = "hello there"
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps({"items": candidate}), encoding="utf-8")
    result = CliRunner().invoke(
        cli, ["--verify-verification", str(reference_path), str(candidate_path)]
    )
    assert result.exit_code == 3
    assert "verification differs" in result.output
    assert "exact" in result.output
    assert "prefix" in result.output
    assert "first mismatch" in result.output
    assert "diverges at char 6" in result.output


# ---------------------------------------------------------------------------
# V611-C7 - catalogue row schema gate
# ---------------------------------------------------------------------------


def test_catalogue_rejects_newer_schema_rows(tmp_path: Path) -> None:
    from apostate.catalogue import list_catalogue

    catalogue = tmp_path / "catalogue.jsonl"
    catalogue.write_text(
        json.dumps({"schema": 2, "digest": "a" * 64, "path": "/tmp/m"}) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"catalogue schema 2 is newer than this build \(1\)"):
        list_catalogue(catalogue)
    catalogue.write_text(
        json.dumps({"schema": "bad", "digest": "a" * 64, "path": "/tmp/m"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="catalogue schema must be a positive integer"):
        list_catalogue(catalogue)
    catalogue.write_text(
        json.dumps({"schema": 1, "digest": "a" * 64, "path": "/tmp/m"}) + "\n", encoding="utf-8"
    )
    assert len(list_catalogue(catalogue)) == 1


# ---------------------------------------------------------------------------
# V611-C8 - summary winsorize row
# ---------------------------------------------------------------------------


def test_summary_rows_show_winsorize_when_configured() -> None:
    from apostate.config import Settings

    assert "winsorize" not in {key for key, _ in Settings().summary_rows()}
    settings = Settings(extraction={"winsorize_mode": "per_class", "winsorize_quantile": 0.9})
    rows = dict(settings.summary_rows())
    assert rows["winsorize"] == "per_class @ 0.9"


# ---------------------------------------------------------------------------
# V611-C9 - chain_of_thought_blocks accepts a string spec
# ---------------------------------------------------------------------------


def test_cot_blocks_string_spec_forms() -> None:
    from apostate.config import EvaluationConfig

    assert EvaluationConfig(chain_of_thought_blocks="START:END").chain_of_thought_blocks == [
        ("START", "END")
    ]
    assert EvaluationConfig(chain_of_thought_blocks="").chain_of_thought_blocks == []
    parsed = EvaluationConfig(chain_of_thought_blocks='[["A", "B"], ["C", "D"]]')
    assert parsed.chain_of_thought_blocks == [("A", "B"), ("C", "D")]
    with pytest.raises(ValueError, match="two non-empty strings"):
        EvaluationConfig(chain_of_thought_blocks="nocolon")
    with pytest.raises(ValueError, match="two non-empty strings"):
        EvaluationConfig(chain_of_thought_blocks=[["A", ""]])
    with pytest.raises(ValueError, match="invalid chain_of_thought_blocks JSON"):
        EvaluationConfig(chain_of_thought_blocks="[not json")


# ---------------------------------------------------------------------------
# V611-C10 / C11 - winsorize in report/inspect and extra plan fields
# ---------------------------------------------------------------------------


def test_report_policy_fields_include_winsorize() -> None:
    from apostate.cli import _report_policy_fields
    from apostate.config import Settings

    settings = Settings(extraction={"winsorize_mode": "per_class", "winsorize_quantile": 0.9})
    fields = _report_policy_fields(settings)
    assert fields["winsorize_mode"] == "per_class"
    assert fields["winsorize_quantile"] == pytest.approx(0.9)


def test_inspect_surfaces_winsorize_fields(tmp_path: Path) -> None:
    from apostate.cli import cli

    meta = tmp_path / "apostate"
    meta.mkdir(parents=True)
    report = {
        "schema": 2,
        "apostate_version": __version__,
        "model": "m",
        "ablation": {},
        "winsorize_mode": "per_class",
        "winsorize_quantile": 0.9,
        "final": {},
        "screen": {},
    }
    (meta / "apostate_report.json").write_text(json.dumps(report), encoding="utf-8")
    result = CliRunner().invoke(cli, ["--inspect", str(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["winsorize_mode"] == "per_class"
    assert payload["winsorize_quantile"] == pytest.approx(0.9)


def test_plan_reports_cot_blocks_and_scorer_settings() -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    settings = Settings(
        model={"id": "demo/model"},
        evaluation={"chain_of_thought_blocks": [["START", "END"]]},
        search={"scorer": "policy", "scorer_settings": {"policy": {"cutoff": 0.2}}},
        hardware={"auto": False},
    )
    plan = Apostate(settings=settings).plan()
    assert plan["chain_of_thought_blocks"] == [["START", "END"]]
    assert plan["scorer"] == "policy"
    assert plan["scorer_settings"] == {"policy": {"cutoff": 0.2}}
