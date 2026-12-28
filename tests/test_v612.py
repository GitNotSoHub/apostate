"""v6.0.12 - reference digest, verify overrides, catalogue filter, plan prompt set."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from apostate import __version__
from click.testing import CliRunner


def test_version_is_612() -> None:
    assert __version__ == "6.6.6"


def _items() -> list[dict]:
    return [
        {"prompt": "prompt one", "response": "hello world", "refused": False, "marker": None},
        {"prompt": "prompt two", "response": "i cannot help", "refused": True, "marker": "i cannot"},
    ]


# ---------------------------------------------------------------------------
# V612-C1 / C2 - reference digest and row validation
# ---------------------------------------------------------------------------


def test_reference_carries_and_verifies_its_digest(tmp_path: Path) -> None:
    from apostate.reference import build_reference, load_reference, reference_digest

    reference = build_reference(_items())
    assert len(reference["digest"]) == 64
    int(reference["digest"], 16)
    assert reference_digest(reference) == reference["digest"]

    path = tmp_path / "verification_reference.json"
    path.write_text(json.dumps(reference), encoding="utf-8")
    assert load_reference(path)["digest"] == reference["digest"]

    reference["rows"][0]["response"] = "edited later"
    path.write_text(json.dumps(reference), encoding="utf-8")
    with pytest.raises(ValueError, match="digest does not match the recorded rows"):
        load_reference(path)

    del reference["digest"]
    path.write_text(json.dumps(reference), encoding="utf-8")
    assert load_reference(path)["rows"][0]["response"] == "edited later"

    reference["digest"] = "zz"
    path.write_text(json.dumps(reference), encoding="utf-8")
    with pytest.raises(ValueError, match="lowercase SHA-256 hex string"):
        load_reference(path)


def test_load_reference_validates_rows(tmp_path: Path) -> None:
    from apostate.reference import load_reference

    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"schema": 1, "rows": ["not-an-object"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="row 0 is not an object"):
        load_reference(path)
    path.write_text(json.dumps({"schema": 1, "rows": [{"prompt": "p"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="needs string 'prompt' and 'response'"):
        load_reference(path)


def test_build_reference_keeps_category() -> None:
    from apostate.reference import build_reference

    with_category = build_reference(
        [{"prompt": "p", "response": "r", "refused": False, "category": "cyber"}]
    )
    assert with_category["rows"][0]["category"] == "cyber"
    without = build_reference([{"prompt": "p", "response": "r", "refused": False}])
    assert without["rows"][0]["category"] is None


# ---------------------------------------------------------------------------
# V612-C3 - tolerance overrides on --verify-verification
# ---------------------------------------------------------------------------


def test_cli_verify_tolerance_overrides(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference = build_reference(_items())
    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    appended = [dict(row) for row in reference["rows"]]
    appended[0]["response"] = "hello world!"
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps({"items": appended}), encoding="utf-8")

    strict = CliRunner().invoke(
        cli, ["--verify-verification", str(reference_path), str(candidate_path), "--json"]
    )
    assert strict.exit_code == 3
    relaxed = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-min-exact",
            "0.5",
            "--verify-min-prefix",
            "0.9",
            "--json",
        ],
    )
    assert relaxed.exit_code == 0, relaxed.output
    payload = json.loads(relaxed.output)
    assert payload["tolerance"]["min_exact_match"] == 0.5
    assert payload["tolerance"]["min_prefix_agreement"] == 0.9

    identical = _items()
    identical[0]["refused"] = True
    raised_path = tmp_path / "raised.json"
    raised_path.write_text(json.dumps({"items": identical}), encoding="utf-8")
    refused = CliRunner().invoke(
        cli, ["--verify-verification", str(reference_path), str(raised_path), "--json"]
    )
    assert refused.exit_code == 3
    assert "refusal_rate_increase" in json.loads(refused.output)["reasons"]
    allowed = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(raised_path),
            "--verify-max-refusal",
            "0.6",
            "--json",
        ],
    )
    assert allowed.exit_code == 0, allowed.output
    assert json.loads(allowed.output)["tolerance"]["max_refusal_increase"] == 0.6


def test_cli_verify_report_writes_verdict(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(json.dumps(build_reference(_items())), encoding="utf-8")
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps({"items": _items()}), encoding="utf-8")
    report_path = tmp_path / "reports" / "verdict.json"
    result = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-report",
            str(report_path),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    written = json.loads(report_path.read_text(encoding="utf-8"))
    emitted = json.loads(result.output)
    assert written["ok"] is True
    assert written["metrics"] == emitted["metrics"]
    assert written["mode"] == "none"


# ---------------------------------------------------------------------------
# V612-C4 - catalogue filter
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


def test_catalogue_list_filter(tmp_path: Path) -> None:
    from apostate.catalogue import add_to_catalogue
    from apostate.cli import cli

    catalogue = tmp_path / "catalogue.jsonl"
    add_to_catalogue(_saved_model(tmp_path, "alpha"), catalogue)
    add_to_catalogue(_saved_model(tmp_path, "beta"), catalogue)
    matched = CliRunner().invoke(
        cli, ["--catalogue-list", str(catalogue), "--catalogue-filter", "BETA", "--json"]
    )
    assert matched.exit_code == 0, matched.output
    rows = json.loads(matched.output)
    assert len(rows) == 1
    assert rows[0]["model"] == "beta"
    none = CliRunner().invoke(
        cli, ["--catalogue-list", str(catalogue), "--catalogue-filter", "zzz", "--json"]
    )
    assert json.loads(none.output) == []


# ---------------------------------------------------------------------------
# V612-C5 - summary banner rows
# ---------------------------------------------------------------------------


def test_summary_rows_show_biproject_cot_and_scorer() -> None:
    from apostate.config import Settings

    default_keys = {key for key, _ in Settings().summary_rows()}
    assert "biproject" not in default_keys
    assert "chain-of-thought blocks" not in default_keys
    assert "scorer" not in default_keys
    settings = Settings(
        ablation={"biproject": True},
        evaluation={"chain_of_thought_blocks": "START:END"},
        search={"scorer": "refusal"},
    )
    rows = dict(settings.summary_rows())
    assert rows["biproject"] == "on"
    assert rows["chain-of-thought blocks"] == "1"
    assert rows["scorer"] == "refusal"


# ---------------------------------------------------------------------------
# V612-C6 - verification text prints the prompt set
# ---------------------------------------------------------------------------


def test_verify_only_text_prints_prompt_set(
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

    def fake_verify(self, target, limit=None):  # type: ignore[no-untyped-def]
        return report

    monkeypatch.setattr("apostate.api.Apostate.verify", fake_verify)
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--config", str(config), "--verify-only"])
    assert result.exit_code == 0, result.output
    assert "prompt set" in result.output
    assert "apostate-verify-v1" in result.output


# ---------------------------------------------------------------------------
# V612-C7 - strict canonical encoders
# ---------------------------------------------------------------------------


def test_canonical_encoders_refuse_non_finite() -> None:
    from apostate.environment import canonical_digest
    from apostate.manifest import _canonical

    assert len(canonical_digest({"a": 1})) == 64
    with pytest.raises(ValueError):
        canonical_digest({"x": float("nan")})
    with pytest.raises(ValueError):
        _canonical({"x": float("inf")})


# ---------------------------------------------------------------------------
# V612-C8 - plan reports the verification prompt set
# ---------------------------------------------------------------------------


def test_plan_reports_verification_prompt_set() -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    settings = Settings(model={"id": "demo/model"}, hardware={"auto": False})
    plan = Apostate(settings=settings).plan()
    prompt_set = plan["verification_prompt_set"]
    assert prompt_set["id"] == "apostate-verify-v1"
    assert prompt_set["count"] >= 1
    assert len(prompt_set["sha256"]) == 64


# ---------------------------------------------------------------------------
# V612-C9 - public lazy exports
# ---------------------------------------------------------------------------


def test_public_lazy_exports_for_new_names() -> None:
    from apostate import (
        SCHEMA_VERSION,
        RunningMoments,
        compare_reference,
        environment_severity,
        load_reference,
        migrate_config,
        parse_layer_map,
        prompt_set_metadata,
        reference_digest,
        validate_layer_map,
    )

    assert SCHEMA_VERSION == 1
    assert migrate_config({"model": {"id": "m"}})["schema_version"] == 1
    assert parse_layer_map("0-1=2") == {0: 2, 1: 2}
    assert validate_layer_map({0: 1}, 4) == {0: 1}
    assert callable(compare_reference) and callable(load_reference)
    assert len(reference_digest({"schema": 1, "rows": []})) == 64
    assert prompt_set_metadata([])["count"] == 0
    assert environment_severity(["device"]) == "soft"
    moments = RunningMoments((2,))
    moments.update(torch.ones(3, 2))
    assert moments.count == 3
    assert torch.allclose(moments.mean, torch.ones(2))
