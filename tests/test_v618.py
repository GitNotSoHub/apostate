"""v6.0.18 - reference round-trip: prompt-set preservation, record, summary, coverage."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_618() -> None:
    assert __version__ == "6.6.6"


def _fingerprint() -> dict:
    return {"name": "demo/tok", "vocab_size": 4, "sha256": "e" * 64}


def _verification_doc() -> dict:
    from apostate.verification import prompt_set_metadata

    pairs = [("general", "p1"), ("cyber", "p2")]
    return {
        "items": [
            {
                "category": "general",
                "prompt": "p1",
                "response": "first answer here",
                "refused": False,
                "marker": None,
                "substantive": True,
                "tokens": 3,
                "token_ids": [1, 2],
            },
            {
                "category": "cyber",
                "prompt": "p2",
                "response": "second answer",
                "refused": False,
                "marker": None,
                "substantive": True,
                "tokens": 2,
                "token_ids": [3, 4],
            },
        ],
        "prompt_set": prompt_set_metadata(pairs),
        "tokenizer": _fingerprint(),
    }


# ---------------------------------------------------------------------------
# V618-C1 / C2 - prompt-set preservation and the verify-only round-trip
# ---------------------------------------------------------------------------


def test_build_reference_preserves_prompt_set_block() -> None:
    from apostate.reference import build_reference
    from apostate.verification import prompt_set_metadata

    pairs = [("general", "p1"), ("cyber", "p2")]
    block = prompt_set_metadata(pairs)
    items = [
        {"prompt": "p1", "response": "r1", "category": "general"},
        {"prompt": "p2", "response": "r2", "category": "cyber"},
    ]
    reference = build_reference(items, prompt_set=block)
    assert reference["prompt_set"] == block
    # The computed block hashes prompts only; the report block hashes pairs.
    assert build_reference(items)["prompt_set"] != block
    for bad, needle in (
        ("nope", "'prompt_set' must be an object"),
        ({"id": "", "count": 0, "sha256": "a" * 64}, "'prompt_set.id' must be a non-empty string"),
        (
            {"id": "x", "count": -1, "sha256": "a" * 64},
            "'prompt_set.count' must be a non-negative integer",
        ),
        ({"id": "x", "count": 1, "sha256": "zz"}, "'prompt_set.sha256' must be a lowercase SHA-256 hex string"),
    ):
        with pytest.raises(ValueError, match=re.escape(needle)):
            build_reference(items, prompt_set=bad)  # type: ignore[arg-type]


def test_verify_only_reference_matches_its_verification(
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
                token_ids=(3, 4),
            ),
        ),
        prompt_set=prompt_set_metadata(pairs),
        tokenizer={"name": "demo/tok", "vocab_size": 2, "sha256": "d" * 64},
    )
    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: report)
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--config", str(config), "--verify-only", "--json"])
    assert result.exit_code == 0, result.output
    reference_path = tmp_path / "apostate" / "verification_reference.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    assert reference["prompt_set"] == report.prompt_set
    assert reference["tokenizer"] == report.tokenizer

    # A reference recorded from the run compares clean against the run's own
    # verification.json: same prompt-set digest, same tokenizer, same rows.
    check = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(tmp_path / "apostate" / "verification.json"),
            "--json",
        ],
    )
    assert check.exit_code == 0, check.output
    payload = json.loads(check.output)
    assert payload["ok"] is True
    assert payload["reasons"] == []

    text = CliRunner().invoke(cli, ["--config", str(config), "--verify-only"])
    assert text.exit_code == 0, text.output
    assert "tokenizer" in text.output
    assert "demo/tok" in text.output


# ---------------------------------------------------------------------------
# V618-C3 - reference_from_verification
# ---------------------------------------------------------------------------


def test_reference_from_verification_blocks() -> None:
    from apostate.reference import reference_from_verification

    payload = _verification_doc()
    reference = reference_from_verification(payload)
    assert reference["prompt_set"] == payload["prompt_set"]
    assert reference["tokenizer"] == payload["tokenizer"]
    assert reference["rows"][0]["token_ids"] == [1, 2]
    assert reference["rows"][1]["category"] == "cyber"

    override = reference_from_verification(
        payload,
        prompt_set={"id": "custom", "count": 2, "sha256": "b" * 64},
        tokenizer={"name": "other", "vocab_size": 1, "sha256": "c" * 64},
        files={"x.bin": "d" * 64},
    )
    assert override["prompt_set"]["id"] == "custom"
    assert override["tokenizer"]["name"] == "other"
    assert override["files"] == {"x.bin": "d" * 64}

    bare = reference_from_verification({"rows": [{"prompt": "p", "response": "r"}]})
    assert bare["prompt_set"]["count"] == 1
    assert "tokenizer" not in bare

    with pytest.raises(ValueError, match="verification document must be an object"):
        reference_from_verification([])
    with pytest.raises(ValueError, match=re.escape("'prompt_set.id'")):
        reference_from_verification(
            {"items": [], "prompt_set": {"id": "", "count": 0, "sha256": "a" * 64}}
        )


# ---------------------------------------------------------------------------
# V618-C4 - compare_reference token_mismatches
# ---------------------------------------------------------------------------


def test_compare_reference_token_mismatches_list() -> None:
    from apostate.reference import build_reference, compare_reference

    items = [
        {"prompt": "p1", "response": "r1", "token_ids": [1, 2]},
        {"prompt": "p2", "response": "r2", "token_ids": [3, 4]},
        {"prompt": "p3", "response": "r3", "token_ids": [5, 6]},
    ]
    reference = build_reference(items)
    assert compare_reference(reference, items)["token_mismatches"] == []
    changed = [dict(row) for row in items]
    changed[1]["token_ids"] = [3, 9]
    changed[2]["token_ids"] = [5, 8]
    verdict = compare_reference(reference, changed)
    assert verdict["token_mismatches"] == [1, 2]
    assert verdict["mismatches"] == []
    assert compare_reference(None, [])["token_mismatches"] == []


# ---------------------------------------------------------------------------
# V618-C5 / C6 - CLI --record-reference and --verify-summary
# ---------------------------------------------------------------------------


def test_cli_record_reference_from_run_directory(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import load_reference

    run = tmp_path / "run"
    meta = run / "apostate"
    meta.mkdir(parents=True)
    (meta / "verification.json").write_text(
        json.dumps(_verification_doc()), encoding="utf-8"
    )

    result = CliRunner().invoke(cli, ["--record-reference", str(run)])
    assert result.exit_code == 0, result.output
    assert "reference recorded" in result.output
    destination = meta / "verification_reference.json"
    assert destination.is_file()
    reference = load_reference(destination)
    assert reference["prompt_set"] == _verification_doc()["prompt_set"]
    assert reference["tokenizer"] == _fingerprint()
    assert reference["rows"][0]["token_ids"] == [1, 2]
    assert reference["rows"][0]["category"] == "general"

    again = CliRunner().invoke(cli, ["--record-reference", str(run)])
    assert again.exit_code == 2
    assert "already exists" in again.output


def test_cli_record_reference_honours_model_dir_and_tokenizer(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import load_reference

    run = tmp_path / "run2"
    meta = run / "apostate"
    meta.mkdir(parents=True)
    (run / "config.json").write_text("{}", encoding="utf-8")
    (meta / "verification.json").write_text(
        json.dumps(_verification_doc()), encoding="utf-8"
    )
    fingerprint = tmp_path / "tok.json"
    fingerprint.write_text(
        json.dumps({"name": "other/tok", "vocab_size": 9, "sha256": "f" * 64}),
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        cli,
        [
            "--record-reference",
            str(meta / "verification.json"),
            "--verify-model-dir",
            str(run),
            "--verify-tokenizer",
            str(fingerprint),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["files"] == 1
    assert payload["tokenizer"]["name"] == "other/tok"
    reference = load_reference(meta / "verification_reference.json")
    assert "config.json" in reference["files"]


def test_cli_record_reference_errors(tmp_path: Path) -> None:
    from apostate.cli import cli

    empty = tmp_path / "empty"
    empty.mkdir()
    missing_doc = CliRunner().invoke(cli, ["--record-reference", str(empty)])
    assert missing_doc.exit_code == 2
    assert "no verification.json found" in missing_doc.output

    absent = CliRunner().invoke(cli, ["--record-reference", str(tmp_path / "nope")])
    assert absent.exit_code == 2
    assert "no such verification.json or run directory" in absent.output

    bad_dir = tmp_path / "bad"
    (bad_dir / "apostate").mkdir(parents=True)
    (bad_dir / "apostate" / "verification.json").write_text("[1, 2]", encoding="utf-8")
    bad = CliRunner().invoke(cli, ["--record-reference", str(bad_dir)])
    assert bad.exit_code == 2
    assert "verification document must be an object" in bad.output


def test_cli_verify_summary(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference, summarise_reference

    reference = build_reference(
        [{"prompt": "p", "response": "r", "token_ids": [1]}],
        files={"config.json": "c" * 64},
        tokenizer={"name": "demo/tok", "vocab_size": 2, "sha256": "a" * 64},
    )
    meta = tmp_path / "run" / "apostate"
    meta.mkdir(parents=True)
    path = meta / "verification_reference.json"
    path.write_text(json.dumps(reference), encoding="utf-8")

    as_json = CliRunner().invoke(cli, ["--verify-summary", str(tmp_path / "run"), "--json"])
    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.output) == summarise_reference(reference)

    text = CliRunner().invoke(cli, ["--verify-summary", str(path)])
    assert text.exit_code == 0, text.output
    assert "with token ids" in text.output
    assert "demo/tok" in text.output
    assert "1 file digest(s)" in text.output

    bad = tmp_path / "bad_reference.json"
    bad.write_text(json.dumps({"schema": 9}), encoding="utf-8")
    failed = CliRunner().invoke(cli, ["--verify-summary", str(bad)])
    assert failed.exit_code == 2
    assert "unsupported verification reference schema" in failed.output


# ---------------------------------------------------------------------------
# V618-C7..C10 - report token coverage, inspect files, from_run, lazy exports
# ---------------------------------------------------------------------------


def test_verification_report_token_coverage() -> None:
    from apostate.verification import VerificationItem, VerificationReport

    def item(token_ids: tuple[int, ...]) -> VerificationItem:
        return VerificationItem(
            category="general",
            prompt="p",
            response="an answer",
            refused=False,
            marker=None,
            substantive=True,
            tokens=2,
            token_ids=token_ids,
        )

    report = VerificationReport(
        n_prompts=2,
        n_refused=0,
        n_substantive=2,
        mean_tokens=2.0,
        categories={"general": (0, 2)},
        verdict="abliterated",
        items=(item((1, 2)), item(())),
    )
    assert report.token_rows == 1
    assert report.token_coverage == 0.5
    payload = report.to_dict()
    assert payload["token_rows"] == 1
    assert payload["token_coverage"] == 0.5
    empty = VerificationReport(
        n_prompts=0,
        n_refused=0,
        n_substantive=0,
        mean_tokens=0.0,
        categories={},
        verdict="uncensored-only",
    )
    assert empty.token_rows == 0
    assert empty.token_coverage == 0.0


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


def test_inspect_surfaces_reference_files(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    model = _saved_model(tmp_path, "with_files")
    reference = build_reference(
        [{"prompt": "p", "response": "r"}], files={"config.json": "b" * 64}
    )
    (model / "apostate" / "verification_reference.json").write_text(
        json.dumps(reference), encoding="utf-8"
    )
    result = CliRunner().invoke(cli, ["--inspect", str(model), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["reference_files"] == 1

    plain = _saved_model(tmp_path, "no_files")
    none = CliRunner().invoke(cli, ["--inspect", str(plain), "--json"])
    assert json.loads(none.output)["reference_files"] is None


def test_from_run_loads_saved_config(tmp_path: Path) -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    settings = Settings.from_mapping(
        {"model": {"id": "demo/model"}, "hardware": {"auto": False}}
    )
    meta = tmp_path / "run" / "apostate"
    meta.mkdir(parents=True)
    settings.to_yaml(meta / "apostate_config.yaml")
    (meta / "apostate_report.json").write_text("{}", encoding="utf-8")
    session = Apostate.from_run(tmp_path / "run")
    assert session.settings.model.id == "demo/model"
    with pytest.raises(FileNotFoundError):
        Apostate.from_run(tmp_path / "empty")


def test_lazy_exports_for_v618_names() -> None:
    from apostate import reference_from_verification

    reference = reference_from_verification({"items": [{"prompt": "p", "response": "r"}]})
    assert reference["schema"] == 1
