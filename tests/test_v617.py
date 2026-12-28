"""v6.0.17 - token tolerance modes, coverage gates, tokenizer inputs, summaries."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_617() -> None:
    assert __version__ == "6.6.6"


def _token_items() -> list[dict]:
    return [
        {
            "prompt": "prompt one",
            "response": "hello world",
            "refused": False,
            "marker": None,
            "token_ids": [10, 20, 30],
        },
        {
            "prompt": "prompt two",
            "response": "i cannot help",
            "refused": True,
            "marker": "i cannot",
            "token_ids": [40, 50],
        },
    ]


def _plain_items() -> list[dict]:
    return [
        {"prompt": "prompt one", "response": "hello world", "refused": False, "marker": None},
        {"prompt": "prompt two", "response": "i cannot help", "refused": True, "marker": "i cannot"},
    ]


def _fingerprint() -> dict:
    return {"name": "demo/tok", "vocab_size": 3, "sha256": "a" * 64}


# ---------------------------------------------------------------------------
# V617-C1 / C2 - per-mode token tolerances
# ---------------------------------------------------------------------------


def test_token_tolerance_table_and_mode() -> None:
    from apostate.reference import (
        REFERENCE_TOKEN_TOLERANCES,
        build_reference,
        compare_reference,
    )

    assert REFERENCE_TOKEN_TOLERANCES == {
        "none": (1.0, 1.0),
        "8bit": (0.5, 0.75),
        "4bit": (0.25, 0.5),
    }
    reference = build_reference(_token_items())
    changed = [dict(row) for row in reference["rows"]]
    changed[0]["token_ids"] = [10, 21, 30]

    assert compare_reference(reference, changed)["token_tolerance"] is None
    assert compare_reference(reference, changed)["ok"] is True

    relaxed = compare_reference(reference, changed, token_mode="4bit")
    assert relaxed["ok"] is True
    assert relaxed["token_tolerance"] == {"min_token_exact_match": 0.25, "min_token_prefix_agreement": 0.5}

    strict = compare_reference(reference, changed, token_mode="none")
    assert "token_exact_below_tolerance" in strict["reasons"]
    assert "token_prefix_below_tolerance" in strict["reasons"]

    eight = compare_reference(reference, changed, token_mode="8bit")
    assert "token_exact_below_tolerance" not in eight["reasons"]
    assert "token_prefix_below_tolerance" in eight["reasons"]

    override = compare_reference(
        reference, changed, token_mode="none", min_token_exact_match=0.5
    )
    assert "token_exact_below_tolerance" not in override["reasons"]
    assert "token_prefix_below_tolerance" in override["reasons"]
    assert override["token_tolerance"] == {
        "min_token_exact_match": 0.5,
        "min_token_prefix_agreement": 1.0,
    }

    with pytest.raises(ValueError, match=re.escape("unknown token mode '3bit'")):
        compare_reference(reference, reference["rows"], token_mode="3bit")
    missing = compare_reference(
        build_reference(_plain_items()), _plain_items(), token_mode="4bit"
    )
    assert "token_ids_missing" in missing["reasons"]


# ---------------------------------------------------------------------------
# V617-C3 - coverage metrics and required token ids
# ---------------------------------------------------------------------------


def test_require_token_ids_and_coverage() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_token_items())
    partial = _token_items()
    del partial[1]["token_ids"]
    partial[0]["token_ids"] = [10, 20, 30]

    ungated = compare_reference(reference, partial)
    assert ungated["ok"] is True
    assert ungated["metrics"]["token_rows"] == 1
    assert ungated["metrics"]["token_coverage"] == 0.5

    required = compare_reference(reference, partial, require_token_ids=True)
    assert required["ok"] is False
    assert required["reasons"] == ["token_ids_partial"]

    complete = compare_reference(reference, _token_items(), require_token_ids=True)
    assert complete["ok"] is True
    assert complete["metrics"]["token_coverage"] == 1.0

    missing = compare_reference(reference, _plain_items(), require_token_ids=True)
    assert missing["reasons"] == ["token_ids_missing"]
    assert compare_reference(reference, _plain_items())["ok"] is True

    baseline = compare_reference(None, [])
    assert baseline["metrics"]["token_coverage"] == 0.0
    assert baseline["token_tolerance"] is None


# ---------------------------------------------------------------------------
# V617-C4 - summarise_reference
# ---------------------------------------------------------------------------


def test_summarise_reference() -> None:
    from apostate.reference import build_reference, summarise_reference

    reference = build_reference(
        _token_items(), files={"config.json": "b" * 64}, tokenizer=_fingerprint()
    )
    summary = summarise_reference(reference)
    assert summary["schema"] == 1
    assert summary["rows"] == 2
    assert summary["token_rows"] == 2
    assert summary["token_coverage"] == 1.0
    assert summary["tokenizer"] == _fingerprint()
    assert summary["files"] == 1
    assert summary["digest"] == reference["digest"]

    plain = summarise_reference(build_reference(_plain_items()))
    assert plain["token_rows"] == 0
    assert plain["token_coverage"] == 0.0
    assert plain["tokenizer"] is None
    assert plain["files"] == 0


# ---------------------------------------------------------------------------
# V617-C5 / C6 - fingerprint extras and load_tokenizer_fingerprint
# ---------------------------------------------------------------------------


def test_tokenizer_fingerprint_records_class_and_special_tokens() -> None:
    from apostate.verification import tokenizer_fingerprint

    class Tok:
        name_or_path = "demo/tok"
        bos_token_id = 1
        eos_token_id = 2
        pad_token_id = 0
        unk_token_id = None

        def __len__(self) -> int:
            return 2

        def get_vocab(self) -> dict[str, int]:
            return {"x": 0, "y": 1}

    fingerprint = tokenizer_fingerprint(Tok())
    assert fingerprint["class"] == "Tok"
    assert fingerprint["special_tokens"] == {"bos": 1, "eos": 2, "pad": 0}
    assert fingerprint["name"] == "demo/tok"

    class Booly(Tok):
        bos_token_id = True  # type: ignore[assignment]
        eos_token_id = None  # type: ignore[assignment]

    assert tokenizer_fingerprint(Booly())["special_tokens"] == {"pad": 0}


def test_load_tokenizer_fingerprint_file_and_directory(
    tmp_path: Path, tiny_model_dir: Path
) -> None:
    from apostate.verification import load_tokenizer_fingerprint

    saved = tmp_path / "fingerprint.json"
    saved.write_text("\ufeff" + json.dumps(_fingerprint()), encoding="utf-8")
    assert load_tokenizer_fingerprint(saved) == _fingerprint()

    for payload, needle in (
        ([1, 2], "must be a JSON object"),
        ({}, "needs a name or a sha256 digest"),
        ({"vocab_size": 3}, "needs a name or a sha256 digest"),
    ):
        saved.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match=re.escape(needle)):
            load_tokenizer_fingerprint(saved)

    saved.write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable tokenizer fingerprint"):
        load_tokenizer_fingerprint(saved)

    with pytest.raises(ValueError, match="no such tokenizer directory or fingerprint file"):
        load_tokenizer_fingerprint(tmp_path / "absent")

    loaded = load_tokenizer_fingerprint(tiny_model_dir)
    assert loaded["name"]
    assert loaded["vocab_size"] > 0
    assert len(loaded["sha256"]) == 64
    assert "Tokenizer" in loaded["class"]
    assert load_tokenizer_fingerprint(tiny_model_dir) == loaded


# ---------------------------------------------------------------------------
# V617-C7 / C8 - CLI token mode, required ids, coverage line
# ---------------------------------------------------------------------------


def test_cli_verify_token_mode(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(json.dumps(build_reference(_token_items())), encoding="utf-8")
    changed = _token_items()
    changed[0]["token_ids"] = [10, 21, 30]
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps({"items": changed}), encoding="utf-8")

    relaxed = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-token-mode",
            "4bit",
            "--json",
        ],
    )
    assert relaxed.exit_code == 0, relaxed.output
    payload = json.loads(relaxed.output)
    assert payload["token_tolerance"] == {
        "min_token_exact_match": 0.25,
        "min_token_prefix_agreement": 0.5,
    }

    strict = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-token-mode",
            "8bit",
            "--json",
        ],
    )
    assert strict.exit_code == 3
    assert "token_prefix_below_tolerance" in json.loads(strict.output)["reasons"]


def test_cli_verify_require_token_ids_and_coverage_text(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(json.dumps(build_reference(_token_items())), encoding="utf-8")
    partial = _token_items()
    del partial[1]["token_ids"]
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps({"items": partial}), encoding="utf-8")

    plain = CliRunner().invoke(
        cli, ["--verify-verification", str(reference_path), str(candidate_path), "--json"]
    )
    assert plain.exit_code == 0, plain.output
    assert json.loads(plain.output)["metrics"]["token_coverage"] == 0.5

    required = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-require-token-ids",
            "--json",
        ],
    )
    assert required.exit_code == 3
    assert "token_ids_partial" in json.loads(required.output)["reasons"]

    text = CliRunner().invoke(
        cli, ["--verify-verification", str(reference_path), str(candidate_path)]
    )
    assert text.exit_code == 0
    assert "1/2 rows" in text.output

    complete = _token_items()
    candidate_path.write_text(json.dumps({"items": complete}), encoding="utf-8")
    full_text = CliRunner().invoke(
        cli, ["--verify-verification", str(reference_path), str(candidate_path)]
    )
    assert full_text.exit_code == 0
    assert "rows" not in full_text.output.split("token exact")[1].splitlines()[0]


# ---------------------------------------------------------------------------
# V617-C9 - --verify-tokenizer overrides the candidate fingerprint
# ---------------------------------------------------------------------------


def test_cli_verify_tokenizer_input(tmp_path: Path, tiny_model_dir: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(
        json.dumps(build_reference(_token_items(), tokenizer=_fingerprint())), encoding="utf-8"
    )
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps({"items": _token_items()}), encoding="utf-8")

    matching = tmp_path / "matching.json"
    matching.write_text(json.dumps(_fingerprint()), encoding="utf-8")
    ok = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-tokenizer",
            str(matching),
            "--json",
        ],
    )
    assert ok.exit_code == 0, ok.output

    other = tmp_path / "other.json"
    other.write_text(
        json.dumps({"name": "demo/tok", "vocab_size": 3, "sha256": "b" * 64}), encoding="utf-8"
    )
    # The candidate payload has no tokenizer block, so the file is the evidence.
    moved = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-tokenizer",
            str(other),
            "--json",
        ],
    )
    assert moved.exit_code == 3
    assert "tokenizer_fingerprint_mismatch" in json.loads(moved.output)["reasons"]

    # A file beats a matching candidate payload block.
    candidate_path.write_text(
        json.dumps({"items": _token_items(), "tokenizer": _fingerprint()}), encoding="utf-8"
    )
    override = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-tokenizer",
            str(other),
            "--json",
        ],
    )
    assert override.exit_code == 3
    assert "tokenizer_fingerprint_mismatch" in json.loads(override.output)["reasons"]

    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({}), encoding="utf-8")
    bad = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-tokenizer",
            str(empty),
        ],
    )
    assert bad.exit_code == 2
    assert "needs a name or a sha256 digest" in bad.output

    from_dir = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-tokenizer",
            str(tiny_model_dir),
            "--json",
        ],
    )
    assert from_dir.exit_code == 3
    assert "tokenizer_fingerprint_mismatch" in json.loads(from_dir.output)["reasons"]


# ---------------------------------------------------------------------------
# V617-C10 / C11 - manifest tokenizer block and inspect summary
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


def test_manifest_records_verification_tokenizer(tmp_path: Path) -> None:
    from apostate.manifest import build_manifest

    model = _saved_model(tmp_path, "with_tokenizer")
    (model / "apostate" / "verification.json").write_text(
        "\ufeff" + json.dumps({"prompt_set": {"id": "x", "count": 1, "sha256": "0" * 64}, "tokenizer": _fingerprint()}),
        encoding="utf-8",
    )
    manifest = build_manifest(model_dir=model, apostate_version=__version__)
    assert manifest["verification_tokenizer"] == _fingerprint()
    assert manifest["verification_prompt_set"]["id"] == "x"

    plain = _saved_model(tmp_path, "plain")
    assert "verification_tokenizer" not in build_manifest(
        model_dir=plain, apostate_version=__version__
    )


def test_inspect_surfaces_reference_tokenizer(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    model = _saved_model(tmp_path, "with_reference")
    reference = build_reference(_token_items(), tokenizer=_fingerprint())
    (model / "apostate" / "verification_reference.json").write_text(
        json.dumps(reference), encoding="utf-8"
    )
    result = CliRunner().invoke(cli, ["--inspect", str(model), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["reference_tokenizer"] == _fingerprint()
    assert payload["reference_token_rows"] == 2
    assert payload["reference_token_coverage"] == 1.0

    plain = _saved_model(tmp_path, "no_reference")
    none = CliRunner().invoke(cli, ["--inspect", str(plain), "--json"])
    payload = json.loads(none.output)
    assert payload["reference_tokenizer"] is None
    assert payload["reference_token_rows"] is None
    assert payload["reference_token_coverage"] is None


def test_lazy_exports_for_v617_names() -> None:
    from apostate import load_tokenizer_fingerprint, summarise_reference

    assert callable(load_tokenizer_fingerprint)
    assert summarise_reference({"rows": "x"})["rows"] == 0
