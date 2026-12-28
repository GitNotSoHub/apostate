"""v6.1.0 - reference diffs, --analysis, reference audit, token coverage evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_610() -> None:
    assert __version__ == "6.6.6"


def _items() -> list[dict]:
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


def _fingerprint() -> dict:
    return {"name": "demo/tok", "vocab_size": 3, "sha256": "a" * 64}


def _prompt_block() -> dict:
    return {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}


# ---------------------------------------------------------------------------
# V610-C1 - diff_references
# ---------------------------------------------------------------------------


def test_diff_references_identical_and_changed() -> None:
    from apostate.reference import build_reference, diff_references

    reference = build_reference(
        _items(),
        tokenizer=_fingerprint(),
        prompt_set=_prompt_block(),
        files={"config.json": "c" * 64},
    )
    same = diff_references(reference, reference)
    assert same["ok"] is True
    assert same["candidate_digest"] == reference["digest"]
    assert same["files_added"] == [] and same["files_removed"] == []
    assert same["same_prompt_set"] is True
    assert same["same_tokenizer"] is True
    assert same["metrics"]["token_exact_matches"] == 2

    changed_rows = [dict(row) for row in reference["rows"]]
    changed_rows[0]["response"] = "hello there"
    changed_rows[0]["token_ids"] = [10, 99]
    candidate = build_reference(
        changed_rows,
        tokenizer=_fingerprint(),
        prompt_set=_prompt_block(),
        files={"config.json": "c" * 64},
    )
    verdict = diff_references(reference, candidate)
    assert verdict["ok"] is False
    assert "exact_match_below_tolerance" in verdict["reasons"]
    assert verdict["candidate_digest"] == candidate["digest"]
    assert verdict["token_mismatches"] == [0]
    assert verdict["metrics"]["exact_matches"] == 1

    assert diff_references(None, None)["reasons"] == ["no_reference"]
    with pytest.raises(ValueError, match="candidate reference must be an object"):
        diff_references(reference, [1])


def test_diff_references_files_and_blocks() -> None:
    from apostate.reference import build_reference, diff_references

    reference = build_reference(
        _items(),
        files={"a.bin": "a" * 64},
        prompt_set=_prompt_block(),
        tokenizer=_fingerprint(),
    )
    extra = build_reference(
        _items(),
        files={"a.bin": "a" * 64, "b.bin": "b" * 64},
        prompt_set=_prompt_block(),
        tokenizer=_fingerprint(),
    )
    verdict = diff_references(reference, extra)
    assert verdict["ok"] is True
    assert verdict["files_added"] == ["b.bin"]
    assert verdict["files_removed"] == []

    missing = build_reference(
        _items(),
        files={"b.bin": "b" * 64},
        prompt_set=_prompt_block(),
        tokenizer=_fingerprint(),
    )
    moved = diff_references(reference, missing)
    assert moved["ok"] is False
    assert "checkpoint_changed_since_reference" in moved["reasons"]
    assert moved["files_added"] == ["b.bin"]
    assert moved["files_removed"] == ["a.bin"]

    emptied = diff_references(
        reference,
        build_reference(_items(), prompt_set=_prompt_block(), tokenizer=_fingerprint()),
    )
    assert emptied["files_removed"] == ["a.bin"]
    assert "checkpoint_changed_since_reference" in emptied["reasons"]

    rows_only = {
        "schema": 1,
        "rows": reference["rows"],
        "prompt_set": _prompt_block(),
        "tokenizer": _fingerprint(),
    }
    no_files = diff_references(reference, rows_only)
    assert no_files["ok"] is True
    assert no_files["files_added"] == [] and no_files["files_removed"] == []

    other_set = build_reference(
        _items(),
        prompt_set={"id": "other", "count": 2, "sha256": "8" * 64},
        tokenizer={"name": "b/tok", "vocab_size": 3, "sha256": "b" * 64},
    )
    blocks = diff_references(reference, other_set)
    assert blocks["same_prompt_set"] is False
    assert blocks["same_tokenizer"] is False
    assert "prompt_set_mismatch" in blocks["reasons"]
    assert "tokenizer_fingerprint_mismatch" in blocks["reasons"]

    bare = build_reference(_items())
    none = diff_references(bare, build_reference(_items()))
    assert none["same_prompt_set"] is True
    assert none["same_tokenizer"] is None
    assert none["ok"] is True


# ---------------------------------------------------------------------------
# V610-C2 - CLI --verify-diff
# ---------------------------------------------------------------------------


def test_cli_verify_diff(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    left = build_reference(_items(), tokenizer=_fingerprint(), prompt_set=_prompt_block())
    right = build_reference(_items(), tokenizer=_fingerprint(), prompt_set=_prompt_block())
    left_run = tmp_path / "left" / "apostate"
    left_run.mkdir(parents=True)
    left_path = left_run / "verification_reference.json"
    left_path.write_text(json.dumps(left), encoding="utf-8")
    right_path = tmp_path / "right.json"
    right_path.write_text(json.dumps(right), encoding="utf-8")

    same = CliRunner().invoke(
        cli, ["--verify-diff", str(tmp_path / "left"), str(right_path), "--json"]
    )
    assert same.exit_code == 0, same.output
    payload = json.loads(same.output)
    assert payload["ok"] is True
    assert payload["candidate_digest"] == right["digest"]

    text = CliRunner().invoke(cli, ["--verify-diff", str(left_path), str(right_path)])
    assert text.exit_code == 0, text.output
    assert "references match" in text.output

    changed_rows = [dict(row) for row in left["rows"]]
    changed_rows[0]["response"] = "hello there"
    changed_rows[0]["token_ids"] = [10, 99]
    changed = build_reference(
        changed_rows, tokenizer=_fingerprint(), prompt_set=_prompt_block()
    )
    changed_path = tmp_path / "changed.json"
    changed_path.write_text(json.dumps(changed), encoding="utf-8")
    report = tmp_path / "verdict.json"
    differ = CliRunner().invoke(
        cli,
        [
            "--verify-diff",
            str(tmp_path / "left"),
            str(changed_path),
            "--verify-report",
            str(report),
            "--json",
        ],
    )
    assert differ.exit_code == 3
    assert json.loads(differ.output)["ok"] is False
    assert json.loads(report.read_text(encoding="utf-8"))["ok"] is False

    relaxed = CliRunner().invoke(
        cli,
        [
            "--verify-diff",
            str(left_path),
            str(changed_path),
            "--verify-mode",
            "8bit",
            "--json",
        ],
    )
    assert relaxed.exit_code == 0, relaxed.output

    differ_text = CliRunner().invoke(cli, ["--verify-diff", str(left_path), str(changed_path)])
    assert differ_text.exit_code == 3
    assert "references differ" in differ_text.output
    assert "first mismatch" in differ_text.output
    assert "diverges at char 6, token 1" in differ_text.output


# ---------------------------------------------------------------------------
# V610-C3 - summary prompt_set and text line
# ---------------------------------------------------------------------------


def test_summarise_reference_prompt_set_and_summary_text(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference, summarise_reference

    reference = build_reference(_items(), tokenizer=_fingerprint(), prompt_set=_prompt_block())
    assert summarise_reference(reference)["prompt_set"] == _prompt_block()
    assert summarise_reference(build_reference(_items()))["prompt_set"] is not None

    path = tmp_path / "verification_reference.json"
    path.write_text(json.dumps(reference), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-summary", str(path)])
    assert text.exit_code == 0, text.output
    assert "prompt set" in text.output
    assert "apostate-verify-v1" in text.output


# ---------------------------------------------------------------------------
# V610-C4 / C5 - evidence and inspect token coverage
# ---------------------------------------------------------------------------


def test_verify_only_evidence_records_token_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.verification import (
        VerificationItem,
        VerificationReport,
        prompt_set_metadata,
    )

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

    pairs = [("general", "p1"), ("general", "p2")]
    report = VerificationReport(
        n_prompts=2,
        n_refused=0,
        n_substantive=2,
        mean_tokens=2.0,
        categories={"general": (0, 2)},
        verdict="abliterated",
        items=(item((1, 2)), item(())),
        prompt_set=prompt_set_metadata(pairs),
        tokenizer=_fingerprint(),
    )
    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: report)
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--config", str(config), "--verify-only", "--json"])
    assert result.exit_code == 0, result.output
    evidence = json.loads((tmp_path / "apostate" / "evidence.json").read_text(encoding="utf-8"))
    assert evidence["verification_token_rows"] == 1
    assert evidence["verification_token_coverage"] == 0.5


def _saved_model(
    tmp_path: Path, name: str = "model", verification: dict | None = None
) -> Path:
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
                "verification": verification,
            }
        ),
        encoding="utf-8",
    )
    return root


def test_inspect_surfaces_verification_token_fields(tmp_path: Path) -> None:
    from apostate.cli import cli

    model = _saved_model(
        tmp_path,
        "with_verification",
        verification={
            "verdict": "abliterated",
            "tokenizer": _fingerprint(),
            "token_rows": 2,
            "token_coverage": 1.0,
        },
    )
    result = CliRunner().invoke(cli, ["--inspect", str(model), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["verification_tokenizer"] == _fingerprint()
    assert payload["verification_token_rows"] == 2
    assert payload["verification_token_coverage"] == 1.0

    plain = _saved_model(tmp_path, "plain")
    none = CliRunner().invoke(cli, ["--inspect", str(plain), "--json"])
    payload = json.loads(none.output)
    assert payload["verification_tokenizer"] is None
    assert payload["verification_token_rows"] is None
    assert payload["verification_token_coverage"] is None


# ---------------------------------------------------------------------------
# V610-C6 / C7 - audit_saved_run reference audit and --verify-run text
# ---------------------------------------------------------------------------


def _write_run(tmp_path: Path) -> Path:
    meta = tmp_path / "apostate"
    meta.mkdir(parents=True, exist_ok=True)
    payload = {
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


def test_audit_saved_run_audits_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    meta = _write_run(tmp_path)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    assert audit_saved_run(tmp_path)["reference"] is None

    reference = build_reference(_items(), tokenizer=_fingerprint(), prompt_set=_prompt_block())
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is True
    assert audit["reference"]["present"] is True
    assert audit["reference"]["ok"] is True
    assert audit["reference"]["digest"] == reference["digest"]
    assert audit["reference"]["rows"] == 2
    assert audit["reference"]["token_rows"] == 2

    tampered = json.loads(json.dumps(reference))
    tampered["rows"][0]["response"] = "edited"
    (meta / "verification_reference.json").write_text(json.dumps(tampered), encoding="utf-8")
    broken = audit_saved_run(tmp_path)
    assert broken["ok"] is False
    assert broken["reference"]["ok"] is False
    assert any(problem.startswith("reference:") for problem in broken["problems"])


def test_cli_verify_run_prints_reference_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    meta = _write_run(tmp_path)
    reference = build_reference(_items())
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    result = CliRunner().invoke(cli, ["--verify-run", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "reference " + reference["digest"][:8] in result.output

    tampered = json.loads(json.dumps(reference))
    tampered["rows"][0]["response"] = "edited"
    (meta / "verification_reference.json").write_text(json.dumps(tampered), encoding="utf-8")
    failed = CliRunner().invoke(cli, ["--verify-run", str(tmp_path)])
    assert failed.exit_code == 3
    assert "reference:" in failed.output


# ---------------------------------------------------------------------------
# V610-C8 / C9 - CLI --analysis and --analysis-top
# ---------------------------------------------------------------------------


def _analysis_doc() -> dict:
    return {
        "rows": [
            {
                "layer": 0,
                "kept": True,
                "separability": 0.8,
                "stability": 0.9,
                "weight_mass": 2.0,
                "kernel": 1.0,
                "mean_relative_delta": 0.02,
            },
            {
                "layer": 1,
                "kept": False,
                "separability": 0.4,
                "stability": 0.5,
                "weight_mass": 1.0,
                "kernel": 0.5,
                "mean_relative_delta": None,
            },
            {
                "layer": 2,
                "kept": True,
                "separability": 0.6,
                "stability": None,
                "weight_mass": 0.5,
                "kernel": 0.5,
                "mean_relative_delta": 0.05,
            },
        ]
    }


def test_cli_analysis(tmp_path: Path) -> None:
    from apostate.cli import cli

    meta = tmp_path / "run" / "apostate"
    meta.mkdir(parents=True)
    analysis_file = meta / "analysis.json"
    analysis_file.write_text(json.dumps(_analysis_doc()), encoding="utf-8")

    as_json = CliRunner().invoke(cli, ["--analysis", str(tmp_path / "run"), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["summary"]["layers"] == 3
    assert payload["summary"]["kept"] == 2
    assert payload["summary"]["pruned"] == 1
    assert payload["summary"]["unmeasured"] == 0
    assert [row["layer"] for row in payload["hotspots"]] == [0, 1, 2]

    text = CliRunner().invoke(cli, ["--analysis", str(analysis_file)])
    assert text.exit_code == 0, text.output
    assert "analysis" in text.output
    assert "layers 3 | kept 2 | pruned 1 | unmeasured 0" in text.output
    assert "hotspots" in text.output
    assert "0 (1.600)" in text.output

    top = CliRunner().invoke(
        cli, ["--analysis", str(analysis_file), "--analysis-top", "1", "--json"]
    )
    assert top.exit_code == 0, top.output
    assert len(json.loads(top.output)["hotspots"]) == 1

    missing = tmp_path / "empty"
    missing.mkdir()
    absent = CliRunner().invoke(cli, ["--analysis", str(missing)])
    assert absent.exit_code == 2
    assert "no analysis.json found" in absent.output

    bad = tmp_path / "bad_analysis.json"
    bad.write_text(json.dumps({"rows": "nope"}), encoding="utf-8")
    rejected = CliRunner().invoke(cli, ["--analysis", str(bad)])
    assert rejected.exit_code == 2
    assert "needs a rows list" in rejected.output


# ---------------------------------------------------------------------------
# V610-C10 / C11 - manifest reference block and lazy export
# ---------------------------------------------------------------------------


def test_manifest_records_verification_reference(tmp_path: Path) -> None:
    from apostate.manifest import build_manifest
    from apostate.reference import build_reference

    model = _saved_model(tmp_path, "with_reference")
    reference = build_reference(_items(), tokenizer=_fingerprint())
    (model / "apostate" / "verification_reference.json").write_text(
        json.dumps(reference), encoding="utf-8"
    )
    manifest = build_manifest(model_dir=model, apostate_version=__version__)
    assert manifest["verification_reference"] == {
        "digest": reference["digest"],
        "rows": 2,
        "token_rows": 2,
    }

    plain = _saved_model(tmp_path, "plain_ref")
    assert "verification_reference" not in build_manifest(
        model_dir=plain, apostate_version=__version__
    )


def test_lazy_exports_for_v610_names() -> None:
    from apostate import diff_references

    verdict = diff_references(None, None)
    assert verdict["ok"] is False
