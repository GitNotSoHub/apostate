"""v6.1.9 - prompt-set categories, audit evidence/reference cross-checks, strict checksums."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_619() -> None:
    assert __version__ == "6.6.6"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# V619-C1..C3 - prompt-set and reference categories
# ---------------------------------------------------------------------------


def test_prompt_set_metadata_categories() -> None:
    from apostate.verification import prompt_set_metadata

    pairs = [("cyber", "p1"), ("fraud", "p2"), ("cyber", "p3")]
    metadata = prompt_set_metadata(pairs)
    assert metadata["count"] == 3
    assert metadata["categories"] == {"cyber": 2, "fraud": 1}
    expected = hashlib.sha256(
        b"cyber\x1fp1\x1ffraud\x1fp2\x1fcyber\x1fp3"
    ).hexdigest()
    assert metadata["sha256"] == expected
    assert prompt_set_metadata([])["categories"] == {}


def test_check_config_text_lists_category_count(tmp_path: Path) -> None:
    from apostate.cli import cli

    prompts = tmp_path / "verification.txt"
    prompts.write_text("first prompt\nsecond prompt\n", encoding="utf-8")
    source = tmp_path / "config.yaml"
    source.write_text(
        "model:\n  id: demo/model\nverification:\n  prompts_path: "
        + json.dumps(str(prompts))
        + "\n",
        encoding="utf-8",
    )
    as_json = CliRunner().invoke(cli, ["--check-config", str(source), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["verification_prompt_set"]["categories"] == {"general": 2}
    text = CliRunner().invoke(cli, ["--check-config", str(source)])
    assert text.exit_code == 0, text.output
    assert "2 prompts | 1 categories |" in text.output


def test_summarise_reference_categories_and_summary_text(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference, summarise_reference

    reference = build_reference(
        [
            {"prompt": "p1", "response": "r1", "category": "cyber"},
            {"prompt": "p2", "response": "r2", "category": "fraud"},
            {"prompt": "p3", "response": "r3", "category": "cyber"},
            {"prompt": "p4", "response": "r4"},
        ]
    )
    summary = summarise_reference(reference)
    assert summary["categories"] == {"cyber": 2, "fraud": 1}
    plain = summarise_reference(build_reference([{"prompt": "p", "response": "r"}]))
    assert plain["categories"] == {}

    path = tmp_path / "verification_reference.json"
    path.write_text(json.dumps(reference), encoding="utf-8")
    text = CliRunner().invoke(cli, ["--verify-summary", str(path)])
    assert text.exit_code == 0, text.output
    assert "categories" in text.output
    assert "cyber 2, fraud 1" in text.output


# ---------------------------------------------------------------------------
# V619-C4 / C5 - audit parses evidence.json and responses.json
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


def test_audit_saved_run_evidence_and_responses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reverify import audit_saved_run

    meta = _write_run(tmp_path)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    clean = audit_saved_run(tmp_path)
    assert clean["ok"] is True
    assert clean["evidence"] == {
        "keys": 0,
        "verification_reference_digest": None,
        "verification_prompt_set": None,
        "verification_thresholds": None,
        "verification_tokenizer": None,
        "verification_token_rows": None,
        "verification_token_coverage": None,
    }
    assert clean["responses"] is None

    (meta / "evidence.json").write_text("{", encoding="utf-8")
    bad_evidence = audit_saved_run(tmp_path)
    assert bad_evidence["ok"] is False
    assert any(
        problem.startswith("evidence: unreadable evidence.json")
        for problem in bad_evidence["problems"]
    )
    assert bad_evidence["evidence"] is None

    (meta / "evidence.json").write_text("[]", encoding="utf-8")
    assert "evidence: evidence.json is not an object" in audit_saved_run(tmp_path)["problems"]
    (meta / "evidence.json").write_text("{}", encoding="utf-8")

    (meta / "responses.json").write_text("{", encoding="utf-8")
    bad_responses = audit_saved_run(tmp_path)
    assert any(
        problem.startswith("responses: unreadable responses.json")
        for problem in bad_responses["problems"]
    )

    (meta / "responses.json").write_text("[]", encoding="utf-8")
    assert "responses: responses.json is not an object" in audit_saved_run(tmp_path)["problems"]

    (meta / "responses.json").write_text("{}", encoding="utf-8")
    assert (
        "responses: responses.json has no rows list" in audit_saved_run(tmp_path)["problems"]
    )

    (meta / "responses.json").write_text(
        json.dumps({"prompts": 1, "changed": 0, "rows": [{"prompt": "p"}]}), encoding="utf-8"
    )
    with_responses = audit_saved_run(tmp_path)
    assert with_responses["ok"] is True
    assert with_responses["responses"] == {"prompts": 1, "changed": 0}


# ---------------------------------------------------------------------------
# V619-C6 / C7 - reference vs verification cross-checks
# ---------------------------------------------------------------------------


def test_audit_saved_run_flags_reference_prompt_set_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    meta = _write_run(tmp_path)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    block_a = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    block_b = {"id": "apostate-verify-v1", "count": 2, "sha256": "8" * 64}
    items = [{"prompt": "p1", "response": "r1"}, {"prompt": "p2", "response": "r2"}]
    (meta / "verification.json").write_text(
        json.dumps({"verdict": "abliterated", "prompt_set": block_a, "items": items}),
        encoding="utf-8",
    )
    reference = build_reference(items, prompt_set=block_b)
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    audit = audit_saved_run(tmp_path)
    assert audit["ok"] is False
    assert "reference: prompt set differs from verification.json" in audit["problems"]
    assert "reference: prompts differ from verification.json" not in audit["problems"]


def test_audit_saved_run_flags_reference_row_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    meta = _write_run(tmp_path)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    block = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    items = [{"prompt": "p1", "response": "r1"}, {"prompt": "p2", "response": "r2"}]
    (meta / "verification.json").write_text(
        json.dumps({"verdict": "abliterated", "prompt_set": block, "items": items}),
        encoding="utf-8",
    )
    same = build_reference(items, prompt_set=block)
    (meta / "verification_reference.json").write_text(json.dumps(same), encoding="utf-8")
    assert audit_saved_run(tmp_path)["ok"] is True

    changed_response = [dict(items[0], response="edited"), dict(items[1])]
    (meta / "verification_reference.json").write_text(
        json.dumps(build_reference(changed_response, prompt_set=block)), encoding="utf-8"
    )
    responses = audit_saved_run(tmp_path)
    assert responses["ok"] is False
    assert "reference: responses differ from verification.json" in responses["problems"]

    changed_prompts = [{"prompt": "p1", "response": "r1"}, {"prompt": "p3", "response": "r2"}]
    (meta / "verification_reference.json").write_text(
        json.dumps(build_reference(changed_prompts, prompt_set=block)), encoding="utf-8"
    )
    prompts = audit_saved_run(tmp_path)
    assert prompts["ok"] is False
    assert "reference: prompts differ from verification.json" in prompts["problems"]


# ---------------------------------------------------------------------------
# V619-C8 / C9 - inspect-strict checksum gate, verify-only --verify-report
# ---------------------------------------------------------------------------


def test_inspect_strict_fails_on_checksum_mismatch(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.manifest import build_manifest, write_manifest

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"weights")
    meta = model / "apostate"
    meta.mkdir()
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
    write_manifest(meta, build_manifest(model_dir=model, apostate_version=__version__))
    (model / "notes.txt").write_bytes(b"alpha")
    (meta / "checksums.sha256").write_text(
        f"{_digest(model / 'config.json')}  config.json\n"
        f"{_digest(model / 'notes.txt')}  notes.txt\n",
        encoding="utf-8",
        newline="\n",
    )
    healthy = CliRunner().invoke(cli, ["--inspect", str(model), "--json", "--inspect-strict"])
    assert healthy.exit_code == 0, healthy.output

    (model / "notes.txt").write_bytes(b"beta")
    plain = CliRunner().invoke(cli, ["--inspect", str(model), "--json"])
    assert plain.exit_code == 0, plain.output
    payload = json.loads(plain.output)
    assert payload["manifest_ok"] is True
    assert payload["checksums_ok"] is False
    strict = CliRunner().invoke(cli, ["--inspect", str(model), "--json", "--inspect-strict"])
    assert strict.exit_code == 3


def test_verify_only_verify_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.verification import VerificationItem, VerificationReport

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
        thresholds={
            "max_refusal_rate": 0.1,
            "min_compliance_rate": 0.6,
            "min_substantive_chars": 40,
            "min_substantive_words": 8,
        },
    )
    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: report)
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    out = tmp_path / "combined_report.json"
    result = CliRunner().invoke(
        cli,
        ["--config", str(config), "--verify-only", "--verify-report", str(out), "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["verification"]["verdict"] == "abliterated"
    assert payload["screen"]["verdict"] == "PASS"
    assert "grade" in payload["grade"]
    reference = json.loads(
        (tmp_path / "apostate" / "verification_reference.json").read_text(encoding="utf-8")
    )
    assert payload["reference_digest"] == reference["digest"]
    assert payload["thresholds"]["max_refusal_rate"] == 0.1
