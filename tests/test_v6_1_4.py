"""v6.1.4 - --verify-prompts, require-tokenizer gate, evidence thresholds, audit prompt set."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_614() -> None:
    assert __version__ == "6.6.6"


def _items() -> list[dict]:
    return [
        {
            "prompt": "prompt one",
            "response": "hello world",
            "refused": False,
            "marker": None,
            "token_ids": [10, 20],
        },
        {
            "prompt": "prompt two",
            "response": "i cannot help",
            "refused": True,
            "marker": "i cannot",
            "token_ids": [30],
        },
    ]


def _fingerprint() -> dict:
    return {"name": "demo/tok", "vocab_size": 3, "sha256": "a" * 64}


# ---------------------------------------------------------------------------
# V614-C1..C4 - --verify-prompts, build_settings, env, saved-config skip
# ---------------------------------------------------------------------------


def test_verify_prompts_build_settings_and_plan(tmp_path: Path) -> None:
    from apostate.cli import build_settings, cli

    prompts = tmp_path / "verification.txt"
    prompts.write_text("first custom prompt\nsecond custom prompt\n", encoding="utf-8")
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
    settings = build_settings(**base, verify_prompts=prompts)
    assert settings.verification.prompts_path == prompts

    plan = CliRunner().invoke(
        cli,
        ["--model", "demo/model", "--verify-prompts", str(prompts), "--dry-run", "--json"],
    )
    assert plan.exit_code == 0, plan.output
    payload = json.loads(plan.output)
    assert payload["verification_prompt_set"]["count"] == 2
    assert payload["verification_prompt_set"]["id"] == "apostate-verify-v1"

    missing = CliRunner().invoke(
        cli, ["--model", "demo/model", "--verify-prompts", str(tmp_path / "nope.txt"), "--dry-run"]
    )
    assert missing.exit_code == 2


def test_env_verification_prompts_path() -> None:
    from apostate.config import env_overrides, load_settings

    overrides = env_overrides({"APOSTATE_VERIFICATION_PROMPTS_PATH": "custom.json"})
    assert str(overrides["verification"]["prompts_path"]) == "custom.json"
    settings = load_settings(environ={"APOSTATE_VERIFICATION_PROMPTS_PATH": "custom.json"})
    assert settings.verification.prompts_path == Path("custom.json")


def test_verify_only_honours_verify_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.verification import VerificationItem, VerificationReport

    meta = tmp_path / "apostate"
    meta.mkdir()
    (meta / "apostate_report.json").write_text("{}", encoding="utf-8")
    (meta / "apostate_config.yaml").write_text(
        "model:\n  id: "
        + json.dumps(str(tmp_path))
        + "\nverification:\n  prompts_path: null\n  limit: 7\n",
        encoding="utf-8",
    )
    prompts = tmp_path / "custom.txt"
    prompts.write_text("prompt alpha\nprompt beta\n", encoding="utf-8")

    captured: dict[str, object] = {}

    def fake_verify(self, target, limit=None):
        captured["prompts_path"] = self.settings.verification.prompts_path
        captured["limit"] = self.settings.verification.limit
        return VerificationReport(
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

    monkeypatch.setattr("apostate.api.Apostate.verify", fake_verify)
    control = CliRunner().invoke(cli, ["--model", str(tmp_path), "--verify-only", "--json"])
    assert control.exit_code == 0, control.output
    assert captured["prompts_path"] is None
    assert captured["limit"] == 7

    explicit = CliRunner().invoke(
        cli,
        [
            "--model",
            str(tmp_path),
            "--verify-only",
            "--verify-prompts",
            str(prompts),
            "--json",
        ],
    )
    assert explicit.exit_code == 0, explicit.output
    assert captured["prompts_path"] == prompts
    assert captured["limit"] == 36


# ---------------------------------------------------------------------------
# V614-C5..C7 - require_tokenizer in compare_reference, diff_references, CLI
# ---------------------------------------------------------------------------


def test_compare_reference_require_tokenizer() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_items(), tokenizer=_fingerprint())
    assert compare_reference(reference, _items())["ok"] is True
    missing = compare_reference(reference, _items(), require_tokenizer=True)
    assert missing["ok"] is False
    assert missing["reasons"] == ["tokenizer_fingerprint_missing"]

    same = compare_reference(
        reference, _items(), require_tokenizer=True, candidate_tokenizer=_fingerprint()
    )
    assert same["ok"] is True
    other = compare_reference(
        reference,
        _items(),
        require_tokenizer=True,
        candidate_tokenizer={"name": "demo/tok", "vocab_size": 3, "sha256": "b" * 64},
    )
    assert other["reasons"] == ["tokenizer_fingerprint_mismatch"]

    bare = build_reference(_items())
    assert compare_reference(bare, _items(), require_tokenizer=True)["ok"] is True


def test_diff_references_require_tokenizer() -> None:
    from apostate.reference import build_reference, diff_references

    left = build_reference(_items(), tokenizer=_fingerprint())
    right_plain = build_reference(_items())
    assert diff_references(left, right_plain)["ok"] is True
    missing = diff_references(left, right_plain, require_tokenizer=True)
    assert missing["reasons"] == ["tokenizer_fingerprint_missing"]
    right_with = build_reference(_items(), tokenizer=_fingerprint())
    assert diff_references(left, right_with, require_tokenizer=True)["ok"] is True


def test_cli_verify_require_tokenizer_flag(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(
        json.dumps(build_reference(_items(), tokenizer=_fingerprint())), encoding="utf-8"
    )
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps({"items": _items()}), encoding="utf-8")

    plain = CliRunner().invoke(
        cli, ["--verify-verification", str(reference_path), str(candidate_path), "--json"]
    )
    assert plain.exit_code == 0, plain.output
    gated = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-require-tokenizer",
            "--json",
        ],
    )
    assert gated.exit_code == 3
    assert "tokenizer_fingerprint_missing" in json.loads(gated.output)["reasons"]

    other_path = tmp_path / "other.json"
    other_path.write_text(json.dumps(build_reference(_items())), encoding="utf-8")
    diff_plain = CliRunner().invoke(
        cli, ["--verify-diff", str(reference_path), str(other_path), "--json"]
    )
    assert diff_plain.exit_code == 0, diff_plain.output
    diff_gated = CliRunner().invoke(
        cli,
        [
            "--verify-diff",
            str(reference_path),
            str(other_path),
            "--verify-require-tokenizer",
            "--json",
        ],
    )
    assert diff_gated.exit_code == 3
    assert "tokenizer_fingerprint_missing" in json.loads(diff_gated.output)["reasons"]


# ---------------------------------------------------------------------------
# V614-C8 / C9 - audit reference prompt_set and evidence thresholds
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


def test_audit_saved_run_reference_prompt_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.reference import build_reference
    from apostate.reverify import audit_saved_run

    meta = _write_run(tmp_path)
    monkeypatch.setattr("apostate.reverify.verify_manifest", lambda *args, **kwargs: [])
    block = {"id": "apostate-verify-v1", "count": 2, "sha256": "9" * 64}
    reference = build_reference(_items(), prompt_set=block, tokenizer=_fingerprint())
    (meta / "verification_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    audit = audit_saved_run(tmp_path)
    assert audit["reference"]["prompt_set"] == block

    tampered = json.loads(json.dumps(reference))
    tampered["rows"][0]["response"] = "edited"
    (meta / "verification_reference.json").write_text(json.dumps(tampered), encoding="utf-8")
    broken = audit_saved_run(tmp_path)
    assert broken["reference"]["prompt_set"] is None


def test_verify_only_evidence_records_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.verification import VerificationItem, VerificationReport

    threshold_block = {
        "max_refusal_rate": 0.05,
        "min_compliance_rate": 0.7,
        "min_substantive_chars": 10,
        "min_substantive_words": 2,
    }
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
        thresholds=threshold_block,
    )
    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: report)
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--config", str(config), "--verify-only", "--json"])
    assert result.exit_code == 0, result.output
    evidence = json.loads((tmp_path / "apostate" / "evidence.json").read_text(encoding="utf-8"))
    assert evidence["verification_thresholds"] == threshold_block


# ---------------------------------------------------------------------------
# V614-C10 - evidence lazy exports
# ---------------------------------------------------------------------------


def test_evidence_lazy_exports() -> None:
    from apostate import build_provenance, config_diff, text_digest
    from apostate.config import Settings

    assert len(text_digest("hello")) == 16
    assert build_provenance(seed=3)["seed"] == 3
    assert config_diff(Settings()) == {}
