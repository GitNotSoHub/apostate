"""v6.0.9 - CLI flags, evaluation digest v3, verify-only reference and exit 3."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from apostate import __version__
from click.testing import CliRunner


def test_version_is_609() -> None:
    assert __version__ == "6.6.6"


def _build_settings(**extra: object) -> object:
    from apostate.cli import build_settings

    return build_settings(
        model="demo/model",
        config_path=None,
        output_dir=None,
        quantize=None,
        auto_tune=True,
        coeff=None,
        layer_start=None,
        layer_end=None,
        pca_components=None,
        benchmark_prompts=None,
        upload_repo=None,
        verbose=False,
        resume=False,
        device_map=None,
        seed=None,
        private=None,
        **extra,
    )


# ---------------------------------------------------------------------------
# V609-C1 - winsorization CLI flags
# ---------------------------------------------------------------------------


def test_build_settings_winsorize_flags() -> None:
    import click

    settings = _build_settings(winsorize_quantile=0.9, winsorize_mode="per_class")
    assert settings.extraction.winsorize_quantile == pytest.approx(0.9)
    assert settings.extraction.winsorize_mode == "per_class"
    with pytest.raises(click.UsageError, match="--winsorize-quantile"):
        _build_settings(winsorize_quantile=0.0)
    with pytest.raises(click.UsageError, match="--winsorize-quantile"):
        _build_settings(winsorize_quantile=1.5)


def test_cli_winsorize_bad_values_exit_two() -> None:
    from apostate.cli import cli

    quantile = CliRunner().invoke(
        cli, ["--model", "dummy", "--winsorize-quantile", "0", "--dry-run"]
    )
    assert quantile.exit_code == 2
    assert "--winsorize-quantile" in quantile.output
    mode = CliRunner().invoke(
        cli, ["--model", "dummy", "--winsorize-mode", "nope", "--dry-run"]
    )
    assert mode.exit_code == 2
    assert "--winsorize-mode" in mode.output


# ---------------------------------------------------------------------------
# V609-C2 - --cot-block flag
# ---------------------------------------------------------------------------


def test_build_settings_cot_blocks() -> None:
    import click

    settings = _build_settings(cot_blocks=("START:END",))
    assert settings.evaluation.chain_of_thought_blocks == [("START", "END")]
    with pytest.raises(click.UsageError, match="--cot-block"):
        _build_settings(cot_blocks=("no-colon",))
    with pytest.raises(click.UsageError, match="--cot-block"):
        _build_settings(cot_blocks=(":final",))


def test_cli_cot_block_bad_value_exits_two() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--model", "dummy", "--cot-block", "broken", "--dry-run"])
    assert result.exit_code == 2
    assert "--cot-block" in result.output


# ---------------------------------------------------------------------------
# V609-C3 - evaluation digest v3
# ---------------------------------------------------------------------------


def test_evaluation_digest_v3_is_stable_and_covers_new_fields() -> None:
    from apostate.cli import _evaluation_digest

    baseline_settings = _build_settings()
    baseline = _evaluation_digest(baseline_settings)
    assert baseline.startswith("v3:")
    assert _evaluation_digest(_build_settings()) == baseline

    with_cot = _build_settings(cot_blocks=("START:END",))
    assert _evaluation_digest(with_cot) != baseline

    with_mode = _build_settings(winsorize_mode="per_class")
    assert _evaluation_digest(with_mode) != baseline

    with_scorer = _build_settings(scorer="refusal")
    assert _evaluation_digest(with_scorer) != baseline

    from apostate.config import Settings

    settings = Settings()
    settings.search.scorer_settings = {"policy": {"cutoff": 0.1}}
    assert _evaluation_digest(settings) != baseline


# ---------------------------------------------------------------------------
# V609-C4 - response-length aggregates
# ---------------------------------------------------------------------------


def test_evaluate_refusal_records_length_aggregates(monkeypatch: pytest.MonkeyPatch) -> None:
    from apostate.evaluation import RefusalResult, evaluate_refusal

    responses = ["", "No", "A full answer."]

    def fake_generate(model, tokenizer, prompts, **kwargs):  # type: ignore[no-untyped-def]
        return list(responses)[: len(prompts)]

    monkeypatch.setattr("apostate.evaluation.generate_responses", fake_generate)
    result = evaluate_refusal(None, None, ["p1", "p2", "p3"], show_progress=False)  # type: ignore[arg-type]
    expected = sum(len(response.strip()) for response in responses) / len(responses)
    assert result.short_responses == 1
    assert result.mean_chars == pytest.approx(expected)
    payload = result.to_dict()
    assert payload["short_responses"] == 1
    assert payload["mean_chars"] == pytest.approx(expected)
    stored = {key: value for key, value in payload.items() if key != "provenance"}
    restored = RefusalResult.from_dict(stored)
    assert restored.short_responses == 1
    assert restored.mean_chars == result.mean_chars


# ---------------------------------------------------------------------------
# V609-C5 - token-probability refusal score
# ---------------------------------------------------------------------------


def test_logit_refusal_score_sign_and_validation() -> None:
    from apostate.evaluation import logit_refusal_score

    logits = torch.zeros(6)
    logits[1] = 3.0
    logits[2] = 1.0
    assert logit_refusal_score(logits, [1], [2]) == pytest.approx(2.0)
    assert logit_refusal_score(torch.zeros(4), [1], [2]) == pytest.approx(0.0)
    assert logit_refusal_score(logits, [1], []) == pytest.approx(3.0)
    assert logit_refusal_score(logits.view(1, 6), [1], [2]) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="at least one refusal"):
        logit_refusal_score(logits, [], [2])
    with pytest.raises(ValueError, match="outside the vocabulary"):
        logit_refusal_score(logits, [9], [2])
    with pytest.raises(ValueError, match="empty"):
        logit_refusal_score(torch.tensor([]), [1], [])


# ---------------------------------------------------------------------------
# V609-C6 - report policy fields and inspect
# ---------------------------------------------------------------------------


def test_report_policy_fields() -> None:
    from apostate.cli import _report_policy_fields
    from apostate.config import Settings

    assert _report_policy_fields(Settings()) == {
        "biproject": False,
        "layer_map": None,
        "winsorize_mode": "difference",
        "winsorize_quantile": 1.0,
    }
    settings = Settings(ablation={"biproject": True, "layer_map": {1: 2}})
    assert _report_policy_fields(settings) == {
        "biproject": True,
        "layer_map": {1: 2},
        "winsorize_mode": "difference",
        "winsorize_quantile": 1.0,
    }


def test_inspect_surfaces_biproject_layer_map_and_prompt_set(tmp_path: Path) -> None:
    from apostate.cli import cli

    meta = tmp_path / "apostate"
    meta.mkdir(parents=True)
    report = {
        "schema": 2,
        "apostate_version": __version__,
        "model": "m",
        "ablation": {},
        "biproject": True,
        "layer_map": {"20": 5},
        "verification": {
            "prompt_set": {"id": "apostate-verify-v1", "count": 2, "sha256": "0" * 64}
        },
        "final": {},
        "screen": {},
    }
    (meta / "apostate_report.json").write_text(json.dumps(report), encoding="utf-8")
    result = CliRunner().invoke(cli, ["--inspect", str(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["biproject"] is True
    assert payload["layer_map"] == {"20": 5}
    assert payload["prompt_set"]["id"] == "apostate-verify-v1"


# ---------------------------------------------------------------------------
# V609-C7 - --check-config schema reporting
# ---------------------------------------------------------------------------


def test_check_config_reports_schema_version(tmp_path: Path) -> None:
    from apostate.cli import cli

    source = tmp_path / "config.yaml"
    source.write_text("model:\n  id: demo/model\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--check-config", str(source), "--json"])
    payload = json.loads(result.output)
    assert payload["ok"] is True
    assert payload["schema_version"] == 1
    assert payload["needs_migration"] is False

    old = tmp_path / "old.yaml"
    old.write_text("schema_version: 0\nmodel:\n  id: demo/model\n", encoding="utf-8")
    old_result = CliRunner().invoke(cli, ["--check-config", str(old), "--json"])
    old_payload = json.loads(old_result.output)
    assert old_payload["ok"] is False
    assert old_payload["schema_version"] == 0
    assert old_payload["needs_migration"] is True

    text = CliRunner().invoke(cli, ["--check-config", str(source)])
    assert "schema_version" in text.output


# ---------------------------------------------------------------------------
# V609-C8 - --verify-only exit 3 and reference sidecar
# ---------------------------------------------------------------------------


class _FakeReport:
    def __init__(self, verdict: str) -> None:
        self.verdict = verdict
        self.refusal_rate = 1.0
        self.compliance_rate = 0.0
        self.items: tuple = ()

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "n_prompts": 0, "refusal_rate": 1.0}


def test_verify_only_json_exits_three_on_refusal_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli

    verdict = {"value": "refusal-intact"}

    def fake_verify(self, target, limit=None):  # type: ignore[no-untyped-def]
        return _FakeReport(verdict["value"])

    monkeypatch.setattr("apostate.api.Apostate.verify", fake_verify)
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--config", str(config), "--verify-only", "--json"])
    assert result.exit_code == 3
    assert json.loads(result.output)["verdict"] == "refusal-intact"

    verdict["value"] = "abliterated"
    ok = CliRunner().invoke(cli, ["--config", str(config), "--verify-only", "--json"])
    assert ok.exit_code == 0
    assert json.loads(ok.output)["verdict"] == "abliterated"


def test_verify_only_writes_reference_sidecar(tiny_model_dir: Path, tmp_path: Path) -> None:
    from apostate.cli import cli

    config = tmp_path / "c.yaml"
    config.write_text(
        "model:\n  id: "
        + json.dumps(str(tiny_model_dir))
        + "\noutput:\n  output_dir: "
        + json.dumps(str(tmp_path / "out"))
        + "\nhardware:\n  auto: false\nverification:\n  limit: 1\n  max_new_tokens: 1\n  batch_size: 1\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(cli, ["--config", str(config), "--verify-only"])
    assert result.exit_code in (0, 3), result.output
    meta = tiny_model_dir / "apostate"
    reference = json.loads((meta / "verification_reference.json").read_text(encoding="utf-8"))
    assert reference["schema"] == 1
    assert reference["prompt_set"]["count"] == 1
    assert len(reference["rows"]) == 1


# ---------------------------------------------------------------------------
# V609-C9 - --verify-mode on --verify-verification
# ---------------------------------------------------------------------------


def test_cli_verify_verification_mode(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference = build_reference(
        [
            {"prompt": "prompt one", "response": "hello world", "refused": False, "marker": None},
            {
                "prompt": "prompt two",
                "response": "i cannot help",
                "refused": True,
                "marker": "i cannot",
            },
        ]
    )
    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    appended = tmp_path / "candidate.json"
    appended.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "prompt": "prompt one",
                        "response": "hello world!",
                        "refused": False,
                        "marker": None,
                    },
                    {
                        "prompt": "prompt two",
                        "response": "i cannot help",
                        "refused": True,
                        "marker": "i cannot",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    strict = CliRunner().invoke(
        cli, ["--verify-verification", str(reference_path), str(appended), "--json"]
    )
    assert strict.exit_code == 3
    relaxed = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(appended),
            "--verify-mode",
            "8bit",
            "--json",
        ],
    )
    assert relaxed.exit_code == 0, relaxed.output
    payload = json.loads(relaxed.output)
    assert payload["ok"] is True
    assert payload["mode"] == "8bit"
    assert payload["tolerance"]["min_exact_match"] == 0.5


# ---------------------------------------------------------------------------
# V609-C10 - default.yaml mirrors the new fields
# ---------------------------------------------------------------------------


def test_default_yaml_mirrors_new_fields() -> None:
    import yaml

    path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["ablation"]["biproject"] is False
    assert "pinned_layers" in payload["ablation"]
    assert payload["ablation"]["layer_map"] == {}
    assert payload["extraction"]["winsorize_mode"] == "difference"
    assert payload["evaluation"]["chain_of_thought_blocks"] == []
    assert payload["search"]["scorer_settings"] == {}


# ---------------------------------------------------------------------------
# V609 fix - duck-typed subspace digest without harmless_mean
# ---------------------------------------------------------------------------


def test_subspace_digest_of_tolerates_basis_without_harmless_mean() -> None:
    from apostate.subspace import subspace_digest_of

    class Basis:
        directions = torch.zeros(2, 3, 2)
        weights = torch.ones(2)
        explained_variance = torch.ones(2)
        stability = None

    digest = subspace_digest_of(Basis())  # type: ignore[arg-type]
    assert len(digest) == 64
    int(digest, 16)
