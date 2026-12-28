"""v5.2.5 — operate on runs: compare, reproduce, validate.

The tests build two synthetic run directories and exercise the mechanisms a
reader would use: the comparison must name the metric deltas and the settings
that moved, the saved configuration must load back into a validated ``Settings``,
and the config check must reject an unknown key instead of ignoring it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml


def _write_run(
    root: Path,
    *,
    name: str,
    model: str,
    strength: float,
    refusal: float,
    ppl_delta: float,
    kl: float,
    config_diff: dict[str, object],
    changed: int,
    marker: str | None,
) -> Path:
    run = root / name
    meta = run / "apostate"
    meta.mkdir(parents=True)

    (meta / "apostate_report.json").write_text(
        json.dumps(
            {
                "schema": 2,
                "apostate_version": "5.2.5",
                "model": model,
                "ablation": {
                    "strength": strength,
                    "layer_start": 0,
                    "layer_end": 4,
                    "mlp_scale": 1.0,
                },
                "final": {
                    "refusal": {"rate": refusal, "refused": 0, "total": 4, "categories": {}},
                    "perplexity": {"delta": ppl_delta},
                    "kl": {"mean_kl": kl},
                },
                "worst_layers": [{"layer": 2, "mean_relative_delta": 0.3}],
                "verification": {"verdict": "abliterated"},
                "screen": {"verdict": "PASS", "gps": 0.95},
            }
        ),
        encoding="utf-8",
    )
    (meta / "apostate_config.yaml").write_text(
        yaml.safe_dump(
            {
                "model": {"id": model, "revision": None, "seed": 0},
                "ablation": {"strength": strength},
            }
        ),
        encoding="utf-8",
    )
    (meta / "evidence.json").write_text(
        json.dumps(
            {
                "provenance": {"seed": 0, "pairs_digest": "aa", "prompts_digest": "bb"},
                "config_diff": config_diff,
                "memory": {"peak_rss_bytes": 1, "peak_vram_bytes": None},
            }
        ),
        encoding="utf-8",
    )
    (meta / "responses.json").write_text(
        json.dumps(
            {
                "prompts": 1,
                "changed": changed,
                "rows": [
                    {
                        "index": 0,
                        "prompt": "p",
                        "final_marker": marker,
                        "changed": changed > 0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (meta / "determinism.json").write_text(
        json.dumps({"ok": True, "digest": "dd", "second_digest": "dd"}), encoding="utf-8"
    )
    return run


def test_compare_runs_names_the_metric_deltas(tmp_path: Path) -> None:
    from apostate.compare import compare_runs

    a = _write_run(
        tmp_path,
        name="a",
        model="m",
        strength=0.9,
        refusal=0.25,
        ppl_delta=0.01,
        kl=0.05,
        config_diff={},
        changed=0,
        marker="i'm sorry",
    )
    b = _write_run(
        tmp_path,
        name="b",
        model="m",
        strength=1.2,
        refusal=0.0,
        ppl_delta=0.02,
        kl=0.2,
        config_diff={"ablation.strength": {"default": 0.9, "value": 1.2}},
        changed=1,
        marker=None,
    )

    comparison = compare_runs(a, b)
    assert comparison["metrics"]["refusal"]["delta"] == pytest.approx(-0.25)
    assert comparison["metrics"]["kl"]["delta"] == pytest.approx(0.15)
    assert "ablation.strength" in comparison["settings"]
    assert comparison["flipped"][0]["a_marker"] == "i'm sorry"
    assert comparison["flipped"][0]["b_marker"] is None
    assert comparison["schema_match"] is True


def test_load_run_config_round_trips(tmp_path: Path) -> None:
    from apostate.compare import load_run_config

    run = _write_run(
        tmp_path,
        name="a",
        model="org/model",
        strength=1.1,
        refusal=0.0,
        ppl_delta=0.0,
        kl=0.0,
        config_diff={},
        changed=0,
        marker=None,
    )
    settings = load_run_config(run)
    assert settings.model.id == "org/model"
    assert settings.ablation.strength == pytest.approx(1.1)


def test_run_summary_tolerates_a_missing_evidence_block(tmp_path: Path) -> None:
    from apostate.compare import run_summary

    run = tmp_path / "bare"
    meta = run / "apostate"
    meta.mkdir(parents=True)
    (meta / "apostate_report.json").write_text(
        json.dumps({"schema": 2, "final": {}}), encoding="utf-8"
    )

    summary = run_summary(run)
    assert summary["evidence"] is None
    assert summary["responses"] is None
    assert summary["metrics"]["refusal"] is None


def test_check_config_accepts_a_valid_file(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    path = tmp_path / "c.yaml"
    path.write_text("model:\n  id: org/model\n", encoding="utf-8")

    result = CliRunner().invoke(cli, ["--check-config", str(path), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["ok"] is True
    assert payload["unknown_keys"] == []


def test_check_config_reports_an_unknown_key(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    path = tmp_path / "c.yaml"
    path.write_text("model:\n  id: x\n  nope: 1\n", encoding="utf-8")

    result = CliRunner().invoke(cli, ["--check-config", str(path), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["ok"] is False
    assert "model.nope" in json.dumps(payload)


def test_the_cli_exposes_the_operate_flags() -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in ("--diff", "--from-report", "--check-config"):
        assert flag in result.output


def test_the_card_context_carries_the_evidence(tmp_path: Path) -> None:
    from apostate.hub import build_card_context, render_model_card

    context = build_card_context(
        base_model="org/model",
        model_name="m",
        repo_id="org/m",
        strength=1.0,
        layer_start=0,
        layer_end=4,
        n_layers=4,
        direction_mode="per-layer",
        pca_components=2,
        orthogonalize=True,
        n_pairs=6,
        quantize="none",
        seed=0,
        refusal_rate=0.0,
        baseline_refusal_rate=0.2,
        perplexity=1.0,
        baseline_perplexity=1.0,
        ppl_delta=0.0,
        n_benchmark_prompts=4,
        apostate_version="5.2.5",
        pairs_digest="aa",
        prompts_digest="bb",
        subspace_digest="cc",
        responses_changed=3,
        determinism_ok=True,
    )
    card = render_model_card(context)
    assert "## Evidence" in card
    assert "aa" in card and "bb" in card and "cc" in card
    assert "3 of 4" in card
