"""v5.2.6 — the run is inspectable and verifiable end to end.

The tests exercise the mechanisms: the manifest must cover the evidence files
and notice when one is edited, `--inspect` must surface the evidence blocks,
`--list-models` must show the metrics, the comparison must carry category
deltas and the flipped texts, and `--check-config` must name what moved.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml


def _run(
    root: Path,
    *,
    name: str = "run",
    with_evidence: bool = True,
    final_response: str = "after",
    final_marker: str | None = None,
) -> Path:
    meta = root / name / "apostate"
    meta.mkdir(parents=True)
    (meta / "apostate_report.json").write_text(
        json.dumps(
            {
                "schema": 2,
                "apostate_version": "5.2.6",
                "model": "org/model",
                "ablation": {"strength": 1.0, "layer_start": 0, "layer_end": 4, "mlp_scale": 1.0},
                "final": {
                    "refusal": {
                        "rate": 0.1,
                        "refused": 1,
                        "total": 4,
                        "categories": {"topic-a": {"refused": 1, "total": 2}},
                    },
                    "perplexity": {"delta": 0.01},
                    "kl": {"mean_kl": 0.2},
                },
                "worst_layers": [{"layer": 3, "mean_relative_delta": 0.4}],
                "worst_categories": [{"category": "topic-a", "refused": 1, "total": 2}],
                "screen": {"verdict": "PASS", "gps": 0.9},
                "verification": {"verdict": "abliterated"},
            }
        ),
        encoding="utf-8",
    )
    (meta / "apostate_config.yaml").write_text(
        yaml.safe_dump({"model": {"id": "org/model"}, "ablation": {"strength": 1.0}}),
        encoding="utf-8",
    )
    if with_evidence:
        (meta / "evidence.json").write_text(
            json.dumps(
                {
                    "provenance": {"seed": 0, "pairs_digest": "aa", "prompts_digest": "bb"},
                    "config_diff": {"ablation.strength": {"default": 0.9, "value": 1.0}},
                    "memory": {"peak_rss_bytes": 1, "peak_vram_bytes": None},
                }
            ),
            encoding="utf-8",
        )
        (meta / "responses.json").write_text(
            json.dumps(
                {
                    "prompts": 1,
                    "changed": 1,
                    "rows": [
                        {
                            "index": 0,
                            "prompt": "p",
                            "final_response": final_response,
                            "final_marker": final_marker,
                            "changed": True,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        (meta / "determinism.json").write_text(
            json.dumps({"ok": True, "digest": "dd", "second_digest": "dd"}), encoding="utf-8"
        )
    return root / name


def test_the_manifest_covers_the_evidence_files(tmp_path: Path) -> None:
    from apostate.manifest import build_manifest, verify_manifest, write_manifest

    run = _run(tmp_path)
    manifest = build_manifest(model_dir=run, apostate_version="5.2.6")
    write_manifest(run / "apostate", manifest)

    assert "apostate/evidence.json" in manifest["files"]
    assert "apostate/responses.json" in manifest["files"]
    assert verify_manifest(run) == []


def test_an_edited_evidence_file_is_reported(tmp_path: Path) -> None:
    from apostate.manifest import build_manifest, verify_manifest, write_manifest

    run = _run(tmp_path)
    manifest = build_manifest(model_dir=run, apostate_version="5.2.6")
    write_manifest(run / "apostate", manifest)

    evidence = run / "apostate" / "evidence.json"
    evidence.write_text(evidence.read_text(encoding="utf-8") + " ", encoding="utf-8")

    problems = verify_manifest(run)
    assert any("modified: apostate/evidence.json" in item for item in problems)


def test_inspect_surfaces_the_evidence(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    run = _run(tmp_path)
    result = CliRunner().invoke(cli, ["--inspect", str(run), "--json"])
    assert result.exit_code == 0, result.output

    payload = json.loads(result.output)
    assert payload["responses_changed"] == 1
    assert payload["determinism_ok"] is True
    assert payload["provenance"]["pairs_digest"] == "aa"
    assert "ablation.strength" in payload["config_diff"]
    assert payload["worst_layers"]


def test_list_models_shows_the_metrics(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    root = tmp_path / "models"
    _run(root, name="tiny_abliterated")

    result = CliRunner().invoke(cli, ["--list-models", "--output-dir", str(root), "--json"])
    assert result.exit_code == 0, result.output

    rows = json.loads(result.output)
    assert rows[0]["ppl_delta"] == 0.01
    assert rows[0]["kl"] == 0.2
    assert rows[0]["screen"] == "PASS"


def test_the_comparison_carries_category_deltas(tmp_path: Path) -> None:
    from apostate.compare import compare_runs

    a = _run(tmp_path, name="a", final_response="before", final_marker="i'm sorry")
    b = _run(tmp_path, name="b")

    comparison = compare_runs(a, b)
    assert "topic-a" in comparison["categories"]
    assert comparison["categories"]["topic-a"]["a"] == 0.5
    assert comparison["flipped"][0]["a_response"] == "before"
    assert comparison["flipped"][0]["b_response"] == "after"


def test_check_config_names_what_moved(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    path = tmp_path / "c.yaml"
    path.write_text(
        yaml.safe_dump({"model": {"id": "x"}, "ablation": {"strength": 1.4}}), encoding="utf-8"
    )

    result = CliRunner().invoke(cli, ["--check-config", str(path), "--json"])
    assert result.exit_code == 0, result.output

    payload = json.loads(result.output)
    assert "ablation.strength" in payload["moved"]
    assert payload["moved"]["ablation.strength"]["value"] == 1.4


def test_from_report_honours_dry_run(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    run = _run(tmp_path)
    result = CliRunner().invoke(
        cli,
        ["--from-report", str(run / "apostate" / "apostate_config.yaml"), "--dry-run", "--json"],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["model"] == "org/model"
