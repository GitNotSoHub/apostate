"""v6.1.1 - analysis trend/diff CLI, record force, reference prompt set fields."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_611() -> None:
    assert __version__ == "6.6.6"


def _doc(
    masses: list[float], kept: list[bool] | None = None, span: dict | None = None
) -> dict:
    flags = kept if kept is not None else [True] * len(masses)
    payload: dict = {
        "rows": [
            {
                "layer": layer,
                "kept": flag,
                "separability": 0.5,
                "stability": 0.8,
                "weight_mass": mass,
                "kernel": 1.0,
                "mean_relative_delta": 0.01,
            }
            for layer, (mass, flag) in enumerate(zip(masses, flags, strict=True))
        ]
    }
    if span is not None:
        payload["span"] = span
    return payload


def _write_analysis(root: Path, name: str, payload: dict) -> Path:
    meta = root / name / "apostate"
    meta.mkdir(parents=True, exist_ok=True)
    path = meta / "analysis.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# V611-C1..C3 - --analysis-trend and its flags
# ---------------------------------------------------------------------------


def test_cli_analysis_trend(tmp_path: Path) -> None:
    from apostate.cli import cli

    root = tmp_path / "sweep"
    _write_analysis(root, "run_a", _doc([1.0, 1.0]))
    _write_analysis(root, "run_b", _doc([3.0, 1.0]))

    as_json = CliRunner().invoke(cli, ["--analysis-trend", str(root), "--json"])
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert [run["run"] for run in payload["runs"]] == ["run_a", "run_b"]
    assert payload["drift"] == {"0": 2.0}
    assert payload["stable_layers"] == 2
    assert payload["drift_top"][0] == {"layer": 0, "delta": 2.0}

    text = CliRunner().invoke(cli, ["--analysis-trend", str(root)])
    assert text.exit_code == 0, text.output
    assert "analysis trend" in text.output
    assert "2 run(s)" in text.output
    assert "drift +2.000" in text.output
    assert "run_b" in text.output

    empty = tmp_path / "empty"
    empty.mkdir()
    absent = CliRunner().invoke(cli, ["--analysis-trend", str(empty)])
    assert absent.exit_code == 2
    assert "no runs with analysis.json found" in absent.output

    file_target = tmp_path / "single.json"
    file_target.write_text(json.dumps(_doc([1.0])), encoding="utf-8")
    rejected = CliRunner().invoke(cli, ["--analysis-trend", str(file_target)])
    assert rejected.exit_code == 2


def test_cli_analysis_trend_flags(tmp_path: Path) -> None:
    from apostate.cli import cli

    normal_root = tmp_path / "normal"
    _write_analysis(normal_root, "a", _doc([1.0, 3.0]))
    _write_analysis(normal_root, "b", _doc([2.0, 6.0]))
    raw = CliRunner().invoke(cli, ["--analysis-trend", str(normal_root), "--json"])
    assert json.loads(raw.output)["drift"] == {"0": 1.0, "1": 3.0}
    normalised = CliRunner().invoke(
        cli, ["--analysis-trend", str(normal_root), "--analysis-normalise", "--json"]
    )
    assert normalised.exit_code == 0, normalised.output
    payload = json.loads(normalised.output)
    assert payload["normalise"] is True
    assert payload["drift"] == {}
    normal_text = CliRunner().invoke(
        cli, ["--analysis-trend", str(normal_root), "--analysis-normalise"]
    )
    assert "normalised" in normal_text.output

    align_root = tmp_path / "align"
    _write_analysis(align_root, "a", _doc([1.0, 1.0], span={"start": 0, "end": 2}))
    shifted_rows = _doc([1.0, 2.0])["rows"]
    _write_analysis(
        align_root,
        "b",
        {
            "rows": [
                shifted_rows[0] | {"layer": 1},
                shifted_rows[1] | {"layer": 2},
            ],
            "span": {"start": 1, "end": 3},
        },
    )
    plain = json.loads(
        CliRunner().invoke(cli, ["--analysis-trend", str(align_root), "--json"]).output
    )
    assert plain["aligned"] is False
    assert plain["layer_shift"] == 1
    assert plain["drift"] == {}
    aligned = json.loads(
        CliRunner().invoke(
            cli, ["--analysis-trend", str(align_root), "--analysis-align", "--json"]
        ).output
    )
    assert aligned["aligned"] is True
    assert aligned["drift"] == {"1": 1.0}


# ---------------------------------------------------------------------------
# V611-C4 - --analysis-diff
# ---------------------------------------------------------------------------


def test_cli_analysis_diff(tmp_path: Path) -> None:
    from apostate.cli import cli

    before_path = _write_analysis(
        tmp_path / "before", "run", _doc([1.0, 1.0], kept=[True, False])
    )
    after_path = _write_analysis(
        tmp_path / "after", "run", _doc([2.0, 1.0], kept=[True, True])
    )

    as_json = CliRunner().invoke(
        cli,
        ["--analysis-diff", str(before_path.parent.parent), str(after_path), "--json"],
    )
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert payload["kept_changed"] == 1
    assert payload["changed"]["0"]["weight_mass"] == 1.0
    assert payload["top"][0] == {"layer": 0, "delta": 1.0}

    text = CliRunner().invoke(cli, ["--analysis-diff", str(before_path), str(after_path)])
    assert text.exit_code == 0, text.output
    assert "analysis diff" in text.output
    assert "1 kept flipped" in text.output
    assert "mass +1.000" in text.output
    assert "kept False -> True" in text.output

    empty = tmp_path / "empty"
    empty.mkdir()
    missing_doc = CliRunner().invoke(
        cli, ["--analysis-diff", str(before_path), str(empty)]
    )
    assert missing_doc.exit_code == 2
    assert "no analysis.json found" in missing_doc.output


# ---------------------------------------------------------------------------
# V611-C5 - --analysis span passthrough
# ---------------------------------------------------------------------------


def test_cli_analysis_span_passthrough(tmp_path: Path) -> None:
    from apostate.cli import cli

    span_path = _write_analysis(tmp_path / "span", "run", _doc([1.0, 2.0], span={"start": 0, "end": 4}))
    as_json = CliRunner().invoke(cli, ["--analysis", str(span_path), "--json"])
    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.output)["span"] == {"start": 0, "end": 4}
    text = CliRunner().invoke(cli, ["--analysis", str(span_path)])
    assert "span 0..4" in text.output

    plain_path = _write_analysis(tmp_path / "plain", "run", _doc([1.0, 2.0]))
    plain = CliRunner().invoke(cli, ["--analysis", str(plain_path), "--json"])
    assert "span" not in json.loads(plain.output)


# ---------------------------------------------------------------------------
# V611-C6 - --record-force
# ---------------------------------------------------------------------------


def test_record_reference_force_overwrites(tmp_path: Path) -> None:
    from apostate.cli import cli

    run = tmp_path / "run"
    meta = run / "apostate"
    meta.mkdir(parents=True)
    (meta / "verification.json").write_text(
        json.dumps({"items": [{"prompt": "p", "response": "r"}]}), encoding="utf-8"
    )
    first = CliRunner().invoke(cli, ["--record-reference", str(run)])
    assert first.exit_code == 0, first.output
    again = CliRunner().invoke(cli, ["--record-reference", str(run)])
    assert again.exit_code == 2
    assert "already exists" in again.output
    assert "--record-force" in again.output

    (meta / "verification.json").write_text(
        json.dumps({"items": [{"prompt": "p", "response": "changed"}]}), encoding="utf-8"
    )
    forced = CliRunner().invoke(cli, ["--record-reference", str(run), "--record-force"])
    assert forced.exit_code == 0, forced.output
    reference = json.loads((meta / "verification_reference.json").read_text(encoding="utf-8"))
    assert reference["rows"][0]["response"] == "changed"


# ---------------------------------------------------------------------------
# V611-C7 / C8 / C9 - inspect prompt set, verify-diff digests, manifest token rows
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


def test_inspect_surfaces_reference_prompt_set(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    model = _saved_model(tmp_path, "with_prompt_set")
    block = {"id": "apostate-verify-v1", "count": 1, "sha256": "9" * 64}
    reference = build_reference([{"prompt": "p", "response": "r"}], prompt_set=block)
    (model / "apostate" / "verification_reference.json").write_text(
        json.dumps(reference), encoding="utf-8"
    )
    result = CliRunner().invoke(cli, ["--inspect", str(model), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["reference_prompt_set"] == block

    plain = _saved_model(tmp_path, "no_ref")
    none = CliRunner().invoke(cli, ["--inspect", str(plain), "--json"])
    assert json.loads(none.output)["reference_prompt_set"] is None


def test_verify_diff_text_prints_digests(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    left = build_reference([{"prompt": "p", "response": "r"}])
    left_path = tmp_path / "left.json"
    left_path.write_text(json.dumps(left), encoding="utf-8")
    right = build_reference([{"prompt": "p", "response": "r2"}])
    right_path = tmp_path / "right.json"
    right_path.write_text(json.dumps(right), encoding="utf-8")
    result = CliRunner().invoke(cli, ["--verify-diff", str(left_path), str(right_path)])
    assert result.exit_code == 3
    assert f"reference {left['digest'][:12]} -> {right['digest'][:12]}" in result.output


def test_manifest_records_reference_token_rows(tmp_path: Path) -> None:
    from apostate.manifest import build_manifest
    from apostate.reference import build_reference

    model = _saved_model(tmp_path, "with_token_rows")
    reference = build_reference(
        [
            {"prompt": "p1", "response": "r1", "token_ids": [1, 2]},
            {"prompt": "p2", "response": "r2"},
        ]
    )
    (model / "apostate" / "verification_reference.json").write_text(
        json.dumps(reference), encoding="utf-8"
    )
    manifest = build_manifest(model_dir=model, apostate_version=__version__)
    assert manifest["verification_reference"]["token_rows"] == 1
    assert manifest["verification_reference"]["rows"] == 2
    assert manifest["verification_reference"]["digest"] == reference["digest"]


# ---------------------------------------------------------------------------
# V611-C10 / C11 - compare_analysis quality fields, lazy exports
# ---------------------------------------------------------------------------


def test_compare_analysis_summary_delta_covers_quality_fields() -> None:
    from apostate.analysis import compare_analysis

    before = {
        "rows": [],
        "summary": {
            "kept": 1,
            "pruned": 1,
            "kernel_mass": 2.0,
            "layers": 2,
            "mean_stability": 0.5,
            "mean_separability": 0.4,
        },
    }
    after = {
        "rows": [],
        "summary": {
            "kept": 2,
            "pruned": 0,
            "kernel_mass": 3.0,
            "layers": 2,
            "mean_stability": 0.8,
            "mean_separability": 0.4,
        },
    }
    delta = compare_analysis(before, after)["summary_delta"]
    assert delta["mean_stability"] == pytest.approx(0.3)
    assert delta["mean_separability"] == pytest.approx(0.0)
    assert delta["layers"] == pytest.approx(0.0)
    assert delta["kept"] == pytest.approx(1.0)


def test_lazy_exports_for_v611_names() -> None:
    from apostate import (
        analysis_hotspots,
        analysis_summary,
        analysis_trend,
        build_analysis,
        compare_analysis,
    )

    assert callable(analysis_hotspots)
    assert callable(analysis_trend)
    assert callable(build_analysis)
    assert analysis_summary([])["layers"] == 0
    assert compare_analysis({}, {})["changed"] == {}
