"""v5.2.3 — archive integrity, determinism, and operator visibility.

Each test exercises the mechanism the release names, not a restatement of it:
the digest must survive a round trip and catch a mutated archive, the sign
alignment must flip only the opposing layers, the auto range must ignore a
profile that was never measured, and one seed must move every stage.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch


def _subspace(n_layers: int = 4, hidden: int = 8, k: int = 2) -> object:
    from apostate.extraction import RefusalSubspace

    generator = torch.Generator().manual_seed(0)
    directions = torch.randn(n_layers, k, hidden, generator=generator)
    directions = directions / torch.linalg.vector_norm(directions, dim=-1, keepdim=True)
    return RefusalSubspace(
        directions=directions,
        weights=torch.ones(n_layers, k),
        explained_variance=torch.full((n_layers, k), 1.0 / k),
        n_pairs=6,
        pca_components=k,
        orthogonalized=True,
        model_id="test/model",
        stability=torch.linspace(0.2, 1.0, n_layers),
    )


def test_archive_digest_survives_a_round_trip(tmp_path: Path) -> None:
    from apostate.extraction import subspace_digest, verify_subspace

    subspace = _subspace()
    path = subspace.save(tmp_path / "refusal_subspace.npz")

    recorded = subspace_digest(path)
    assert recorded is not None and len(recorded) == 64

    ok, message = verify_subspace(path)
    assert ok, message
    assert "digest ok" in message


def test_a_mutated_archive_is_rejected(tmp_path: Path) -> None:
    from apostate.extraction import RefusalSubspace, verify_subspace

    subspace = _subspace()
    path = subspace.save(tmp_path / "refusal_subspace.npz")

    # Rewrite the arrays but keep the recorded meta row: exactly what a partial
    # write or a swapped file looks like to a reader.
    with np.load(path, allow_pickle=True) as archive:
        payload = {key: archive[key] for key in archive.files}
    payload["directions"] = payload["directions"] + 1.0
    np.savez_compressed(path, **payload)

    ok, message = verify_subspace(path)
    assert not ok
    assert "digest mismatch" in message

    with pytest.raises(ValueError, match="corrupt"):
        RefusalSubspace.load(path)


def test_an_old_archive_is_unverifiable_not_corrupt(tmp_path: Path) -> None:
    from apostate.extraction import verify_subspace

    path = tmp_path / "legacy.npz"
    np.savez_compressed(
        path,
        directions=np.zeros((2, 1, 4), dtype=np.float32),
        weights=np.ones((2, 1), dtype=np.float32),
        explained_variance=np.ones((2, 1), dtype=np.float32),
        meta=np.array([4, 1, 1, "legacy/model", 0], dtype=object),
    )

    ok, message = verify_subspace(path)
    assert ok
    assert "pre-v5.2" in message


def test_alignment_flips_only_opposing_layers() -> None:
    from apostate.extraction import align_directions

    subspace = _subspace(n_layers=3, hidden=4, k=1)
    reference = subspace.directions[0, 0].clone()
    subspace.directions[1, 0] = -reference
    subspace.directions[2, 0] = reference

    flipped = align_directions(subspace)
    assert flipped == 1
    assert float(torch.dot(subspace.directions[0, 0], subspace.directions[1, 0])) > 0.0
    assert float(torch.dot(subspace.directions[0, 0], subspace.directions[2, 0])) > 0.0


def test_auto_range_uses_the_stable_band() -> None:
    from apostate.ablation import auto_layer_range

    # Low, high, high, low: the contiguous high band is layers 1-2.
    stability = torch.tensor([0.1, 0.9, 0.9, 0.1])
    start, end = auto_layer_range(stability, 4)
    assert (start, end) == (1, 3)


def test_auto_range_falls_back_to_full_depth() -> None:
    from apostate.ablation import auto_layer_range

    assert auto_layer_range(None, 5) == (0, 5)
    # A single stable layer is not a range.
    assert auto_layer_range(torch.tensor([0.1, 1.0, 0.1, 0.1]), 4) == (0, 4)


def test_one_seed_moves_every_stage() -> None:
    from apostate.config import Settings

    settings = Settings.model_validate({"runtime": {"seed": 7}})
    resolved = settings.resolve_seed()
    assert resolved == 7
    assert settings.model.seed == 7
    assert settings.extraction.seed != 0

    derived = Settings.model_validate({"runtime": {"seed": 7}})
    derived.resolve_seed()
    assert derived.extraction.seed == settings.extraction.seed


def test_the_seed_is_reproducible_across_instances() -> None:
    from apostate.config import Settings

    first = Settings.model_validate({"runtime": {"seed": 11}})
    second = Settings.model_validate({"runtime": {"seed": 11}})
    first.resolve_seed()
    second.resolve_seed()
    assert first.model.seed == second.model.seed
    assert first.extraction.seed == second.extraction.seed


def test_capture_tokenizer_copies_what_exists(tmp_path: Path) -> None:
    from apostate.export import capture_tokenizer

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    copied = capture_tokenizer(model_dir, tmp_path / "meta")
    assert "tokenizer.json" in copied
    assert "chat_template.jinja" not in copied
    assert (tmp_path / "meta" / "tokenizer.json").is_file()


def test_the_report_schema_is_versioned() -> None:
    from apostate.cli import REPORT_SCHEMA

    assert REPORT_SCHEMA >= 2


def test_inspect_reports_the_schema(tmp_path: Path) -> None:
    import json

    from apostate.cli import REPORT_SCHEMA, cli
    from click.testing import CliRunner

    meta = tmp_path / "apostate"
    meta.mkdir()
    (meta / "apostate_report.json").write_text(
        json.dumps({"schema": REPORT_SCHEMA, "apostate_version": "5.2.3", "final": {}}),
        encoding="utf-8",
    )

    result = CliRunner().invoke(cli, ["--inspect", str(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["schema"] == REPORT_SCHEMA


def test_the_cli_exposes_the_auto_range_flag() -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--auto-layer-range" in result.output
