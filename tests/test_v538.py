"""v5.3.8 — the basis is portable and the audit is a trend.

The tests exercise the mechanisms: a JSON export must round-trip through import
with its digest intact, a hand-edited export must be refused, the trend must
count intact and broken runs, and the CLI must export and summarise.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from apostate.extraction import RefusalSubspace
from apostate.journal import BasisJournal, audit_trend, bind
from apostate.subspace import (
    export_basis,
    import_basis,
    save_subspace,
    subspace_digest_of,
    truncate_subspace,
)


def _basis(n_layers: int = 3, hidden: int = 6, k: int = 3) -> RefusalSubspace:
    directions = torch.zeros(n_layers, k, hidden)
    for layer in range(n_layers):
        for index in range(k):
            directions[layer, index, index] = 1.0
    return RefusalSubspace(
        directions=directions,
        weights=torch.ones(n_layers, k),
        explained_variance=torch.full((n_layers, k), 1.0 / k),
        n_pairs=6,
        pca_components=k,
        orthogonalized=True,
        model_id="m",
        stability=torch.linspace(0.3, 1.0, n_layers),
    )


def _run(root: Path, *, name: str, swap: bool = False) -> Path:
    run = root / name
    meta = run / "apostate"
    meta.mkdir(parents=True)

    basis = _basis()
    edited = truncate_subspace(basis, 2)
    save_subspace(edited, run / "refusal_subspace.npz")
    if swap:
        save_subspace(_basis(k=2), run / "refusal_subspace.npz")
    log = BasisJournal(model_id="m")
    bind(log, "truncate", before=basis, after=edited, parameters={"rank": 2})
    log.write(meta)
    return run


def test_a_json_export_round_trips(tmp_path: Path) -> None:
    basis = _basis()
    path = export_basis(basis, tmp_path / "basis.json")

    restored = import_basis(path)
    assert subspace_digest_of(restored) == subspace_digest_of(basis)
    assert restored.n_layers == basis.n_layers
    assert restored.stability is not None


def test_the_export_carries_its_digest(tmp_path: Path) -> None:
    basis = _basis()
    payload = json.loads(export_basis(basis, tmp_path / "basis.json").read_text(encoding="utf-8"))
    assert payload["format"] == "apostate-basis"
    assert payload["digest"] == subspace_digest_of(basis)


def test_a_hand_edited_export_is_refused(tmp_path: Path) -> None:
    basis = _basis()
    path = export_basis(basis, tmp_path / "basis.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["weights"][0][0] = 0.5
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="digest mismatch"):
        import_basis(path)


def test_a_foreign_json_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "foreign.json"
    path.write_text(json.dumps({"hello": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="apostate-basis"):
        import_basis(path)


def test_the_trend_counts_intact_and_broken(tmp_path: Path) -> None:
    _run(tmp_path, name="a")
    _run(tmp_path, name="b", swap=True)

    trend = audit_trend(tmp_path)
    assert trend["runs"] == 2
    assert trend["intact"] == 1
    assert trend["broken"] == 1
    assert trend["first_broken"] == "b"


def test_an_empty_tree_has_an_empty_trend(tmp_path: Path) -> None:
    trend = audit_trend(tmp_path)
    assert trend["runs"] == 0
    assert trend["first_broken"] is None


def test_the_cli_exports_a_basis(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    basis = _basis()
    archive = save_subspace(basis, tmp_path / "basis.npz")
    target = tmp_path / "basis.json"

    result = CliRunner().invoke(cli, ["--basis-export", str(archive), str(target)])
    assert result.exit_code == 0, result.output
    assert target.is_file()


def test_the_cli_prints_a_trend(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    _run(tmp_path, name="a")
    result = CliRunner().invoke(cli, ["--basis-trend", str(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["intact"] == 1
