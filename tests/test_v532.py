"""v5.3.2 — the basis is safe to edit.

The tests exercise the mechanisms: a well-formed basis must validate clean, a
drifted basis must be reported and repaired, a merge that would drop the base's
primary direction must be refused, and the similarity measure must separate the
same feature from a different one.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from apostate.extraction import RefusalSubspace
from apostate.subspace import (
    merge_subspaces,
    renormalize_subspace,
    subspace_similarity,
    validate_subspace,
)


def _basis(n_layers: int = 3, hidden: int = 6, k: int = 2) -> RefusalSubspace:
    directions = torch.zeros(n_layers, k, hidden)
    for layer in range(n_layers):
        directions[layer, 0, 0] = 1.0
        directions[layer, 1, 1] = 1.0
    return RefusalSubspace(
        directions=directions,
        weights=torch.ones(n_layers, k),
        explained_variance=torch.full((n_layers, k), 0.5),
        n_pairs=6,
        pca_components=k,
        orthogonalized=True,
        model_id="m",
    )


def test_a_well_formed_basis_validates_clean() -> None:
    assert validate_subspace(_basis()) == []


def test_a_drifted_basis_is_reported() -> None:
    subspace = _basis()
    subspace.directions[0, 0] = subspace.directions[0, 0] * 1.2
    problems = validate_subspace(subspace)
    assert any("norm" in problem for problem in problems)


def test_a_non_orthonormal_basis_is_reported() -> None:
    subspace = _basis()
    subspace.directions[1, 1] = subspace.directions[1, 0]
    assert any("orthonormal" in problem for problem in validate_subspace(subspace))


def test_renormalise_repairs_a_drifted_basis() -> None:
    subspace = _basis()
    subspace.directions[0, 0] = subspace.directions[0, 0] * 1.2
    repaired = renormalize_subspace(subspace)
    assert validate_subspace(repaired) == []
    assert float(torch.dot(repaired.directions[0, 0], subspace.directions[0, 0])) > 0.99


def test_a_merge_that_drops_the_primary_is_refused() -> None:
    # A base whose primary direction is degenerate but whose weights are live:
    # the primary is filtered out, so the extra's direction would take slot 0.
    base = _basis(k=2)
    base.directions[:, 0, :] = 0.0
    extra = _basis(k=2)
    try:
        merge_subspaces(base, extra, rank=1)
    except ValueError as error:
        assert "drops the base's primary direction" in str(error)
    else:  # pragma: no cover - the guard must fire
        raise AssertionError("expected the merge guard to fire")


def test_similarity_separates_the_same_feature_from_another() -> None:
    a = _basis()
    b = _basis()
    other = _basis()
    other.directions[:, 0, 0] = 0.0
    other.directions[:, 0, 1] = 1.0

    assert subspace_similarity(a, b)["mean_cosine"] > 0.999
    assert subspace_similarity(a, other)["mean_cosine"] < 0.001


def test_the_cli_validates_an_archive(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.subspace import save_subspace
    from click.testing import CliRunner

    path = save_subspace(_basis(), tmp_path / "s.npz")
    result = CliRunner().invoke(cli, ["--subspace-validate", str(path), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["ok"] is True


def test_the_cli_reports_a_malformed_archive(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.subspace import save_subspace
    from click.testing import CliRunner

    subspace = _basis()
    subspace.directions[0, 0] = subspace.directions[0, 0] * 1.2
    path = save_subspace(subspace, tmp_path / "bad.npz", force=True)

    result = CliRunner().invoke(cli, ["--subspace-validate", str(path), "--json"])
    payload = json.loads(result.output)
    assert payload["ok"] is False
    assert payload["problems"]
