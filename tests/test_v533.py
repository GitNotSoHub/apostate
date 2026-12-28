"""v5.3.3 — the basis is observable: diff, snapshot, effective weights.

The tests exercise the mechanisms: a diff must separate added, removed and
shared components, a snapshot must round-trip, the summary must expose the
effective per-layer weights, and the CLI must print the diff.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from apostate.extraction import RefusalSubspace
from apostate.subspace import (
    apply_schedule,
    load_subspace,
    restore_subspace,
    snapshot_subspace,
    subspace_diff,
    subspace_report,
    summarise_subspace,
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


def test_an_unchanged_basis_has_an_empty_diff() -> None:
    delta = subspace_diff(_basis(), _basis())
    assert delta["added"] == 0
    assert delta["removed"] == 0
    assert delta["rotated"] == 6
    assert delta["mean_cosine"] == 1.0


def test_a_diff_separates_added_from_shared() -> None:
    base = _basis(k=2)
    other = _basis(k=3)
    delta = subspace_diff(base, other)
    assert delta["added"] == 3
    assert delta["removed"] == 0
    assert delta["per_layer"][0]["shared"] == 2


def test_a_schedule_is_visible_in_the_diff() -> None:
    base = _basis()
    scheduled = apply_schedule(base, {1: 0.5})
    delta = subspace_diff(base, scheduled)
    assert delta["weight_delta"] > 0.0
    assert delta["per_layer"][1]["weight_delta"] == 1.0


def test_a_snapshot_round_trips(tmp_path: Path) -> None:
    original = _basis()
    snapshot_subspace(original, tmp_path)
    restored = restore_subspace(tmp_path)
    assert torch.equal(restored.directions, original.directions)
    assert load_subspace(tmp_path / "before.npz").n_layers == original.n_layers


def test_the_summary_exposes_effective_weights() -> None:
    scheduled = apply_schedule(_basis(), {0: 0.25})
    summary = summarise_subspace(scheduled)
    assert summary["per_layer"][0]["effective_weights"] == [0.25, 0.25]
    assert summary["per_layer"][1]["effective_weights"] == [1.0, 1.0]


def test_the_report_counts_are_structured() -> None:
    report = subspace_report(_basis())
    assert report["ok"] is True
    assert report["counts"]["layers"] == 3
    assert report["counts"]["effective"] == 2


def test_the_cli_prints_a_diff(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.subspace import save_subspace
    from click.testing import CliRunner

    a = save_subspace(_basis(k=2), tmp_path / "a.npz")
    b = save_subspace(_basis(k=3), tmp_path / "b.npz")

    result = CliRunner().invoke(cli, ["--subspace-diff", str(a), str(b), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["added"] == 3
    assert payload["per_layer"][0]["shared"] == 2
