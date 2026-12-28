"""v5.3.4 — the basis has a replayable history.

The tests exercise the mechanisms: a journal must record each edit with
before/after digests, a replay must land on the recorded digest, a tampered
journal must be caught, a malformed basis must be refused on save, and the CLI
must print and replay a journal.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from apostate.extraction import RefusalSubspace
from apostate.journal import BasisJournal, read_journal, replay_journal
from apostate.subspace import (
    apply_schedule,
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
    )


def test_the_digest_is_stable_and_sensitive() -> None:
    basis = _basis()
    assert subspace_digest_of(basis) == subspace_digest_of(basis)
    changed = truncate_subspace(basis, 2)
    assert subspace_digest_of(changed) != subspace_digest_of(basis)


def test_a_journal_records_each_edit() -> None:
    basis = _basis()
    journal = BasisJournal(model_id="m")
    journal.record(
        "truncate",
        before=subspace_digest_of(basis),
        after=subspace_digest_of(truncate_subspace(basis, 2)),
        parameters={"rank": 2},
    )
    assert len(journal) == 1
    assert journal.last()["operation"] == "truncate"


def test_a_replay_lands_on_the_recorded_digest(tmp_path: Path) -> None:
    basis = _basis()
    journal = BasisJournal(model_id="m")
    edited = truncate_subspace(basis, 2)
    journal.record(
        "truncate",
        before=subspace_digest_of(basis),
        after=subspace_digest_of(edited),
        parameters={"rank": 2},
    )
    save_subspace(basis, tmp_path / "before.npz")
    journal.write(tmp_path)

    loaded = read_journal(tmp_path)
    result = replay_journal(basis, loaded)
    assert result["ok"] is True
    assert result["digest"] == subspace_digest_of(edited)


def test_a_tampered_journal_is_caught() -> None:
    basis = _basis()
    journal = BasisJournal(model_id="m")
    journal.record(
        "truncate",
        before=subspace_digest_of(basis),
        after="0" * 64,
        parameters={"rank": 2},
    )
    with pytest.raises(ValueError, match="replays to"):
        replay_journal(basis, journal)


def test_a_schedule_replays(tmp_path: Path) -> None:
    basis = _basis()
    journal = BasisJournal(model_id="m")
    edited = apply_schedule(basis, {1: 0.5})
    journal.record(
        "schedule",
        before=subspace_digest_of(basis),
        after=subspace_digest_of(edited),
        parameters={"schedule": {"1": 0.5}},
    )
    result = replay_journal(basis, journal)
    assert result["ok"] is True
    assert result["digest"] == subspace_digest_of(edited)


def test_a_malformed_basis_is_refused_on_save(tmp_path: Path) -> None:
    basis = _basis()
    basis.directions[0, 0] = basis.directions[0, 0] * 1.2
    with pytest.raises(ValueError, match="malformed"):
        save_subspace(basis, tmp_path / "bad.npz")
    path = save_subspace(basis, tmp_path / "bad.npz", force=True)
    assert path.is_file()


def test_the_cli_prints_a_journal(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    basis = _basis()
    journal = BasisJournal(model_id="m")
    edited = truncate_subspace(basis, 2)
    journal.record(
        "truncate",
        before=subspace_digest_of(basis),
        after=subspace_digest_of(edited),
        parameters={"rank": 2},
    )
    save_subspace(basis, tmp_path / "before.npz")
    journal.write(tmp_path)

    result = CliRunner().invoke(cli, ["--basis-journal", str(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["entries"][0]["operation"] == "truncate"


def test_the_cli_replays_a_journal(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    basis = _basis()
    journal = BasisJournal(model_id="m")
    edited = truncate_subspace(basis, 2)
    journal.record(
        "truncate",
        before=subspace_digest_of(basis),
        after=subspace_digest_of(edited),
        parameters={"rank": 2},
    )
    save_subspace(basis, tmp_path / "before.npz")
    journal.write(tmp_path)

    result = CliRunner().invoke(cli, ["--subspace-apply", str(tmp_path), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["ok"] is True
