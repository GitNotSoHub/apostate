"""v5.3.5 — the journal binds the edit to the archive.

The tests exercise the mechanisms: ``bind`` must compute both digests from the
bases, ``verify`` must accept a matching digest and reject a wrong one, a save
with a journal must record the entry, and the CLI must verify a journal against
an archive.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from apostate.extraction import RefusalSubspace
from apostate.journal import BasisJournal, bind, verify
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


def test_bind_computes_both_digests() -> None:
    before = _basis()
    after = truncate_subspace(before, 2)
    journal = BasisJournal(model_id="m")

    entry = bind(journal, "truncate", before=before, after=after, parameters={"rank": 2})

    assert entry["before"] == subspace_digest_of(before)
    assert entry["after"] == subspace_digest_of(after)
    assert entry["operation"] == "truncate"


def test_verify_accepts_a_match() -> None:
    basis = _basis()
    journal = BasisJournal(model_id="m")
    bind(journal, "renormalize", before=basis, after=basis)

    result = verify(journal, subspace_digest_of(basis))
    assert result["ok"] is True
    assert result["entries"] == 1


def test_verify_rejects_a_wrong_digest() -> None:
    basis = _basis()
    journal = BasisJournal(model_id="m")
    bind(journal, "truncate", before=basis, after=truncate_subspace(basis, 2))

    result = verify(journal, subspace_digest_of(basis))
    assert result["ok"] is False
    assert result["expected"] != result["actual"]


def test_a_save_with_a_journal_records_the_entry(tmp_path: Path) -> None:
    basis = _basis()
    journal = BasisJournal(model_id="m")

    save_subspace(basis, tmp_path / "s.npz", journal=journal, operation="truncate")

    assert len(journal) == 1
    assert journal.last()["operation"] == "truncate"


def test_a_bound_journal_verifies_against_its_archive(tmp_path: Path) -> None:
    basis = _basis()
    edited = apply_schedule(basis, {1: 0.5})
    journal = BasisJournal(model_id="m")
    bind(
        journal,
        "schedule",
        before=basis,
        after=edited,
        parameters={"schedule": {"1": 0.5}},
    )
    save_subspace(edited, tmp_path / "after.npz")

    result = verify(journal, subspace_digest_of(edited))
    assert result["ok"] is True


def test_the_cli_verifies_a_journal(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    basis = _basis()
    edited = truncate_subspace(basis, 2)
    journal = BasisJournal(model_id="m")
    bind(journal, "truncate", before=basis, after=edited, parameters={"rank": 2})
    save_subspace(edited, tmp_path / "after.npz")
    journal.write(tmp_path)

    result = CliRunner().invoke(
        cli, ["--basis-verify", str(tmp_path), str(tmp_path / "after.npz"), "--json"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["ok"] is True


def test_the_cli_rejects_a_mismatched_journal(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    basis = _basis()
    journal = BasisJournal(model_id="m")
    bind(journal, "truncate", before=basis, after=truncate_subspace(basis, 2))
    save_subspace(basis, tmp_path / "other.npz")
    journal.write(tmp_path)

    result = CliRunner().invoke(
        cli, ["--basis-verify", str(tmp_path), str(tmp_path / "other.npz"), "--json"]
    )
    assert json.loads(result.output)["ok"] is False


def test_the_config_exposes_the_journal_flag() -> None:
    from apostate.config import Settings

    assert Settings().output.basis_journal is False
    configured = Settings.model_validate({"output": {"basis_journal": True}})
    assert configured.output.basis_journal is True
