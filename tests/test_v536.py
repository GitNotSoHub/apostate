"""v5.3.6 — integrity is a check the pipeline runs.

The tests exercise the mechanisms: an intact run must audit clean, a tampered
archive must be named, a run without a journal must report its absence, the
doctor must carry the audit, and the CLI must audit a run.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from apostate.extraction import RefusalSubspace
from apostate.journal import BasisJournal, audit_run, audit_tree, bind
from apostate.subspace import save_subspace, truncate_subspace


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


def _run(root: Path, *, journal: bool = True, tamper: bool = False) -> Path:
    run = root / "run"
    meta = run / "apostate"
    meta.mkdir(parents=True)

    basis = _basis()
    edited = truncate_subspace(basis, 2)
    save_subspace(edited, run / "refusal_subspace.npz")
    if tamper:
        # A swapped archive: the file loads cleanly but is not the basis the
        # journal recorded, which is the case a byte flip in padding cannot show.
        save_subspace(_basis(k=2), run / "refusal_subspace.npz")
    if journal:
        log = BasisJournal(model_id="m")
        bind(log, "truncate", before=basis, after=edited, parameters={"rank": 2})
        log.write(meta)
    return run


def test_an_intact_run_audits_clean(tmp_path: Path) -> None:
    result = audit_run(_run(tmp_path))
    assert result["ok"] is True, result["problems"]
    assert result["operation"] == "truncate"
    assert result["entries"] == 1


def test_a_tampered_archive_is_named(tmp_path: Path) -> None:
    result = audit_run(_run(tmp_path, tamper=True))
    assert result["ok"] is False
    assert any("mismatch" in problem or "unreadable" in problem for problem in result["problems"])


def test_a_run_without_a_journal_reports_its_absence(tmp_path: Path) -> None:
    result = audit_run(_run(tmp_path, journal=False))
    assert result["ok"] is False
    assert result["problems"]


def test_the_tree_audit_skips_runs_without_a_journal(tmp_path: Path) -> None:
    _run(tmp_path)
    (tmp_path / "plain").mkdir()
    rows = audit_tree(tmp_path)
    assert len(rows) == 1
    assert rows[0]["run"] == "run"


def test_the_doctor_carries_the_basis_audit() -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    plan = Apostate(Settings.model_validate({"model": {"id": "x"}})).doctor()
    assert "basis" in plan
    assert isinstance(plan["basis"], list)


def test_the_cli_audits_a_run(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    run = _run(tmp_path)
    result = CliRunner().invoke(cli, ["--verify-basis", str(run), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["ok"] is True


def test_the_cli_reports_a_broken_basis(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    run = _run(tmp_path, tamper=True)
    result = CliRunner().invoke(cli, ["--verify-basis", str(run), "--json"])
    assert json.loads(result.output)["ok"] is False


def test_the_report_basis_block_carries_verified(tmp_path: Path) -> None:
    from apostate.cli import _basis_block

    run = _run(tmp_path)
    block = _basis_block(run / "apostate")
    assert block is not None
    assert block["verified"] is True
    assert block["operation"] == "truncate"
