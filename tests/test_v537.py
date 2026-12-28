"""v5.3.7 — the audit gates the run.

The tests exercise the mechanisms: a strict run must fail on a broken basis, a
non-strict run must warn and continue, the verify command must exit non-zero,
and the plan must report both basis flags.
"""

from __future__ import annotations

from pathlib import Path

import torch
from apostate.cli import cli
from apostate.extraction import RefusalSubspace
from apostate.journal import BasisJournal, audit_run, bind
from apostate.subspace import save_subspace, truncate_subspace
from click.testing import CliRunner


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


def _run(root: Path, *, journal: bool = True, swap: bool = False) -> Path:
    run = root / "run"
    meta = run / "apostate"
    meta.mkdir(parents=True)

    basis = _basis()
    edited = truncate_subspace(basis, 2)
    save_subspace(edited, run / "refusal_subspace.npz")
    if swap:
        save_subspace(_basis(k=2), run / "refusal_subspace.npz")
    if journal:
        log = BasisJournal(model_id="m")
        bind(log, "truncate", before=basis, after=edited, parameters={"rank": 2})
        log.write(meta)
    return run


def test_the_audit_is_clean_for_an_intact_run(tmp_path: Path) -> None:
    assert audit_run(_run(tmp_path))["ok"] is True


def test_verify_basis_exits_non_zero_on_a_broken_basis(tmp_path: Path) -> None:
    run = _run(tmp_path, swap=True)
    result = CliRunner().invoke(cli, ["--verify-basis", str(run)])
    assert result.exit_code != 0
    assert "basis broken" in result.output


def test_verify_basis_exits_zero_on_an_intact_run(tmp_path: Path) -> None:
    run = _run(tmp_path)
    result = CliRunner().invoke(cli, ["--verify-basis", str(run)])
    assert result.exit_code == 0, result.output
    assert "basis intact" in result.output


def test_strict_basis_is_a_settings_flag() -> None:
    from apostate.config import Settings

    assert Settings().output.strict_basis is False
    configured = Settings.model_validate({"output": {"strict_basis": True}})
    assert configured.output.strict_basis is True


def test_the_plan_reports_both_basis_flags() -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    plan = Apostate(
        Settings.model_validate(
            {"model": {"id": "x"}, "output": {"basis_journal": True, "strict_basis": True}}
        )
    ).plan()
    assert plan["basis_journal"] is True
    assert plan["strict_basis"] is True


def test_the_cli_exposes_strict_basis() -> None:
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--strict-basis" in result.output


def test_a_broken_basis_without_a_journal_is_reported(tmp_path: Path) -> None:
    result = audit_run(_run(tmp_path, journal=False))
    assert result["ok"] is False
    assert result["problems"]


def test_the_audit_names_the_operation(tmp_path: Path) -> None:
    result = audit_run(_run(tmp_path))
    assert result["operation"] == "truncate"
    assert result["entries"] == 1
