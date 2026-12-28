"""v5.3.9 — the run leaves with a portable basis.

The tests exercise the mechanisms: the config flag must exist, the pipeline must
write ``basis.json`` beside the metadata when asked, the export must round-trip
through import, and the manifest must cover the portable file.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from apostate.extraction import RefusalSubspace
from apostate.subspace import (
    export_basis,
    import_basis,
    save_subspace,
    subspace_digest_of,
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


def test_the_config_exposes_basis_json() -> None:
    from apostate.config import Settings

    assert Settings().output.basis_json is False
    configured = Settings.model_validate({"output": {"basis_json": True}})
    assert configured.output.basis_json is True


def test_the_cli_exposes_basis_json() -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--basis-json" in result.output


def test_the_portable_basis_round_trips(tmp_path: Path) -> None:
    basis = _basis()
    path = export_basis(basis, tmp_path / "basis.json")

    restored = import_basis(path)
    assert subspace_digest_of(restored) == subspace_digest_of(basis)


def test_the_manifest_covers_the_portable_basis(tmp_path: Path) -> None:
    from apostate.manifest import (
        _EVIDENCE_FILE_NAMES,
        build_manifest,
        verify_manifest,
        write_manifest,
    )

    assert "basis.json" in _EVIDENCE_FILE_NAMES

    run = tmp_path / "run"
    meta = run / "apostate"
    meta.mkdir(parents=True)
    basis = _basis()
    save_subspace(basis, run / "refusal_subspace.npz")
    export_basis(basis, meta / "basis.json")

    manifest = build_manifest(model_dir=run, apostate_version="5.3.9")
    write_manifest(meta, manifest)
    assert "apostate/basis.json" in manifest["files"]
    assert verify_manifest(run) == []


def test_an_edited_portable_basis_is_refused(tmp_path: Path) -> None:
    basis = _basis()
    path = export_basis(basis, tmp_path / "basis.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["weights"][0][0] = 0.25
    path.write_text(json.dumps(payload), encoding="utf-8")

    try:
        import_basis(path)
    except ValueError as error:
        assert "digest mismatch" in str(error)
    else:  # pragma: no cover - the guard must fire
        raise AssertionError("expected a digest mismatch")


def test_the_plan_reports_basis_json() -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    plan = Apostate(
        Settings.model_validate({"model": {"id": "x"}, "output": {"basis_json": True}})
    ).plan()
    assert plan["basis_json"] is True
