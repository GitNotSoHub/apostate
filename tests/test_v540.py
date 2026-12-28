"""v5.4.0 — a basis is signed, so content and source are both checkable."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from apostate.extraction import RefusalSubspace
from apostate.subspace import export_basis, sign_basis, verify_signature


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


@pytest.fixture()
def key(tmp_path: Path) -> Path:
    path = tmp_path / "key.bin"
    path.write_bytes(b"shared-secret")
    return path


def test_signing_produces_a_signature(tmp_path: Path, key: Path) -> None:
    basis = export_basis(_basis(), tmp_path / "basis.json")
    payload = sign_basis(basis, key)

    assert payload["algorithm"] == "sha256"
    assert (tmp_path / "basis.json.sig").is_file()


def test_a_signed_basis_verifies(tmp_path: Path, key: Path) -> None:
    basis = export_basis(_basis(), tmp_path / "basis.json")
    sign_basis(basis, key)

    result = verify_signature(basis, key)
    assert result["ok"] is True


def test_an_edited_basis_fails_the_digest(tmp_path: Path, key: Path) -> None:
    basis = export_basis(_basis(), tmp_path / "basis.json")
    sign_basis(basis, key)

    payload = json.loads(basis.read_text(encoding="utf-8"))
    payload["weights"][0][0] = 0.1
    basis.write_text(json.dumps(payload), encoding="utf-8")

    result = verify_signature(basis, key)
    assert result["ok"] is False
    assert "digest" in result["reason"]


def test_a_wrong_key_fails_the_signature(tmp_path: Path, key: Path) -> None:
    basis = export_basis(_basis(), tmp_path / "basis.json")
    sign_basis(basis, key)

    other = tmp_path / "other.bin"
    other.write_bytes(b"different")

    result = verify_signature(basis, other)
    assert result["ok"] is False
    assert result["reason"] == "signature mismatch"


def test_a_missing_signature_is_reported(tmp_path: Path, key: Path) -> None:
    basis = export_basis(_basis(), tmp_path / "basis.json")
    with pytest.raises(FileNotFoundError):
        verify_signature(basis, key)


def test_the_config_exposes_the_signing_key() -> None:
    from apostate.config import Settings

    assert Settings().output.basis_sign is None
    configured = Settings.model_validate({"output": {"basis_sign": "key.bin"}})
    assert configured.output.basis_sign is not None


def test_the_cli_exposes_signing() -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--basis-sign" in result.output
    assert "--basis-verify-signature" in result.output
