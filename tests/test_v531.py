"""v5.3.1 — the basis controls are wired end to end.

The tests exercise the mechanisms: an external direction must load and be
rejected on a width mismatch, the extraction must seat it as component 0, a
schedule must reject an out-of-range layer and a negative coefficient, and the
plan must report the objective and the schedule.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from apostate.extraction import RefusalSubspace, extract_refusal_subspace, load_direction
from apostate.subspace import apply_schedule


def _subspace(n_layers: int = 3, hidden: int = 6, k: int = 2) -> RefusalSubspace:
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


def test_direction_loads_from_json(tmp_path: Path) -> None:
    path = tmp_path / "d.json"
    path.write_text(json.dumps([0.0, 3.0, 0.0]), encoding="utf-8")
    vector = load_direction(path, 3)
    assert vector is not None
    assert float(torch.linalg.vector_norm(vector)) == 1.0
    assert int(vector.argmax()) == 1


def test_direction_loads_from_npz(tmp_path: Path) -> None:
    path = tmp_path / "d.npz"
    np.savez_compressed(path, direction=np.array([1.0, 0.0, 0.0], dtype=np.float32))
    vector = load_direction(path, 3)
    assert vector is not None
    assert float(vector[0]) == 1.0


def test_a_width_mismatch_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "d.json"
    path.write_text(json.dumps([1.0, 0.0]), encoding="utf-8")
    try:
        load_direction(path, 3)
    except ValueError as error:
        assert "elements" in str(error)
    else:  # pragma: no cover - the guard must fire
        raise AssertionError("expected a width mismatch")


def test_a_zero_direction_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "d.json"
    path.write_text(json.dumps([0.0, 0.0, 0.0]), encoding="utf-8")
    try:
        load_direction(path, 3)
    except ValueError as error:
        assert "zero vector" in str(error)
    else:  # pragma: no cover - the guard must fire
        raise AssertionError("expected a zero-vector rejection")


def test_the_external_direction_is_component_zero() -> None:
    good = torch.zeros(4, 4, 6)
    bad = torch.zeros(4, 4, 6)
    bad[:, :, 2] = 1.0
    external = torch.zeros(6)
    external[4] = 1.0

    subspace = extract_refusal_subspace(
        good, bad, pca_components=2, external_direction=external, seed=0
    )
    primary = subspace.directions[0, 0]
    assert float(torch.dot(primary, external)) > 0.99
    # Component 1 is the contrastive mean, orthogonal to the external vector.
    assert abs(float(torch.dot(subspace.directions[0, 1], external))) < 1e-5


def test_a_schedule_rejects_an_out_of_range_layer() -> None:
    subspace = _subspace(n_layers=3)
    try:
        apply_schedule(subspace, {9: 1.0})
    except ValueError as error:
        assert "outside the model" in str(error)
    else:  # pragma: no cover - the guard must fire
        raise AssertionError("expected an out-of-range rejection")


def test_a_schedule_rejects_a_negative_coefficient() -> None:
    subspace = _subspace()
    try:
        apply_schedule(subspace, {0: -1.0})
    except ValueError as error:
        assert "negative" in str(error)
    else:  # pragma: no cover - the guard must fire
        raise AssertionError("expected a negative rejection")


def test_the_plan_reports_the_basis_controls() -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    plan = Apostate(
        Settings.model_validate(
            {
                "model": {"id": "x"},
                "search": {"objective": "constrained", "capability_weight": 0.5},
                "ablation": {"schedule": {"12": 1.2}},
            }
        )
    ).plan()
    assert plan["objective"] == "constrained"
    assert plan["capability_weight"] == 0.5
    assert plan["schedule"] == {"12": 1.2}
    assert plan["direction_path"] is None
