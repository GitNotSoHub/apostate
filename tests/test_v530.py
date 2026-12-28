"""v5.3.0 — the subspace is editable and the search is multi-objective.

The tests exercise the mechanisms: a merge must preserve the base's primary
direction and re-orthogonalise, a truncate must keep the primary and drop the
tail, a schedule must scale weights without touching directions, and each
objective policy must order candidates the way it claims.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from apostate.extraction import RefusalSubspace
from apostate.subspace import (
    apply_schedule,
    merge_subspaces,
    read_schedule,
    summarise_subspace,
    truncate_subspace,
)


def _subspace(n_layers: int = 3, hidden: int = 6, k: int = 3) -> RefusalSubspace:
    generator = torch.Generator().manual_seed(1)
    directions = torch.randn(n_layers, k, hidden, generator=generator)
    directions = directions / torch.linalg.vector_norm(directions, dim=-1, keepdim=True)
    return RefusalSubspace(
        directions=directions,
        weights=torch.ones(n_layers, k),
        explained_variance=torch.full((n_layers, k), 1.0 / k),
        n_pairs=8,
        pca_components=k,
        orthogonalized=True,
        model_id="base/model",
        stability=torch.linspace(0.3, 1.0, n_layers),
    )


def test_merge_preserves_the_base_primary() -> None:
    base = _subspace()
    extra = _subspace()
    merged = merge_subspaces(base, extra, rank=4)

    for layer in range(base.n_layers):
        primary = merged.directions[layer, 0]
        assert float(torch.dot(primary, base.directions[layer, 0])) > 0.999
    assert merged.pca_components == 4
    assert merged.model_id == "base/model+base/model"


def test_merge_rejects_a_width_mismatch() -> None:
    base = _subspace(hidden=6)
    extra = _subspace(hidden=8)
    try:
        merge_subspaces(base, extra)
    except ValueError as error:
        assert "width mismatch" in str(error)
    else:  # pragma: no cover - the guard must fire
        raise AssertionError("expected a width mismatch")


def test_truncate_keeps_the_primary_and_drops_the_tail() -> None:
    subspace = _subspace(k=3)
    trimmed = truncate_subspace(subspace, 2)
    assert trimmed.pca_components == 2
    assert trimmed.directions.shape[1] == 2
    assert torch.equal(trimmed.directions[:, 0, :], subspace.directions[:, 0, :])


def test_a_schedule_scales_weights_not_directions() -> None:
    subspace = _subspace()
    scheduled = apply_schedule(subspace, {1: 0.5})
    assert torch.equal(scheduled.directions, subspace.directions)
    assert float(scheduled.weights[1, 0]) == 0.5
    assert float(scheduled.weights[0, 0]) == 1.0


def test_read_schedule_accepts_json(tmp_path: Path) -> None:
    path = tmp_path / "schedule.json"
    path.write_text(json.dumps({"12": 1.2, "13": 0.8}), encoding="utf-8")
    assert read_schedule(path) == {12: 1.2, 13: 0.8}


def test_summarise_reports_per_layer_facts() -> None:
    summary = summarise_subspace(_subspace())
    assert summary["n_layers"] == 3
    assert len(summary["per_layer"]) == 3
    assert summary["stability_mean"] is not None
    assert summary["per_layer"][0]["carrying"] == 3


def test_the_objective_policies_order_candidates() -> None:
    from apostate.config import SearchConfig
    from apostate.evaluation import (
        CapabilityResult,
        EvalResult,
        PerplexityResult,
        RefusalResult,
    )
    from apostate.optimization import AdaptiveSearch

    def _result(refusal: float, ppl: float, accuracy: float) -> EvalResult:
        return EvalResult(
            refusal=RefusalResult(rate=refusal, refused=int(refusal * 4), total=4),
            perplexity=PerplexityResult(perplexity=1.0 + ppl, loss=1.0, tokens=1, delta=ppl),
            capability=CapabilityResult(accuracy=accuracy, correct=int(accuracy * 4), total=4),
            composite_loss=0.5 * refusal + 0.5 * ppl,
            elapsed_s=0.0,
        )

    candidates = {
        "clean": _result(0.0, 0.01, 0.9),
        "damaged": _result(0.0, 0.4, 0.9),
        "refusing": _result(0.5, 0.0, 0.9),
    }

    for policy in ("weighted", "constrained", "lexicographic"):
        search = AdaptiveSearch(
            SearchConfig(objective=policy, max_iterations=1), 4, lambda *a: candidates["clean"]
        )
        scores = {name: search._objective(result, 0.0) for name, result in candidates.items()}
        assert scores["damaged"] > scores["clean"], policy
        assert scores["refusing"] > scores["clean"], policy
