"""v5.8.0 - one projection per module.

The release closes the double-projection gap carried since the adapter path was
added: ``suggest_rank`` measured every target and ``build_adapter`` projected it
again. A plan measures once, optionally keeps the deltas on disk, and the build
consumes them — refusing a plan measured under other parameters or against
another basis.

It also widens the probe digest to every artifact-shaped file, makes the
benchmark's drift structured and reportable, and fingerprints the search
configuration so two runs can be compared without reading two reports.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from apostate import __version__, bench
from apostate.ablation import AblationSpec, resolve_targets
from apostate.adapter import (
    AdapterPlan,
    build_adapter,
    plan_adapter,
    rank_requirements,
)
from apostate.cli import cli
from apostate.config import SearchConfig, Settings
from apostate.extraction import RefusalSubspace
from apostate.optimization import AdaptiveSearch
from apostate.probe import adapter_digest
from apostate.subspace import apply_schedule

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _subspace(n_layers: int, width: int, k: int = 3, seed: int = 0) -> RefusalSubspace:
    torch.manual_seed(seed)
    raw = torch.randn(n_layers + 1, k, width)
    q, _ = torch.linalg.qr(raw.transpose(1, 2))
    directions = q.transpose(1, 2).contiguous()
    weights = torch.ones(n_layers + 1, k)
    weights[:, 1:] = torch.linspace(0.6, 0.2, k - 1)
    return RefusalSubspace(
        directions=directions,
        weights=weights,
        explained_variance=torch.ones(n_layers + 1, k),
        n_pairs=4,
        pca_components=k,
        orthogonalized=False,
    )


def _spec(layers: int, strength: float = 0.7) -> AblationSpec:
    return AblationSpec(strength=strength, layer_start=0, layer_end=layers)


def _payload(surface: str, medians: dict[str, float]) -> dict[str, object]:
    return {
        "surface": surface,
        "dimension": 2,
        "budget": 4,
        "seeds": 2,
        "note": "fixture",
        "proposers": {name: {"median": value} for name, value in medians.items()},
    }


# ---------------------------------------------------------------------------
# version
# ---------------------------------------------------------------------------


def test_version_is_580() -> None:
    assert __version__ == "6.6.6"


# ---------------------------------------------------------------------------
# plan type
# ---------------------------------------------------------------------------


def test_adapter_plan_round_trips() -> None:
    plan = AdapterPlan(
        requirements={"a": 4, "b": 2},
        binding_module="a",
        binding_rank=4,
        spec_digest="s",
        subspace_digest="u",
        store="/tmp/store",
        files={"a": "a.pt", "b": "b.pt"},
        modules=["a", "b"],
    )
    restored = AdapterPlan.from_dict(plan.to_dict())
    assert restored.requirements == plan.requirements
    assert restored.binding_module == "a"
    assert restored.files == plan.files


def test_adapter_plan_from_dict_rejects_a_non_plan() -> None:
    with pytest.raises(ValueError, match="requirements"):
        AdapterPlan.from_dict({})


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------


def test_plan_requirements_match_rank_requirements(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)
    spec = _spec(layers)
    plan = plan_adapter(model, subspace, spec, min_energy=0.99)
    assert plan.requirements == rank_requirements(model, subspace, spec, min_energy=0.99)
    assert plan.binding_module is not None
    assert plan.binding_rank == max(plan.requirements.values())


def test_plan_with_a_store_writes_every_delta(fresh_model: object, tmp_path: Path) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)
    plan = plan_adapter(model, subspace, _spec(layers), store=tmp_path / "plan")
    assert plan.store
    assert plan.files
    for filename in plan.files.values():
        assert (tmp_path / "plan" / filename).is_file()


def test_build_from_a_plan_matches_a_plain_build(fresh_model: object, tmp_path: Path) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)
    spec = _spec(layers)
    targets = resolve_targets(model)

    plain = build_adapter(model, subspace, spec, targets=targets)
    plan = plan_adapter(model, subspace, spec, store=tmp_path / "plan", targets=targets)
    cached = build_adapter(model, subspace, spec, targets=targets, plan=plan)

    assert [factor.module for factor in plain.factors] == [
        factor.module for factor in cached.factors
    ]
    for left, right in zip(plain.factors, cached.factors, strict=True):
        assert torch.allclose(left.a, right.a, atol=1e-6)
        assert torch.allclose(left.b, right.b, atol=1e-6)


def test_a_stale_plan_is_refused_on_the_spec(fresh_model: object, tmp_path: Path) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)
    plan = plan_adapter(model, subspace, _spec(layers, 0.7), store=tmp_path / "plan")
    with pytest.raises(ValueError, match="different ablation parameters"):
        build_adapter(model, subspace, _spec(layers, 0.9), plan=plan)


def test_a_stale_plan_is_refused_on_the_basis(fresh_model: object, tmp_path: Path) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)
    spec = _spec(layers)
    plan = plan_adapter(model, subspace, spec, store=tmp_path / "plan")
    moved = apply_schedule(subspace, {1: 1.2})
    with pytest.raises(ValueError, match="different subspace"):
        build_adapter(model, moved, spec, plan=plan)


def test_a_plan_without_a_store_still_builds(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)
    spec = _spec(layers)
    plan = plan_adapter(model, subspace, spec)
    assert plan.store == ""
    report = build_adapter(model, subspace, spec, plan=plan)
    assert report.factors


# ---------------------------------------------------------------------------
# probe digest breadth
# ---------------------------------------------------------------------------


def test_adapter_digest_sees_extra_artifact_files(tmp_path: Path) -> None:
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    first = adapter_digest(tmp_path)
    (tmp_path / "trainer_state.pt").write_bytes(b"state")
    assert adapter_digest(tmp_path) != first


def test_adapter_digest_ignores_non_artifacts(tmp_path: Path) -> None:
    # v5.8.3: no carve-outs — every file counts in the artifact identity.
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    first = adapter_digest(tmp_path)
    (tmp_path / "notes.txt").write_text("not an artifact", encoding="utf-8")
    assert adapter_digest(tmp_path) != first


# ---------------------------------------------------------------------------
# drift rows and report
# ---------------------------------------------------------------------------


def test_drift_rows_are_structured() -> None:
    stored = [_payload("paraboloid", {"tpe": 0.10})]
    current = [_payload("paraboloid", {"tpe": 0.15})]
    rows = bench.drift_rows(stored, current)
    assert rows[0]["proposer"] == "tpe"
    assert rows[0]["baseline"] == 0.10
    assert rows[0]["current"] == 0.15
    assert rows[0]["drift"] == pytest.approx(0.5)
    assert rows[0]["reason"] == ""


def test_drift_rows_mark_a_missing_surface() -> None:
    rows = bench.drift_rows([], [_payload("rugged", {"tpe": 0.1})])
    assert rows[0]["reason"] == "no baseline for this surface"
    assert rows[0]["drift"] is None


def test_drift_report_is_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stored = tmp_path / "stored.json"
    stored.write_text(
        json.dumps({"payloads": [_payload("paraboloid", {"tpe": 0.10})]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        bench,
        "run_benchmark",
        lambda *args, **kwargs: _payload("paraboloid", {"tpe": 0.30}),
    )
    report = tmp_path / "drift.json"
    code = bench.main(
        [
            "--surface",
            "paraboloid",
            "--seeds",
            "2",
            "--json",
            "--baseline",
            str(stored),
            "--drift-report",
            str(report),
        ]
    )
    assert code == 0
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["rows"][0]["drift"] == pytest.approx(2.0)
    assert payload["tolerance"] == 0.25


def test_improvement_gate_honours_the_named_proposers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _payload("paraboloid", {"tpe": 0.2, "random": 0.1})
    monkeypatch.setattr(bench, "run_benchmark", lambda *args, **kwargs: payload)
    passing = bench.main(
        [
            "--surface",
            "paraboloid",
            "--seeds",
            "2",
            "--json",
            "--require-improvement",
            "--reference",
            "tpe",
            "--candidate",
            "random",
        ]
    )
    failing = bench.main(
        [
            "--surface",
            "paraboloid",
            "--seeds",
            "2",
            "--json",
            "--require-improvement",
            "--reference",
            "random",
            "--candidate",
            "tpe",
        ]
    )
    assert passing == 0
    assert failing == 1


# ---------------------------------------------------------------------------
# configuration fingerprint and surface
# ---------------------------------------------------------------------------


def test_search_configuration_is_fingerprinted() -> None:
    first = AdaptiveSearch(SearchConfig(), 3, lambda *args: None)._configuration()
    assert first["fingerprint"]
    second = AdaptiveSearch(SearchConfig(max_iterations=7), 3, lambda *args: None)._configuration()
    assert second["fingerprint"] != first["fingerprint"]


def test_cli_exposes_the_plan_cache() -> None:
    names = {parameter.name for parameter in cli.params}
    assert "adapter_plan_cache" in names


def test_config_defaults_to_no_plan_cache() -> None:
    assert Settings().output.adapter_plan_cache is None
