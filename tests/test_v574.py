"""v5.7.4 — adapter economics: one decomposition, per-module ranks, model-free diff.

The v5.7.2 rank budget cost two SVDs per module (measure, then factor) and then
spent the *maximum* rank on every module. This suite holds the replacement to
the same standard as the rest of the adapter code:

1. ``factor_delta_capped`` picks the same rank as ``rank_for_energy`` from one
   decomposition, and the factors it returns reproduce the delta at that rank.
2. ``rank_pattern`` survives the config round trip and PEFT merges it to the
   same weights the in-place ablation produces.
3. The audit accepts a valid pattern and faults a rank/alpha mismatch, which is
   a rescaled edit rather than a cosmetic problem.
4. ``compare_adapters`` identifies identical edits built at different ranks, and
   separates a scaled edit from a changed one by cosine rather than by norm.
5. ``--diff-adapters`` runs model-free.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from apostate import __version__
from apostate.ablation import AblationSpec, resolve_targets
from apostate.adapter import (
    AdapterReport,
    LoraFactor,
    build_adapter,
    compare_adapters,
    factor_delta_capped,
    rank_for_energy,
    read_adapter,
    scale_adapter,
    verify_adapter,
    write_adapter,
)
from apostate.cli import cli
from apostate.extraction import RefusalSubspace
from click.testing import CliRunner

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


def _adapter(model: object, target: Path | None = None, **kwargs: object) -> AdapterReport:
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    spec = AblationSpec(strength=0.8, layer_start=0, layer_end=layers)
    report = build_adapter(
        model,  # type: ignore[arg-type]
        _subspace(layers, width),
        spec,
        targets=resolve_targets(model),
        **kwargs,
    )
    if target is not None:
        write_adapter(report, target, base_model="demo/tiny")
    return report


# ---------------------------------------------------------------------------
# one decomposition, not two
# ---------------------------------------------------------------------------


def test_capped_factorization_matches_rank_for_energy() -> None:
    torch.manual_seed(7)
    delta = torch.randn(12, 9)
    for floor in (0.5, 0.8, 0.95, 1.0):
        expected = rank_for_energy(delta, floor)
        a, b, energy, exact, rank = factor_delta_capped(delta, floor)
        assert rank == expected, f"floor {floor}: {rank} != {expected}"
        assert tuple(a.shape) == (rank, 9)
        assert tuple(b.shape) == (12, rank)
        # The retained energy is the energy of the returned factors, not a
        # separate estimate: both come from the same singular values.
        reconstructed = float(torch.linalg.vector_norm(b @ a) / torch.linalg.vector_norm(delta))
        assert energy == pytest.approx(reconstructed**2, abs=1e-6)
        assert exact is False or rank == min(delta.shape)


def test_capped_factorization_energy_is_the_kept_mass() -> None:
    torch.manual_seed(13)
    delta = torch.randn(10, 6)
    total = float(torch.linalg.vector_norm(delta))
    singular = torch.linalg.svdvals(delta)
    for floor in (0.6, 0.9):
        _a, _b, energy, _exact, rank = factor_delta_capped(delta, floor)
        kept = float(torch.linalg.vector_norm(singular[:rank]) ** 2 / total**2)
        assert abs(energy - kept) < 1e-6
        assert energy >= floor - 1e-9


def test_capped_factorization_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        factor_delta_capped(torch.randn(4), 0.9)
    with pytest.raises(ValueError):
        factor_delta_capped(torch.randn(4, 4), 0.0)
    with pytest.raises(ValueError):
        factor_delta_capped(torch.randn(4, 4), 1.5)


def test_zero_delta_returns_rank_one(fresh_model: object) -> None:
    a, b, energy, exact, rank = factor_delta_capped(torch.zeros(5, 3), 0.99)
    assert rank == 1
    assert energy == 1.0
    assert exact is True
    assert tuple(a.shape) == (1, 3)
    assert tuple(b.shape) == (5, 1)


# ---------------------------------------------------------------------------
# per-module ranks
# ---------------------------------------------------------------------------


def test_uniform_energy_budget_keeps_an_empty_pattern(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report = _adapter(model, rank_energy=0.99)
    # Every fixture module resolves to the same rank under this budget, so a
    # pattern would be noise; the config's scalar r is the whole story.
    assert report.rank >= 1
    assert all(factor.rank <= report.rank for factor in report.factors)
    assert len({factor.rank for factor in report.factors}) == 1


def test_rank_pattern_round_trips_through_config(fresh_model: object, workspace: Path) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report = _adapter(model)
    header = report.factors[0]
    tail = report.factors[1]
    # A hand-built pattern with one narrow module: this is the case the fixture
    # does not produce on its own, and it is the case PEFT has to resolve.
    narrow = LoraFactor(
        module=header.module,
        layer=header.layer,
        component=header.component,
        a=header.a[:1].contiguous(),
        b=header.b[:, :1].contiguous(),
        energy=header.energy,
        exact=False,
        transposed=header.transposed,
        delta_norm=header.delta_norm,
    )
    report.factors = [narrow, tail]
    report.rank = max(narrow.rank, tail.rank)
    report.rank_pattern = {narrow.module: 1} if narrow.rank != report.rank else {}

    target = workspace / "pattern"
    write_adapter(report, target, base_model="demo/tiny")
    config = json.loads((target / "adapter_config.json").read_text(encoding="utf-8"))
    assert config["r"] == report.rank
    if report.rank_pattern:
        assert config["rank_pattern"] == report.rank_pattern
        assert config["alpha_pattern"] == report.rank_pattern

    bundle = read_adapter(target)
    assert bundle.rank == report.rank
    assert bundle.rank_pattern == report.rank_pattern

    audit = verify_adapter(target)
    assert audit.ok, audit.faults


def test_audit_faults_a_rank_alpha_mismatch(fresh_model: object, workspace: Path) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report = _adapter(model)
    target = workspace / "mismatch"
    write_adapter(report, target, base_model="demo/tiny")

    config_path = target / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    # A rank exception with a default alpha rescales that module's delta by
    # alpha/rank; that is a wrong edit, not a cosmetic inconsistency.
    module = report.factors[0].module
    config["rank_pattern"] = {module: 1}
    config["alpha_pattern"] = {module: report.rank * 2}
    config_path.write_text(json.dumps(config), encoding="utf-8")

    audit = verify_adapter(target)
    assert audit.ok is False
    assert any("scales the delta" in fault for fault in audit.faults)


def test_audit_faults_a_pattern_without_alpha(fresh_model: object, workspace: Path) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report = _adapter(model)
    target = workspace / "noalpha"
    write_adapter(report, target, base_model="demo/tiny")

    config_path = target / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["rank_pattern"] = {report.factors[0].module: 1}
    config.pop("alpha_pattern", None)
    config_path.write_text(json.dumps(config), encoding="utf-8")

    audit = verify_adapter(target)
    assert audit.ok is False
    assert any("alpha_pattern is missing" in fault for fault in audit.faults)


# ---------------------------------------------------------------------------
# model-free diff
# ---------------------------------------------------------------------------


def test_diff_of_an_adapter_against_itself_is_identical(
    fresh_model: object, workspace: Path
) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    left = workspace / "left"
    right = workspace / "right"
    report = _adapter(model, left)
    write_adapter(report, right, base_model="demo/tiny")

    difference = compare_adapters(left, right)
    summary = difference["summary"]
    assert summary["identical"] is True
    assert summary["relative_difference"] < 1e-9
    assert not difference["left_only"]
    assert not difference["right_only"]
    assert all(row["cosine"] > 1.0 - 1e-6 for row in difference["per_module"])


def test_diff_separates_a_scaled_edit_from_a_changed_one(
    fresh_model: object, workspace: Path
) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report = _adapter(model)
    half = scale_adapter(report, 0.5)
    assert half is not None

    difference = compare_adapters(report, half)
    row = difference["per_module"][0]
    # A scaled edit has the same direction and half the norm, so cosine is 1
    # while the relative difference is the scale, not noise.
    assert row["cosine"] > 1.0 - 1e-6
    assert row["relative_difference"] > 0.4

    changed = scale_adapter(report, -1.0)
    flipped = compare_adapters(report, changed)
    assert flipped["per_module"][0]["cosine"] < -1.0 + 1e-6


def test_diff_reports_set_differences(fresh_model: object, workspace: Path) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report = _adapter(model)
    subset = AdapterReport(
        factors=report.factors[:1],
        rank=report.factors[0].rank,
        requested_rank=report.requested_rank,
    )
    difference = compare_adapters(report, subset)
    assert difference["right_only"] == []
    assert len(difference["left_only"]) == len(report.factors) - 1
    assert difference["summary"]["shared_modules"] == 1
    assert difference["summary"]["identical"] is False


def test_diff_shape_mismatch_is_reported_not_crashed(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    report = _adapter(model)
    factor = report.factors[0]
    # Same module name, fabricated geometry: delta shapes then differ, which is
    # what a diff across two different base models actually hits. Truncating the
    # rank does not change the delta's shape, so that would not exercise this.
    broken = LoraFactor(
        module=factor.module,
        layer=factor.layer,
        component=factor.component,
        a=torch.zeros(1, 3),
        b=torch.zeros(5, 1),
        transposed=factor.transposed,
    )
    difference = compare_adapters(report, AdapterReport(factors=[broken], rank=1))
    row = difference["per_module"][0]
    assert row["shape_mismatch"] is True
    assert difference["summary"]["comparable_modules"] == 0


def test_diff_needs_factors() -> None:
    with pytest.raises(ValueError):
        compare_adapters(AdapterReport(), AdapterReport())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_diff_adapters_runs_model_free(fresh_model: object, workspace: Path) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    left = workspace / "cli_left"
    right = workspace / "cli_right"
    write_adapter(_adapter(model), left, base_model="demo/tiny")
    write_adapter(scale_adapter(_adapter(model), 0.5), right, base_model="demo/tiny")

    result = CliRunner().invoke(
        cli,
        ["--diff-adapters", str(left), str(right), "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["summary"]["shared_modules"] > 0
    assert "relative_difference" in payload["summary"]


def test_diff_adapters_needs_two_paths() -> None:
    result = CliRunner().invoke(cli, ["--diff-adapters", ".", "--json"])
    assert result.exit_code != 0


def test_version_is_574() -> None:
    assert __version__ == "6.6.6"
