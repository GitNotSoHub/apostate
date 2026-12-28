"""v5.7.9 - every artifact explains the decisions that produced it.

The release closes the provenance gaps left by earlier versions:

1. A probe payload names the adapter it measured, not only its directory, and a
   fold-back carries that digest into the schedule it writes.
2. ``--probe-apply`` records a ``probe`` entry in the basis journal, so the
   replay says exactly which rows the fold-back scaled.
3. A search result records the hyper-parameters that produced it, including the
   prune policy, instead of only the winner and the trace.
4. The benchmark writes its configuration and can gate drift against a stored
   document.
5. ``rank_requirements`` names the module that binds the adapter rank.
6. The run list reports real GGUF sizes, not a key it never sets.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from apostate import __version__, bench
from apostate.ablation import AblationSpec
from apostate.adapter import rank_requirements, suggest_rank
from apostate.cli import _run_rows
from apostate.config import SearchConfig
from apostate.extraction import RefusalSubspace
from apostate.journal import BasisJournal, bind, replay_journal
from apostate.optimization import AdaptiveSearch, SearchRecord, SearchResult
from apostate.probe import PROBE_SCHEMA, FoldBack, adapter_digest, fold_back
from apostate.pruning import PrunePolicy
from apostate.subspace import apply_schedule, subspace_digest_of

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


def _spec(layers: int) -> AblationSpec:
    return AblationSpec(strength=0.7, layer_start=0, layer_end=layers)


def _record(**overrides: object) -> SearchRecord:
    values: dict[str, object] = {
        "iteration": 0,
        "phase": "strength",
        "strength": 0.7,
        "layer_start": 0,
        "layer_end": 3,
        "refusal_rate": 0.05,
        "ppl_delta": 0.01,
        "composite_loss": 0.04,
        "elapsed_s": 1.0,
    }
    values.update(overrides)
    return SearchRecord(**values)  # type: ignore[arg-type]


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
# version and schema
# ---------------------------------------------------------------------------


def test_version_is_579() -> None:
    assert __version__ == "6.6.6"


def test_probe_schema_is_four() -> None:
    # v5.8.4: schema 4 records explicit digest exclusions.
    assert PROBE_SCHEMA == 4


# ---------------------------------------------------------------------------
# adapter digest
# ---------------------------------------------------------------------------


def test_adapter_digest_is_empty_for_a_missing_directory(tmp_path: Path) -> None:
    assert adapter_digest(tmp_path / "nope") == ""


def test_adapter_digest_is_empty_for_a_directory_with_no_adapter_files(tmp_path: Path) -> None:
    assert adapter_digest(tmp_path) == ""


def test_adapter_digest_is_stable_and_content_sensitive(tmp_path: Path) -> None:
    (tmp_path / "adapter_config.json").write_text('{"r": 4}', encoding="utf-8")
    first = adapter_digest(tmp_path)
    assert first
    assert adapter_digest(tmp_path) == first
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")
    second = adapter_digest(tmp_path)
    assert second and second != first


# ---------------------------------------------------------------------------
# probe fold-back provenance
# ---------------------------------------------------------------------------


def _fold_payload() -> dict[str, object]:
    return {
        "points": [
            {"scale": 0.0, "refusal_rate": 0.9, "ppl_delta": 0.0},
            {"scale": 1.0, "refusal_rate": 0.05, "ppl_delta": 0.01},
            {"scale": 1.5, "refusal_rate": 0.0, "ppl_delta": 0.04},
        ]
    }


def test_fold_back_carries_the_probe_digest() -> None:
    fold = fold_back(
        _fold_payload(),
        [0, 1, 2],
        target_refusal=0.1,
        max_ppl_delta=0.05,
        probe_digest="abc123",
    )
    assert fold.probe_digest == "abc123"
    assert fold.to_dict()["probe_digest"] == "abc123"


def test_fold_back_defaults_to_no_digest() -> None:
    fold = fold_back(_fold_payload(), [0], target_refusal=0.1, max_ppl_delta=0.05)
    assert fold.probe_digest == ""
    assert isinstance(fold, FoldBack)


# ---------------------------------------------------------------------------
# journal probe kind
# ---------------------------------------------------------------------------


def test_journal_records_and_replays_a_probe_entry() -> None:
    base = _subspace(3, 8)
    scheduled = apply_schedule(base, {1: 1.5})
    journal = BasisJournal(model_id="demo/model")
    bind(journal, "extract", before=base, after=base)
    bind(
        journal,
        "probe",
        before=base,
        after=scheduled,
        parameters={"schedule": {"1": 1.5}, "probe_digest": "abc"},
    )
    result = replay_journal(base, journal)
    assert result["ok"]
    assert result["digest"] == subspace_digest_of(scheduled)


def test_journal_still_refuses_an_unknown_operation() -> None:
    base = _subspace(2, 4)
    journal = BasisJournal()
    journal.record("mystery", before=subspace_digest_of(base), after=subspace_digest_of(base))
    with pytest.raises(ValueError, match="unknown journal operation"):
        replay_journal(base, journal)


# ---------------------------------------------------------------------------
# rank requirements
# ---------------------------------------------------------------------------


def test_rank_requirements_maximum_is_the_suggested_rank(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)
    spec = _spec(layers)
    requirements = rank_requirements(model, subspace, spec, min_energy=0.99)
    assert requirements
    suggested = suggest_rank(model, subspace, spec, min_energy=0.99)
    assert suggested == max(requirements.values())


def test_rank_requirements_are_bounded_by_the_cap(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)
    requirements = rank_requirements(model, subspace, _spec(layers), rank_cap=1)
    assert set(requirements.values()) == {1}


def test_rank_requirements_rejects_a_bad_energy(fresh_model: object) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    subspace = _subspace(2, 4)
    with pytest.raises(ValueError, match="min_energy"):
        rank_requirements(model, subspace, _spec(2), min_energy=0.0)


# ---------------------------------------------------------------------------
# search configuration
# ---------------------------------------------------------------------------


def test_search_result_emits_its_configuration() -> None:
    record = _record()
    result = SearchResult(best=record, trace=[record], configuration={"optimizer": "tpe"})
    assert result.to_dict()["configuration"] == {"optimizer": "tpe"}


def test_search_configuration_records_the_sampler_and_policy() -> None:
    config = SearchConfig()
    pruner = PrunePolicy(target_refusal=0.1, margin=0.03, min_prompts=6)
    search = AdaptiveSearch(config, n_layers=4, evaluate=lambda *args: None, pruner=pruner)
    configuration = search._configuration()
    assert configuration["optimizer"] == config.optimizer
    assert configuration["tpe"]["multivariate"] is True
    assert configuration["prune"]["target_refusal"] == 0.1
    assert configuration["prune"]["margin"] == 0.03
    assert configuration["refine"]["enabled"] is False


def test_search_configuration_has_no_prune_block_without_a_policy() -> None:
    search = AdaptiveSearch(SearchConfig(), n_layers=3, evaluate=lambda *args: None)
    assert search._configuration()["prune"] is None


# ---------------------------------------------------------------------------
# benchmark drift
# ---------------------------------------------------------------------------


def test_check_drift_accepts_an_identical_run() -> None:
    stored = [_payload("paraboloid", {"tpe": 0.10, "tpe-multivariate": 0.08})]
    current = [_payload("paraboloid", {"tpe": 0.10, "tpe-multivariate": 0.08})]
    assert bench.check_drift(stored, current) == []


def test_check_drift_flags_a_moved_median() -> None:
    stored = [_payload("paraboloid", {"tpe": 0.10})]
    current = [_payload("paraboloid", {"tpe": 0.20})]
    failures = bench.check_drift(stored, current, tolerance=0.25)
    assert len(failures) == 1
    assert "drift" in failures[0]


def test_check_drift_flags_a_missing_surface() -> None:
    failures = bench.check_drift([], [_payload("rugged", {"tpe": 0.1})])
    assert "no baseline for this surface" in failures[0]


def test_check_drift_flags_a_missing_proposer() -> None:
    stored = [_payload("rugged", {"tpe": 0.1})]
    current = [_payload("rugged", {"tpe": 0.1, "random": 0.2})]
    failures = bench.check_drift(stored, current)
    assert "no baseline for this proposer" in failures[0]


def test_bench_document_records_the_configuration(tmp_path: Path) -> None:
    destination = tmp_path / "bench.json"
    code = bench.main(
        [
            "--surface",
            "paraboloid",
            "--dimension",
            "2",
            "--budget",
            "4",
            "--seeds",
            "2",
            "--output",
            str(destination),
        ]
    )
    assert code == 0
    document = json.loads(destination.read_text(encoding="utf-8"))
    assert document["configuration"]["dimension"] == 2
    assert document["configuration"]["budget"] == 4
    assert document["configuration"]["surfaces"] == ["paraboloid"]


def test_bench_baseline_gate_fails_on_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored = tmp_path / "stored.json"
    stored.write_text(
        json.dumps({"payloads": [_payload("paraboloid", {"tpe": 0.10})]}),
        encoding="utf-8",
    )
    drifted = _payload("paraboloid", {"tpe": 0.40})
    monkeypatch.setattr(bench, "run_benchmark", lambda *args, **kwargs: drifted)
    code = bench.main(
        [
            "--surface",
            "paraboloid",
            "--seeds",
            "2",
            "--json",
            "--baseline",
            str(stored),
            "--require-stable",
        ]
    )
    assert code == 1


def test_bench_baseline_without_require_stable_reports_but_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored = tmp_path / "stored.json"
    stored.write_text(
        json.dumps({"payloads": [_payload("paraboloid", {"tpe": 0.10})]}),
        encoding="utf-8",
    )
    drifted = _payload("paraboloid", {"tpe": 0.40})
    monkeypatch.setattr(bench, "run_benchmark", lambda *args, **kwargs: drifted)
    code = bench.main(
        [
            "--surface",
            "paraboloid",
            "--seeds",
            "2",
            "--json",
            "--baseline",
            str(stored),
        ]
    )
    assert code == 0


# ---------------------------------------------------------------------------
# run list
# ---------------------------------------------------------------------------


def test_run_rows_report_real_gguf_sizes(tmp_path: Path) -> None:
    run = tmp_path / "demo_abliterated"
    meta = run / "apostate"
    meta.mkdir(parents=True)
    (meta / "apostate_report.json").write_text(
        json.dumps(
            {
                "model": "demo/model",
                "ablation": {"strength": 0.5},
                "final": {
                    "refusal": {"rate": 0.1},
                    "perplexity": {"delta": 0.01},
                    "kl": {"mean_kl": 0.02},
                },
                "screen": {"verdict": "pass"},
            }
        ),
        encoding="utf-8",
    )
    (run / "model.gguf").write_bytes(b"x" * 2048)
    (tmp_path / "empty_abliterated").mkdir()

    rows = _run_rows(tmp_path, "apostate")
    assert len(rows) == 1
    assert rows[0]["gguf_bytes"] == 2048
    assert rows[0]["gguf"] is True
    assert sum(row["gguf_bytes"] for row in rows) == 2048


def test_run_rows_are_empty_without_runs(tmp_path: Path) -> None:
    assert _run_rows(tmp_path, "apostate") == []
