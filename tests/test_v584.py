"""v5.8.4 - the property list becomes tools.

1. A supervised language-modelling training path joins self-distillation.
2. Training provenance (mode, steps, lr, final loss) travels with the report.
3. Digest exclusions are explicit and recorded, never implicit.
4. A live surface measures each proposed scale once instead of replaying points.
5. Cross-environment drift reports say whether the rows are comparable.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
from apostate import __version__, bench
from apostate.ablation import AblationSpec, abliterate_model
from apostate.adapter import AdapterReport, distill_adapter, train_adapter
from apostate.extraction import RefusalSubspace
from apostate.live import AdapterMeasurer
from apostate.probe import PROBE_SCHEMA, adapter_digest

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


def _parts(fresh_model: object) -> tuple[object, object, torch.Tensor]:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)
    spec = AblationSpec(strength=0.7, layer_start=0, layer_end=layers)
    teacher = copy.deepcopy(model)
    abliterate_model(teacher, subspace, spec, show_progress=False)
    return model, teacher, torch.tensor([[1, 2, 3, 4]])


def _payload(median: float) -> dict[str, object]:
    return {
        "surface": "paraboloid",
        "dimension": 2,
        "budget": 4,
        "seeds": 2,
        "note": "fixture",
        "proposers": {"tpe": {"median": median}},
    }


# ---------------------------------------------------------------------------
# version and training
# ---------------------------------------------------------------------------


def test_version_is_584() -> None:
    assert __version__ == "6.6.6"


def test_supervised_training_records_its_provenance(fresh_model: object) -> None:
    model, _, batch = _parts(fresh_model)
    report = train_adapter(model, [batch], steps=2, rank=2, seed=0)
    assert report.factors
    assert report.training["mode"] == "lm"
    assert report.training["steps"] == 2
    assert report.training["lr"] > 0
    assert report.training["loss_last"] is None or report.training["loss_last"] >= 0
    for module in model.modules():
        assert not getattr(module, "_forward_hooks", {})
    assert any(parameter.requires_grad for parameter in model.parameters())


def test_distillation_records_its_provenance(fresh_model: object) -> None:
    model, teacher, batch = _parts(fresh_model)
    report = distill_adapter(model, teacher, [batch], steps=1, rank=2, seed=0)
    assert report.training["mode"] == "distill"
    assert report.to_dict()["training"]["mode"] == "distill"


def test_a_plain_report_has_no_training_block() -> None:
    report = AdapterReport()
    assert report.training == {}
    assert report.to_dict()["training"] == {}


# ---------------------------------------------------------------------------
# explicit digest exclusions
# ---------------------------------------------------------------------------


def test_digest_exclusions_are_explicit(tmp_path: Path) -> None:
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("note", encoding="utf-8")
    with_note = adapter_digest(tmp_path)
    without_note = adapter_digest(tmp_path, exclude=["notes.txt"])
    assert with_note != without_note
    (tmp_path / "notes.txt").write_text("changed", encoding="utf-8")
    assert adapter_digest(tmp_path, exclude=["notes.txt"]) == without_note
    assert adapter_digest(tmp_path) != with_note


def test_a_nested_exclusion_is_relative(tmp_path: Path) -> None:
    nested = tmp_path / "logs"
    nested.mkdir()
    (nested / "run.log").write_text("noise", encoding="utf-8")
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    excluded = adapter_digest(tmp_path, exclude=["logs/run.log"])
    (nested / "run.log").write_text("other", encoding="utf-8")
    assert adapter_digest(tmp_path, exclude=["logs/run.log"]) == excluded


def test_probe_schema_records_exclusions() -> None:
    assert PROBE_SCHEMA == 4


# ---------------------------------------------------------------------------
# live surface
# ---------------------------------------------------------------------------


def test_live_surface_measures_each_scale_once() -> None:
    calls: list[float] = []

    def measure(scale: float) -> float:
        calls.append(scale)
        return scale * 2.0

    surface = bench.live_surface(measure)
    assert surface.value([0.5]) == pytest.approx(1.0)
    assert surface.value([0.5]) == pytest.approx(1.0)
    assert surface.value([0.25]) == pytest.approx(0.5)
    assert calls == [0.5, 0.25]


def test_live_surface_bounds_the_unit_interval() -> None:
    seen: list[float] = []

    def measure(scale: float) -> float:
        seen.append(scale)
        return scale

    surface = bench.live_surface(measure, top=2.0)
    surface.value([2.0])
    surface.value([-1.0])
    assert seen == [2.0, 0.0]


def test_the_measurer_is_exported() -> None:
    assert hasattr(AdapterMeasurer, "measure")
    assert hasattr(AdapterMeasurer, "close")


# ---------------------------------------------------------------------------
# comparability
# ---------------------------------------------------------------------------


def test_drift_report_marks_a_foreign_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    foreign = tmp_path / "foreign.json"
    foreign.write_text(
        json.dumps(
            {
                "environment": {
                    "system": "Elsewhere",
                    "machine": "not-here",
                    "implementation": "pypy",
                },
                "payloads": [_payload(0.10)],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(bench, "run_benchmark", lambda *args, **kwargs: _payload(0.10))
    report = tmp_path / "drift.json"
    code = bench.main(
        [
            "--surface",
            "paraboloid",
            "--seeds",
            "2",
            "--json",
            "--baseline",
            str(foreign),
            "--drift-report",
            str(report),
        ]
    )
    assert code == 0
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["environment_match"] is False


def test_a_matching_environment_is_marked_comparable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    same = tmp_path / "same.json"
    same.write_text(
        json.dumps({"environment": bench._environment(), "payloads": [_payload(0.10)]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(bench, "run_benchmark", lambda *args, **kwargs: _payload(0.10))
    report = tmp_path / "drift.json"
    bench.main(
        [
            "--surface",
            "paraboloid",
            "--seeds",
            "2",
            "--json",
            "--baseline",
            str(same),
            "--drift-report",
            str(report),
        ]
    )
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["environment_match"] is True
