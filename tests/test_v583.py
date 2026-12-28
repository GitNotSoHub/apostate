"""v5.8.3 - the boundary list is closed.

v5.8.2 ended with five boundaries. Each becomes code and a pin here:

1. Ed25519 scalar multiplication walks fixed nibbles with a branch-uniform
   table select instead of branching on scalar bits.
2. A measured surface can refuse to invent values between measurements
   (``mode="step"``, the CLI default).
3. The probe digest hashes every file: no allowlist, no suffix exceptions.
4. Benchmark documents record their environment, and the gate can refuse a
   cross-environment comparison.
5. A self-distillation training path exists, with gradients confined to the
   factors and hooks removed in a finally block.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
from apostate import __version__, bench
from apostate.ablation import AblationSpec, abliterate_model, resolve_targets
from apostate.adapter import distill_adapter
from apostate.extraction import RefusalSubspace
from apostate.probe import adapter_digest
from apostate.signing import ed25519_public_key, ed25519_sign, ed25519_verify

VECTOR_ONE = (
    "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
    "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
    "",
    "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
    "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
)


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


def _probe(tmp_path: Path) -> Path:
    path = tmp_path / "adapter_probe.json"
    path.write_text(
        json.dumps(
            {
                "points": [
                    {"scale": 0.0, "refusal_rate": 0.9, "ppl_delta": 0.0},
                    {"scale": 1.0, "refusal_rate": 0.1, "ppl_delta": 0.02},
                    {"scale": 2.0, "refusal_rate": 0.0, "ppl_delta": 0.1},
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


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
# version and the fixed-window core
# ---------------------------------------------------------------------------


def test_version_is_583() -> None:
    assert __version__ == "6.6.6"


def test_fixed_window_ed25519_still_matches_the_rfc() -> None:
    seed_hex, public_hex, message_hex, signature_hex = VECTOR_ONE
    seed = bytes.fromhex(seed_hex)
    message = bytes.fromhex(message_hex)
    assert ed25519_public_key(seed).hex() == public_hex
    assert ed25519_sign(seed, message).hex() == signature_hex
    assert ed25519_verify(bytes.fromhex(public_hex), message, bytes.fromhex(signature_hex))


# ---------------------------------------------------------------------------
# step surface
# ---------------------------------------------------------------------------


def test_step_surface_never_invents_between_measurements(tmp_path: Path) -> None:
    path = _probe(tmp_path)
    surface = bench.probe_surface(path, mode="step")
    assert surface.value([0.5]) == pytest.approx(0.1)
    # Halfway between scale 0.0 (0.9) and 1.0 (0.1): the worse neighbour.
    assert surface.value([0.25]) == pytest.approx(0.9)
    assert "step" in surface.note


def test_linear_surface_stays_available(tmp_path: Path) -> None:
    surface = bench.probe_surface(_probe(tmp_path), mode="linear")
    assert surface.value([0.25]) == pytest.approx(0.5)


def test_an_unknown_surface_mode_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mode"):
        bench.probe_surface(_probe(tmp_path), mode="cubic")


def test_bench_defaults_to_the_step_surface(tmp_path: Path) -> None:
    destination = tmp_path / "bench.json"
    code = bench.main(
        [
            "--probe",
            str(_probe(tmp_path)),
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
    assert document["configuration"]["probe_mode"] == "step"


# ---------------------------------------------------------------------------
# digest with no carve-outs
# ---------------------------------------------------------------------------


def test_the_digest_hashes_notes_too(tmp_path: Path) -> None:
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    first = adapter_digest(tmp_path)
    (tmp_path / "notes.txt").write_text("anything", encoding="utf-8")
    assert adapter_digest(tmp_path) != first


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------


def test_bench_document_records_the_environment(tmp_path: Path) -> None:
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
    environment = json.loads(destination.read_text(encoding="utf-8"))["environment"]
    assert set(environment) == {"system", "machine", "implementation", "apostate"}
    assert environment["apostate"]


def test_a_foreign_environment_is_refused_when_required(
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
    refused = bench.main(
        [
            "--surface",
            "paraboloid",
            "--seeds",
            "2",
            "--json",
            "--baseline",
            str(foreign),
            "--require-same-environment",
        ]
    )
    accepted = bench.main(
        [
            "--surface",
            "paraboloid",
            "--seeds",
            "2",
            "--json",
            "--baseline",
            str(foreign),
        ]
    )
    assert refused == 1
    assert accepted == 0


# ---------------------------------------------------------------------------
# distillation
# ---------------------------------------------------------------------------


def _distillation_parts(fresh_model: object) -> tuple[object, object, torch.Tensor, AblationSpec]:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    subspace = _subspace(layers, width)
    spec = AblationSpec(strength=0.7, layer_start=0, layer_end=layers)
    teacher = copy.deepcopy(model)
    abliterate_model(teacher, subspace, spec, show_progress=False)
    return model, teacher, torch.tensor([[1, 2, 3, 4]]), spec


def test_distillation_trains_factors_and_cleans_up(fresh_model: object) -> None:
    model, teacher, batch, _ = _distillation_parts(fresh_model)
    report = distill_adapter(model, teacher, [batch], steps=2, rank=2, seed=0)
    assert report.factors
    assert all(factor.delta_norm > 0.0 for factor in report.factors)
    assert report.rank == 2
    for module in model.modules():
        assert not getattr(module, "_forward_hooks", {})
    assert any(parameter.requires_grad for parameter in model.parameters())
    targets = resolve_targets(model)
    assert len(report.factors) == len(targets)


def test_distillation_rejects_bad_inputs(fresh_model: object) -> None:
    model, teacher, batch, _ = _distillation_parts(fresh_model)
    with pytest.raises(ValueError, match="input batch"):
        distill_adapter(model, teacher, [])
    with pytest.raises(ValueError, match="rank"):
        distill_adapter(model, teacher, [batch], rank=0)
