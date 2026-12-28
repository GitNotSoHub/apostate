"""v5.8.2 - close the carried gaps in code.

1. Plan precision is shipped: dtype epsilon in the manifest and in the report.
2. The plan carries its coefficients, so the build does not recompute them.
3. Manifests can be signed with Ed25519 and verified with a public key.
4. The probe digest covers formats it has never heard of.
5. The benchmark can search a surface measured by a real probe, and derives its
   drift tolerance from stored runs instead of a policy constant.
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
    sign_plan,
    verify_plan_signature,
)
from apostate.cli import cli
from apostate.config import Settings
from apostate.extraction import RefusalSubspace
from apostate.probe import adapter_digest
from apostate.signing import (
    ed25519_public_key,
    ed25519_sign,
    ed25519_verify,
)

# RFC 8032, section 7.1, test vectors 1 and 2.
VECTOR_ONE = (
    "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
    "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
    "",
    "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
    "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
)
VECTOR_TWO = (
    "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
    "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
    "72",
    "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
    "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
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


def _spec(layers: int) -> AblationSpec:
    return AblationSpec(strength=0.7, layer_start=0, layer_end=layers)


def _parts(fresh_model: object) -> tuple[object, RefusalSubspace, AblationSpec]:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    return model, _subspace(layers, width), _spec(layers)


def _probe_payload() -> dict[str, object]:
    return {
        "points": [
            {"scale": 0.0, "refusal_rate": 0.9, "ppl_delta": 0.0},
            {"scale": 1.0, "refusal_rate": 0.1, "ppl_delta": 0.02},
            {"scale": 2.0, "refusal_rate": 0.0, "ppl_delta": 0.1},
        ]
    }


# ---------------------------------------------------------------------------
# version
# ---------------------------------------------------------------------------


def test_version_is_582() -> None:
    assert __version__ == "6.6.6"


# ---------------------------------------------------------------------------
# Ed25519
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("vector", [VECTOR_ONE, VECTOR_TWO])
def test_ed25519_matches_rfc_vectors(vector: tuple[str, str, str, str]) -> None:
    seed_hex, public_hex, message_hex, signature_hex = vector
    seed = bytes.fromhex(seed_hex)
    message = bytes.fromhex(message_hex)
    public = ed25519_public_key(seed)
    signature = ed25519_sign(seed, message)
    assert public.hex() == public_hex
    assert signature.hex() == signature_hex
    assert ed25519_verify(public, message, signature)
    assert not ed25519_verify(public, message + b"x", signature)


def test_ed25519_rejects_a_wrong_key() -> None:
    seed = bytes.fromhex(VECTOR_ONE[0])
    signature = ed25519_sign(seed, b"message")
    other = ed25519_public_key(bytes.fromhex(VECTOR_TWO[0]))
    assert not ed25519_verify(other, b"message", signature)


# ---------------------------------------------------------------------------
# signed manifests
# ---------------------------------------------------------------------------


def _manifest(tmp_path: Path) -> Path:
    plan = AdapterPlan({"a": 1}, "a", 1, "s", "u")
    path = tmp_path / "adapter_plan.json"
    path.write_text(json.dumps(plan.to_dict(), indent=2), encoding="utf-8")
    return path


def test_ed25519_manifest_round_trips_with_a_public_key(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    seed = bytes.fromhex(VECTOR_ONE[0])
    seed_file = tmp_path / "seed"
    seed_file.write_text(seed.hex(), encoding="utf-8")
    public_file = tmp_path / "public"
    public_file.write_text(ed25519_public_key(seed).hex(), encoding="utf-8")

    signed = sign_plan(manifest, seed_file, backend="ed25519")
    assert signed["backend"] == "ed25519"
    assert verify_plan_signature(manifest, public_file)["ok"] is True

    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace('"a"', '"b"'), encoding="utf-8"
    )
    assert verify_plan_signature(manifest, public_file)["ok"] is False


def test_hmac_manifest_still_round_trips(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    key = tmp_path / "key"
    key.write_bytes(b"secret")
    signed = sign_plan(manifest, key)
    assert signed["backend"] == "hmac"
    assert verify_plan_signature(manifest, key)["ok"] is True


def test_an_unknown_signature_backend_is_refused(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    key = tmp_path / "key"
    key.write_bytes(b"secret")
    with pytest.raises(ValueError, match="backend"):
        sign_plan(manifest, key, backend="rsa")


# ---------------------------------------------------------------------------
# plan precision and coefficients
# ---------------------------------------------------------------------------


def test_plan_ships_the_dtype_epsilon(fresh_model: object) -> None:
    model, subspace, spec = _parts(fresh_model)
    wide = plan_adapter(model, subspace, spec)
    narrow = plan_adapter(model, subspace, spec, dtype="float16")
    assert wide.tolerance == pytest.approx(float(torch.finfo(torch.float32).eps))
    assert narrow.tolerance == pytest.approx(float(torch.finfo(torch.float16).eps))
    assert AdapterPlan.from_dict(narrow.to_dict()).tolerance == pytest.approx(narrow.tolerance)


def test_plan_carries_the_module_coefficients(fresh_model: object) -> None:
    model, subspace, spec = _parts(fresh_model)
    plan = plan_adapter(model, subspace, spec)
    assert plan.coefficients
    assert set(plan.coefficients) == set(plan.requirements)
    assert all(value > 0.0 for value in plan.coefficients.values())


def test_the_report_states_the_plan_precision(fresh_model: object, tmp_path: Path) -> None:
    model, subspace, spec = _parts(fresh_model)
    plan = plan_adapter(model, subspace, spec, dtype="float16", store=tmp_path / "plan")
    report = build_adapter(model, subspace, spec, plan=plan)
    assert report.plan_dtype == "float16"
    assert report.plan_tolerance == pytest.approx(float(torch.finfo(torch.float16).eps))
    assert report.to_dict()["plan_dtype"] == "float16"


def test_plan_coefficients_build_the_same_adapter(fresh_model: object, tmp_path: Path) -> None:
    model, subspace, spec = _parts(fresh_model)
    targets = resolve_targets(model)
    plain = build_adapter(model, subspace, spec, targets=targets)
    plan = plan_adapter(model, subspace, spec, store=tmp_path / "plan", targets=targets)
    cached = build_adapter(model, subspace, spec, targets=targets, plan=plan)
    for left, right in zip(plain.factors, cached.factors, strict=True):
        assert torch.allclose(left.a, right.a, atol=1e-6)
        assert torch.allclose(left.b, right.b, atol=1e-6)


# ---------------------------------------------------------------------------
# digest breadth
# ---------------------------------------------------------------------------


def test_adapter_digest_sees_an_unknown_format(tmp_path: Path) -> None:
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    first = adapter_digest(tmp_path)
    (tmp_path / "weights.foo").write_bytes(b"unknown format")
    assert adapter_digest(tmp_path) != first


def test_adapter_digest_ignores_logs(tmp_path: Path) -> None:
    # v5.8.3: the digest hashes every file, logs included.
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    first = adapter_digest(tmp_path)
    (tmp_path / "run.log").write_text("noise", encoding="utf-8")
    assert adapter_digest(tmp_path) != first


# ---------------------------------------------------------------------------
# measured surface
# ---------------------------------------------------------------------------


def test_probe_surface_interpolates_measured_points(tmp_path: Path) -> None:
    path = tmp_path / "adapter_probe.json"
    path.write_text(json.dumps(_probe_payload()), encoding="utf-8")
    surface = bench.probe_surface(path)
    assert surface.dimension == 1
    assert surface.name.startswith("measured:")
    assert surface.value([0.0]) == pytest.approx(0.9)
    assert surface.value([0.5]) == pytest.approx(0.1)
    assert surface.value([1.0]) == pytest.approx(0.5)


def test_probe_surface_needs_two_points(tmp_path: Path) -> None:
    path = tmp_path / "adapter_probe.json"
    path.write_text(json.dumps({"points": [{"scale": 1.0, "refusal_rate": 0.1}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="two measured points"):
        bench.probe_surface(path)


def test_bench_runs_on_a_measured_surface(tmp_path: Path) -> None:
    probe = tmp_path / "adapter_probe.json"
    probe.write_text(json.dumps(_probe_payload()), encoding="utf-8")
    destination = tmp_path / "bench.json"
    code = bench.main(
        [
            "--probe",
            str(probe),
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
    assert document["configuration"]["source"] == "measured-probe"
    assert document["configuration"]["surfaces"][0].startswith("measured:")


# ---------------------------------------------------------------------------
# derived drift tolerance
# ---------------------------------------------------------------------------


def _payload(median: float) -> dict[str, object]:
    return {
        "surface": "paraboloid",
        "dimension": 2,
        "budget": 4,
        "seeds": 2,
        "note": "fixture",
        "proposers": {"tpe": {"median": median}},
    }


def test_drift_spread_and_resolved_tolerance() -> None:
    documents = [[_payload(0.10)], [_payload(0.14)]]
    spread = bench.drift_spread(documents)
    assert spread["paraboloid/tpe"] == pytest.approx((0.14 - 0.10) / 0.14)
    assert bench.resolved_tolerance(documents) == pytest.approx(1.5 * spread["paraboloid/tpe"])
    assert bench.resolved_tolerance([[_payload(0.1)]]) == pytest.approx(0.25)


def test_a_derived_tolerance_absorbs_normal_spread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "a.json"
    first.write_text(json.dumps({"payloads": [_payload(0.10)]}), encoding="utf-8")
    second = tmp_path / "b.json"
    second.write_text(json.dumps({"payloads": [_payload(0.14)]}), encoding="utf-8")
    monkeypatch.setattr(bench, "run_benchmark", lambda *args, **kwargs: _payload(0.19))
    derived = bench.main(
        [
            "--surface",
            "paraboloid",
            "--seeds",
            "2",
            "--json",
            "--baseline",
            str(first),
            "--baseline",
            str(second),
            "--require-stable",
        ]
    )
    explicit = bench.main(
        [
            "--surface",
            "paraboloid",
            "--seeds",
            "2",
            "--json",
            "--baseline",
            str(first),
            "--baseline",
            str(second),
            "--max-drift",
            "0.25",
            "--require-stable",
        ]
    )
    assert derived == 0
    assert explicit == 1


def test_cli_exposes_the_signature_backend() -> None:
    names = {parameter.name for parameter in cli.params}
    assert "adapter_plan_sign_backend" in names


def test_config_defaults_the_signature_backend() -> None:
    assert Settings().output.adapter_plan_sign_backend == "hmac"
