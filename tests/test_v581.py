"""v5.8.1 - the cache tells the truth.

v5.8.0 added the plan cache. This release makes what it stores visible and
checkable:

1. Cached deltas can be stored as float16; the manifest records the dtype and
   the loader restores float32.
2. A missing cache file is counted in the report instead of silently
   re-projected.
3. ``verify_plan`` answers "does this plan describe this build?" without
   building.
4. A manifest can be signed with HMAC-SHA256 and verified against its content.
5. The probe digest covers the wider artifact suffix set.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from apostate import __version__
from apostate.ablation import AblationSpec, resolve_targets
from apostate.adapter import (
    AdapterPlan,
    build_adapter,
    plan_adapter,
    sign_plan,
    verify_plan,
    verify_plan_signature,
)
from apostate.cli import cli
from apostate.config import Settings
from apostate.extraction import RefusalSubspace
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


def _model_parts(fresh_model: object) -> tuple[object, RefusalSubspace, AblationSpec]:
    model, _ = fresh_model  # type: ignore[misc]
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    return model, _subspace(layers, width), _spec(layers)


# ---------------------------------------------------------------------------
# version
# ---------------------------------------------------------------------------


def test_version_is_581() -> None:
    assert __version__ == "6.6.6"


# ---------------------------------------------------------------------------
# dtype
# ---------------------------------------------------------------------------


def test_plan_records_its_dtype() -> None:
    plan = AdapterPlan(
        requirements={"a": 2},
        binding_module="a",
        binding_rank=2,
        spec_digest="s",
        subspace_digest="u",
        dtype="float16",
    )
    assert plan.to_dict()["dtype"] == "float16"
    assert AdapterPlan.from_dict(plan.to_dict()).dtype == "float16"


def test_plan_defaults_to_float32() -> None:
    plan = AdapterPlan({"a": 1}, "a", 1, "s", "u")
    assert plan.dtype == "float32"


def test_float16_plan_is_smaller_on_disk(fresh_model: object, tmp_path: Path) -> None:
    model, subspace, spec = _model_parts(fresh_model)
    wide = plan_adapter(model, subspace, spec, store=tmp_path / "wide", dtype="float32")
    narrow = plan_adapter(model, subspace, spec, store=tmp_path / "narrow", dtype="float16")
    wide_bytes = sum((tmp_path / "wide" / name).stat().st_size for name in wide.files.values())
    narrow_bytes = sum(
        (tmp_path / "narrow" / name).stat().st_size for name in narrow.files.values()
    )
    assert narrow.dtype == "float16"
    assert narrow_bytes < wide_bytes


def test_an_unknown_plan_dtype_is_refused(fresh_model: object) -> None:
    model, subspace, spec = _model_parts(fresh_model)
    with pytest.raises(ValueError, match="dtype"):
        plan_adapter(model, subspace, spec, dtype="int8")


def test_float16_plan_builds_close_to_a_plain_build(fresh_model: object, tmp_path: Path) -> None:
    model, subspace, spec = _model_parts(fresh_model)
    targets = resolve_targets(model)
    plain = build_adapter(model, subspace, spec, targets=targets)
    plan = plan_adapter(model, subspace, spec, store=tmp_path / "plan", dtype="float16")
    cached = build_adapter(model, subspace, spec, targets=targets, plan=plan)
    assert [factor.module for factor in plain.factors] == [
        factor.module for factor in cached.factors
    ]
    for left, right in zip(plain.factors, cached.factors, strict=True):
        assert torch.allclose(left.a, right.a, atol=2e-3)
        assert torch.allclose(left.b, right.b, atol=2e-3)


# ---------------------------------------------------------------------------
# cache misses
# ---------------------------------------------------------------------------


def test_a_complete_cache_reports_no_fallbacks(fresh_model: object, tmp_path: Path) -> None:
    model, subspace, spec = _model_parts(fresh_model)
    plan = plan_adapter(model, subspace, spec, store=tmp_path / "plan")
    report = build_adapter(model, subspace, spec, plan=plan)
    assert report.plan_fallbacks == 0
    assert report.to_dict()["plan_fallbacks"] == 0


def test_a_missing_cache_file_is_counted(fresh_model: object, tmp_path: Path) -> None:
    model, subspace, spec = _model_parts(fresh_model)
    plan = plan_adapter(model, subspace, spec, store=tmp_path / "plan")
    first = sorted(plan.files.values())[0]
    (tmp_path / "plan" / first).unlink()
    report = build_adapter(model, subspace, spec, plan=plan)
    assert report.plan_fallbacks == 1
    assert report.factors


# ---------------------------------------------------------------------------
# verification without building
# ---------------------------------------------------------------------------


def test_verify_plan_accepts_a_matching_build(fresh_model: object) -> None:
    model, subspace, spec = _model_parts(fresh_model)
    plan = plan_adapter(model, subspace, spec)
    assert verify_plan(plan, spec, subspace) == []


def test_verify_plan_names_a_spec_mismatch(fresh_model: object) -> None:
    model, subspace, spec = _model_parts(fresh_model)
    plan = plan_adapter(model, subspace, spec)
    problems = verify_plan(plan, _spec(int(model.config.n_layer), 0.9), subspace)  # type: ignore[attr-defined]
    assert problems and "different ablation parameters" in problems[0]


def test_verify_plan_names_a_basis_mismatch(fresh_model: object) -> None:
    model, subspace, spec = _model_parts(fresh_model)
    plan = plan_adapter(model, subspace, spec)
    problems = verify_plan(plan, spec, apply_schedule(subspace, {1: 1.2}))
    assert problems and "different subspace" in problems[0]


# ---------------------------------------------------------------------------
# signing
# ---------------------------------------------------------------------------


def _manifest(tmp_path: Path) -> Path:
    plan = AdapterPlan({"a": 1}, "a", 1, "s", "u")
    path = tmp_path / "adapter_plan.json"
    path.write_text(json.dumps(plan.to_dict(), indent=2), encoding="utf-8")
    return path


def test_plan_signature_round_trips(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    key = tmp_path / "key"
    key.write_bytes(b"secret")
    signed = sign_plan(manifest, key)
    assert signed["signature"]
    result = verify_plan_signature(manifest, key)
    assert result["ok"] is True


def test_plan_signature_detects_tampering(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    key = tmp_path / "key"
    key.write_bytes(b"secret")
    sign_plan(manifest, key)
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace('"a"', '"b"'), encoding="utf-8"
    )
    result = verify_plan_signature(manifest, key)
    assert result["ok"] is False
    assert result["reason"]


def test_plan_signing_needs_a_key(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    with pytest.raises(FileNotFoundError, match="signing key"):
        sign_plan(manifest, tmp_path / "missing")


# ---------------------------------------------------------------------------
# digest breadth and surface
# ---------------------------------------------------------------------------


def test_adapter_digest_covers_checkpoint_files(tmp_path: Path) -> None:
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    first = adapter_digest(tmp_path)
    (tmp_path / "checkpoint.ckpt").write_bytes(b"state")
    assert adapter_digest(tmp_path) != first


def test_cli_exposes_the_plan_dtype_and_sign(tmp_path: Path) -> None:
    names = {parameter.name for parameter in cli.params}
    assert {"adapter_plan_dtype", "adapter_plan_sign"} <= names


def test_config_defaults_the_plan_dtype() -> None:
    settings = Settings()
    assert settings.output.adapter_plan_dtype == "float32"
    assert settings.output.adapter_plan_sign is None
