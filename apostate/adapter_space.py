"""Evaluate an ablation through adapter hooks instead of rewriting weights.

The projection is linear in its coefficient: for a fixed subspace, the edit at
strength ``c`` is exactly ``c`` times the edit at strength 1. That is the
property Heretic exploits by evaluating trials through the LoRA adapter it
would ship; this module gives Apostate the same property without PEFT.

:func:`build_reference` factors the unit-strength projection once.
:class:`DeltaView` registers one forward hook per module that adds
``scale * (x Aᵀ) Bᵀ`` (plus the bias delta) to the output. A trial becomes a
dictionary of scales, rollback is dropping the hooks, and the base weights are
never touched — so there is no snapshot copy and no restore between trials.

When ``norm_preserve`` is on the edit stops being linear in the coefficient,
and quantized targets do not accept a float delta the same way the in-place
quantizer does. Callers must fall back to the in-place engine in those cases;
the CLI checks both before building a view.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import torch

from .ablation import AblationSpec, coefficient_for, layer_energy, strength_profile
from .adapter import LoraFactor, build_adapter
from .logging import get_logger
from .surgery import row_norm_gain_from_projection
from .utils import num_layers_of

__all__ = [
    "DeltaView",
    "ProbePoint",
    "ReferenceAdapter",
    "RowNormProfile",
    "attachable",
    "build_reference",
    "probe_adapter",
]

logger = get_logger(__name__)


def attachable(weight: Any) -> tuple[bool, str]:
    """Whether a low-rank delta can be added to this weight, and why not.

    One predicate, read by both :class:`DeltaView` and the CLI's fallback
    decision, so the search cannot think a module is attachable while the view
    silently drops it. The check is wider than bitsandbytes: a forward hook that
    adds a float delta to an integer buffer produces a garbage tensor rather
    than an error, so every non-float weight is refused.

    Args:
        weight: the module's ``weight`` attribute, of any type.

    Returns:
        ``(True, "")`` when a delta applies, else ``(False, reason)``.
    """
    from .quantization import is_quantized_weight

    if not isinstance(weight, torch.Tensor):
        return False, "module has no weight tensor"
    if is_quantized_weight(weight):
        return False, "quantized weight"
    if not weight.is_floating_point():
        return False, f"non-float weight ({weight.dtype})"
    return True, ""


@dataclass(frozen=True)
class RowNormProfile:
    """Closed-form row-norm arithmetic for one module.

    Norm preservation is not linear in the coefficient, so it cannot be a
    multiplier on a fixed delta. It stays exact in a hook because the projected
    row norm is a quadratic in the trial coefficient:

    ``||W - λA||² = ||W||² - 2λ(W·A) + λ²||A||²``.

    Three per-row vectors are enough to reconstruct the in-place gain at any λ
    without rewriting the weight.
    """

    before_sq: torch.Tensor
    dot: torch.Tensor
    projected_sq: torch.Tensor
    max_gain: float = 1.5

    def gain(self, scale: float) -> torch.Tensor:
        """Per-row scale the in-place path would apply at this coefficient."""
        return row_norm_gain_from_projection(
            self.before_sq,
            self.dot,
            self.projected_sq,
            scale,
            self.max_gain,
        )


@dataclass(frozen=True)
class ReferenceAdapter:
    """Unit-strength factors plus the arithmetic that rescales them.

    ``factors`` describe the projection at coefficient 1.0: strength 1, flat
    kernel, no taper, full layer range, unit component scales. A trial's
    coefficient is therefore a pure multiplier, and :meth:`coefficients`
    returns exactly the scalar the in-place engine would have passed to
    ``SurgeryPolicy(strength=...)``.

    ``norm`` is present only for a norm-preserving run: it carries the row
    statistics the hook needs to reproduce the rescale that is not linear in
    the coefficient. ``energy`` is the per-layer refusal mass an ``energy``
    kernel shapes the profile with; it is stored so a trial spec can be scored
    without a second pass over the subspace.
    """

    factors: list[LoraFactor]
    n_layers: int
    norm: dict[str, RowNormProfile] | None = None
    energy: list[float] | None = None

    def coefficients(self, spec: AblationSpec) -> dict[str, float]:
        """Module → coefficient for one trial spec, from the shared policy."""
        profile = strength_profile(self.n_layers, spec, energy=self.energy)
        return {
            factor.module: coefficient_for(spec, profile, factor.layer, factor.component)
            for factor in self.factors
        }


def _row_norm_profiles(
    model: Any,
    factors: Sequence[LoraFactor],
    *,
    max_gain: float,
) -> dict[str, RowNormProfile]:
    """Measure the three row statistics each factor needs for norm preservation.

    The factors describe ``A`` at unit strength exactly (the projection has rank
    at most the subspace width, which is the reference rank), so reconstructing
    ``A = b @ a`` gives the same matrix the in-place path would have truncated
    to. The original weight is read in ``(out, in)`` orientation; a Conv1D target
    is transposed once here, matching :func:`apostate.surgery.preserve_row_norms`.
    """
    modules = dict(model.named_modules())
    profiles: dict[str, RowNormProfile] = {}
    for factor in factors:
        module = modules.get(factor.module)
        weight = getattr(module, "weight", None)
        if module is None or not isinstance(weight, torch.Tensor):
            continue
        base = weight.detach().to(device="cpu", dtype=torch.float32)
        if factor.transposed:
            base = base.transpose(0, 1)
        a = factor.a.detach().to(device="cpu", dtype=torch.float32)
        b = factor.b.detach().to(device="cpu", dtype=torch.float32)
        delta = b @ a
        if base.shape != delta.shape:
            logger.debug("norm profile skipped %s: shape mismatch", factor.module)
            continue
        profiles[factor.module] = RowNormProfile(
            before_sq=(base * base).sum(dim=1),
            dot=(base * delta).sum(dim=1),
            projected_sq=(delta * delta).sum(dim=1),
            max_gain=float(max_gain),
        )
    return profiles


def build_reference(
    model: Any,
    subspace: Any,
    spec: AblationSpec,
    *,
    targets: Sequence[Any] | None = None,
    include_bias: bool = True,
) -> ReferenceAdapter:
    """Factor the unit-strength projection that every trial rescales.

    The direction mode, factorization rank and bias policy are taken from
    ``spec`` — those change the edit's *shape*, not its scale. Strength, layer
    range, taper, kernel and component multipliers are normalised away, because
    the trial supplies them through :meth:`ReferenceAdapter.coefficients`.

    When ``spec.norm_preserve`` is on, the reference also carries the row
    statistics a hook needs to reproduce the rescale. The factors themselves are
    still built without it: norm preservation is not linear, so folding it into
    the factors would make the trial scale wrong. The gain is applied on the
    output instead, which is the same arithmetic in a different order.
    """
    n_layers = num_layers_of(model.config)
    reference_spec = replace(
        spec,
        strength=1.0,
        layer_start=0,
        layer_end=n_layers,
        taper=0,
        kernel="flat",
        attn_scale=1.0,
        mlp_scale=1.0,
        norm_preserve=False,
        project_bias=include_bias,
    )
    report = build_adapter(
        model,
        subspace,
        reference_spec,
        targets=list(targets) if targets is not None else None,
        rank=0,
        include_bias=include_bias,
    )
    norm = (
        _row_norm_profiles(model, report.factors, max_gain=spec.norm_max_gain)
        if spec.norm_preserve
        else None
    )
    factors = list(report.factors)
    if norm is not None:
        # A factor with no row profile would silently receive the linear edit
        # while every other module receives the norm-preserving one. Drop it and
        # say so; the in-place fallback is still available to the caller.
        missing = [factor.module for factor in factors if factor.module not in norm]
        if missing:
            logger.warning(
                "norm preservation skipped %d factor(s) with no row profile", len(missing)
            )
            factors = [factor for factor in factors if factor.module in norm]
    return ReferenceAdapter(
        factors=factors,
        n_layers=n_layers,
        norm=norm,
        energy=layer_energy(subspace, n_layers),
    )


class DeltaView:
    """Low-rank deltas attached to a live model as forward hooks.

    Args:
        model: the model whose outputs are evaluated. Weights are not modified.
        factors: the unit-scale factors to attach.
        include_bias: apply each factor's bias delta when one exists.

    Attributes:
        skipped: modules that could not be attached, with the reason.
        unhandled: modules whose forward returned something other than a
            single tensor; their delta was not applied.
    """

    def __init__(
        self,
        model: Any,
        factors: Sequence[LoraFactor],
        *,
        include_bias: bool = True,
        norm: dict[str, RowNormProfile] | None = None,
    ) -> None:
        self.model = model
        self.skipped: list[dict[str, str]] = []
        self.unhandled: set[str] = set()
        self._handles: list[Any] = []
        self._scales: dict[str, float] = {}
        self._norm = dict(norm or {})
        self._raw: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}
        self._converted: dict[
            tuple[str, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
        ] = {}
        modules = dict(model.named_modules())
        for factor in factors:
            module = modules.get(factor.module)
            weight = getattr(module, "weight", None)
            if module is None or not isinstance(weight, torch.Tensor):
                self.skipped.append({"module": factor.module, "reason": "module not found"})
                continue
            ok, reason = attachable(weight)
            if not ok:
                self.skipped.append({"module": factor.module, "reason": reason})
                continue
            bias = factor.bias if include_bias else None
            self._raw[factor.module] = (
                factor.a.detach().to("cpu"),
                factor.b.detach().to("cpu"),
                bias.detach().to("cpu") if isinstance(bias, torch.Tensor) else None,
            )
            self._scales[factor.module] = 1.0
            self._handles.append(module.register_forward_hook(self._make_hook(factor.module)))
        logger.debug(
            "delta view attached: %d modules, %d skipped",
            len(self._handles),
            len(self.skipped),
        )

    @property
    def modules(self) -> list[str]:
        return sorted(self._raw)

    @property
    def attached(self) -> bool:
        return bool(self._handles)

    def __enter__(self) -> DeltaView:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Remove every hook; the model returns to its exact prior behaviour."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._converted.clear()
        self._scales.clear()

    def set_scales(self, scales: dict[str, float]) -> None:
        """Set one coefficient per attached module; unmapped modules go to zero.

        Zero is the correct default, not the previous trial's value: a module
        outside the new layer range must not keep the old coefficient.
        """
        for name in self._raw:
            self._scales[name] = float(scales.get(name, 0.0))

    def scale_all(self, value: float) -> None:
        """Set the same multiplier on every attached module."""
        for name in self._raw:
            self._scales[name] = float(value)

    def _tensors(
        self, name: str, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        key = (name, dtype)
        cached = self._converted.get(key)
        if cached is None:
            a, b, bias = self._raw[name]
            cached = (
                a.to(dtype),
                b.to(dtype),
                bias.to(dtype) if bias is not None else None,
            )
            self._converted[key] = cached
        return cached

    def _make_hook(self, name: str) -> Callable[..., Any]:
        def hook(module: Any, inputs: Any, output: Any) -> Any:
            if not isinstance(output, torch.Tensor):
                self.unhandled.add(name)
                return output
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                self.unhandled.add(name)
                return output
            scale = self._scales.get(name, 0.0)
            if scale == 0.0:
                return output
            a, b, bias = self._tensors(name, output.dtype)
            # Linear reads x Wᵀ, Conv1D reads x W with W stored (in, out); the
            # delta is always kept (out, in), so both see x Δᵀ.
            projected = torch.matmul(inputs[0].to(output.dtype), a.transpose(0, 1))
            delta = torch.matmul(projected, b.transpose(0, 1)) * scale
            profile = self._norm.get(name)
            if profile is not None:
                # In-place norm preservation scales the edited rows and leaves
                # the bias at its projected value. Reproduce that order: remove
                # the base bias, subtract the weight delta, rescale rows, then
                # put the (projected) bias back.
                base_bias = getattr(module, "bias", None)
                base = (
                    base_bias.to(device=output.device, dtype=output.dtype)
                    if isinstance(base_bias, torch.Tensor)
                    else None
                )
                edited = output + delta
                if base is not None:
                    edited = edited - base
                gain = profile.gain(scale).to(device=output.device, dtype=output.dtype)
                edited = edited * gain
                if base is not None:
                    edited = edited + base
                if bias is not None:
                    edited = edited + bias * scale
                return edited
            if bias is not None:
                delta = delta + bias * scale
            return output + delta

        return hook


@dataclass
class ProbePoint:
    """One measured scale during an adapter probe."""

    scale: float
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"scale": self.scale, "metrics": dict(self.metrics)}


def probe_adapter(
    model: Any,
    factors: Sequence[LoraFactor],
    scales: Sequence[float],
    evaluate: Callable[[Any], Any],
    *,
    include_bias: bool = True,
) -> list[ProbePoint]:
    """Measure an adapter at several strengths without touching the weights.

    ``evaluate`` receives the model and returns either a mapping of metrics or
    a single number (stored as ``score``). The probe is read-only: the weights
    are identical before and after, so the same model can be probed and then
    used for the real run.

    Returns:
        One :class:`ProbePoint` per scale, in the order given.
    """
    view = DeltaView(model, factors, include_bias=include_bias)
    points: list[ProbePoint] = []
    try:
        for scale in scales:
            view.scale_all(float(scale))
            measured = evaluate(model)
            if isinstance(measured, dict):
                metrics = {
                    str(key): float(value)
                    for key, value in measured.items()
                    if isinstance(value, (int, float))
                }
            else:
                metrics = {"score": float(measured)}
            points.append(ProbePoint(scale=float(scale), metrics=metrics))
    finally:
        view.close()
    return points
