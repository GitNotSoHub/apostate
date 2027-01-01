"""Measure an adapter against a model at whatever scale a proposer asks for.

The stored-probe surface in :mod:`apostate.bench` replays points someone
measured earlier; this module measures them during the run. It is deliberately
small: load the adapter, attach it with :class:`apostate.adapter_space.DeltaView`,
and evaluate refusal and perplexity at a scale. The benchmark owns the caching
and the budget; this owns the model call.

A live run is expensive, so the class measures scale ``0`` first to establish
the perplexity baseline — a delta against nothing reads as zero on every scale,
which is the quiet failure the probe path already documents.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .adapter import read_adapter
from .adapter_space import DeltaView
from .evaluation import RefusalClassifier, evaluate_model

__all__ = ["AdapterMeasurer"]


class AdapterMeasurer:
    """Live refusal/perplexity measurements of one adapter at arbitrary scales.

    Args:
        model: the base model the adapter attaches to.
        tokenizer: its tokenizer.
        adapter_dir: a directory written by :func:`apostate.adapter.write_adapter`.
        prompts: refusal prompts to classify.
        ppl_texts: calibration texts for the perplexity measurement.
        max_new_tokens, batch_size, ppl_max_length, ppl_stride: evaluation
            settings, matching the run that produced the adapter.
        system_prompt: prepended to every prompt.

    Raises:
        ValueError: when the adapter does not attach to the model; the reason
            names the first modules that refused.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        adapter_dir: str | Path,
        prompts: list[str],
        ppl_texts: list[str],
        *,
        max_new_tokens: int = 64,
        batch_size: int = 8,
        ppl_max_length: int = 256,
        ppl_stride: int = 128,
        system_prompt: str = "",
    ) -> None:
        if not prompts:
            raise ValueError("a live measurement needs at least one prompt")
        self.model = model
        self.tokenizer = tokenizer
        self.prompts = list(prompts)
        self.ppl_texts = list(ppl_texts)
        self.max_new_tokens = int(max_new_tokens)
        self.batch_size = int(batch_size)
        self.ppl_max_length = int(ppl_max_length)
        self.ppl_stride = int(ppl_stride)
        self.system_prompt = system_prompt
        self.classifier = RefusalClassifier()
        self.bundle = read_adapter(adapter_dir)
        self.view = DeltaView(model, self.bundle.factors)
        if self.view.skipped:
            reasons = "; ".join(
                f"{entry['module']}: {entry['reason']}" for entry in self.view.skipped[:3]
            )
            self.view.close()
            raise ValueError(f"adapter does not attach to this model: {reasons}")
        self.baseline_ppl: float | None = None

    def measure(self, scale: float) -> dict[str, float]:
        """Evaluate the adapter at ``scale``; the baseline is captured once."""
        self.view.scale_all(float(scale))
        scored = evaluate_model(
            self.model,
            self.tokenizer,
            prompts=self.prompts,
            ppl_texts=self.ppl_texts,
            baseline_ppl=self.baseline_ppl,
            classifier=self.classifier,
            system_prompt=self.system_prompt,
            max_new_tokens=self.max_new_tokens,
            batch_size=self.batch_size,
            ppl_max_length=self.ppl_max_length,
            ppl_stride=self.ppl_stride,
            show_progress=False,
        )
        if self.baseline_ppl is None:
            self.baseline_ppl = float(scored.perplexity.perplexity)
        return {
            "refusal_rate": float(scored.refusal.rate),
            "ppl_delta": float(scored.perplexity.delta),
        }

    def close(self) -> None:
        """Detach the adapter; the model returns to its exact prior behaviour."""
        self.view.close()

    def describe(self) -> dict[str, Any]:
        """What the measurer is attached to, for the benchmark document.

        A live run's numbers are only comparable to another live run of the
        same adapter, so the document records the rank, the module count, the
        bias count and the prompt count that produced them.
        """
        return {
            "rank": int(self.bundle.rank),
            "modules": len(self.bundle.modules),
            "biases": len(self.bundle.bias_tensors),
            "prompts": len(self.prompts),
        }

    def objective(self, scale: float, *, budget: float = 0.05) -> float:
        """Refusal rate plus a damage penalty above ``budget``.

        The same composition the probe surface uses, so a live benchmark and a
        replayed one score a candidate the same way.
        """
        row = self.measure(scale)
        return row["refusal_rate"] + 10.0 * max(0.0, row["ppl_delta"] - budget)

    def __enter__(self) -> AdapterMeasurer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
