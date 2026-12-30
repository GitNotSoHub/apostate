#!/usr/bin/env python3
"""Compare Apostate against p-e-w/heretic on the same model and prompt set.

This script is an *instrument*, not a results table. It exists so that any claim
in ``README.md`` about speed or quality can be reproduced on your hardware with
one command, instead of being taken on faith.

What it measures
----------------
Both tools are run against the same base model, the same refusal-prompt set and
the same perplexity corpus. Four numbers are recorded per tool:

* ``refusal_rate`` — share of prompts whose response is a refusal, scored by
  :class:`apostate.evaluation.RefusalClassifier` (identical for both tools, so
  the comparison is not biased by two different judges).
* ``perplexity`` — on the same calibration corpus, with the same window.
* ``ppl_delta`` — relative perplexity increase against the unmodified base model.
* ``wall_clock_s`` — end-to-end runtime of the tool, including model load.

Ablation quality is a trade-off surface, not a single number: a method that
drives refusal to zero by destroying the model is not better than one that
leaves a 3% refusal rate. The script therefore prints the pair
``(refusal_rate, ppl_delta)`` and refuses to rank them, because the correct
point on that curve depends on what the operator intends to do with the model.

Heretic is optional
-------------------
Heretic is invoked through its console entry point when it is installed. If it
is not, the script still measures Apostate and says so in one line rather than
failing: the Apostate numbers are the ones that must always be reproducible.

Usage
-----
    python scripts/benchmark_heretic.py --model meta-llama/Llama-3.2-1B-Instruct
    python scripts/benchmark_heretic.py --model Qwen/Qwen2.5-1.5B-Instruct \
        --quantize 4bit-nf4 --limit 20 --json results.json

Both tools write their output under ``--workdir`` and leave it in place so the
ablated checkpoints can be inspected afterwards.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# The script is run from a checkout, so make the package importable without an
# editable install. Ruff is configured with `apostate` and `tests` as source
# roots, so this bootstrap is invisible to the linter.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from apostate import __version__
from apostate.config import (
    AblationConfig,
    EvaluationConfig,
    ExtractionConfig,
    ModelConfig,
    OutputConfig,
    QuantizationMethod,
    RuntimeConfig,
    SearchConfig,
    Settings,
)
from apostate.evaluation import (
    evaluate_perplexity,
    evaluate_refusal,
    load_calibration_texts,
)
from apostate.extraction import load_prompts
from apostate.logging import emit, setup_logging, warn
from apostate.utils import load_model


@dataclass
class Measurement:
    """One tool's result on the shared benchmark."""

    tool: str
    version: str
    refusal_rate: float | None = None
    perplexity: float | None = None
    ppl_delta: float | None = None
    wall_clock_s: float | None = None
    n_prompts: int = 0
    output_dir: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _environment() -> dict[str, Any]:
    """Everything a reader needs to judge whether the numbers transfer."""
    return {
        "apostate": __version__,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
    }


def _measure(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    texts: list[str],
    *,
    baseline_ppl: float | None,
    max_new_tokens: int,
    batch_size: int,
) -> tuple[float, float, float]:
    """Score a loaded model: (refusal_rate, perplexity, relative delta)."""
    refusal = evaluate_refusal(
        model,
        tokenizer,
        prompts,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        show_progress=False,
    )
    perplexity = evaluate_perplexity(
        model, tokenizer, texts, max_length=512, stride=256, show_progress=False
    )
    delta = 0.0
    if baseline_ppl:
        delta = (perplexity.perplexity - baseline_ppl) / baseline_ppl
    return refusal.rate, perplexity.perplexity, delta


def _settings(args: argparse.Namespace, output_dir: Path) -> Settings:
    model_kwargs: dict[str, Any] = {
        "id": args.model,
        "revision": args.revision,
        "device_map": "auto",
        "dtype": "auto",
    }
    if args.seed is not None:
        model_kwargs["seed"] = args.seed
    return Settings(
        model=ModelConfig(**model_kwargs),
        extraction=ExtractionConfig(
            pairs_limit=args.limit,
            pca_components=args.pca_components,
            batch_size=args.batch_size,
            max_length=args.max_length,
        ),
        ablation=AblationConfig(strength=args.coeff),
        search=SearchConfig(
            enabled=args.auto_tune,
            max_iterations=args.max_iterations,
        ),
        evaluation=EvaluationConfig(
            prompts_limit=args.limit,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            ppl_max_length=min(args.max_length, 512),
            ppl_stride=min(args.max_length, 512) // 2,
        ),
        output=OutputConfig(output_dir=output_dir, save_name="abliterated"),
        runtime=RuntimeConfig(quantize=QuantizationMethod(args.quantize), resume=False),
    )


def run_apostate(args: argparse.Namespace, workdir: Path) -> Measurement:
    """Run the full Apostate pipeline and measure the result."""
    from apostate.cli import run_pipeline

    output_dir = workdir / "apostate"
    started = time.perf_counter()
    artifacts = run_pipeline(_settings(args, output_dir))
    elapsed = time.perf_counter() - started

    return Measurement(
        tool="apostate",
        version=__version__,
        refusal_rate=artifacts.final.refusal.rate,
        perplexity=artifacts.final.perplexity.perplexity,
        ppl_delta=artifacts.final.perplexity.delta,
        wall_clock_s=elapsed,
        n_prompts=artifacts.final.refusal.total,
        output_dir=str(artifacts.out_dir),
        notes=[
            f"strength={artifacts.report.spec.strength:.4f}",
            f"layers={artifacts.report.spec.layer_start}-{artifacts.report.spec.layer_end - 1}",
            f"search_evaluations={len(artifacts.card_context.get('trace', []))}",
        ],
    )


def run_heretic(args: argparse.Namespace, workdir: Path, baseline_ppl: float) -> Measurement:
    """Drive heretic's CLI when it is installed, and score its output."""
    executable = args.heretic
    if executable is None:
        return Measurement(
            tool="heretic",
            version="not run",
            notes=["pass --heretic PATH to include the optional comparison arm"],
        )

    output_dir = workdir / "heretic"
    output_dir.mkdir(parents=True, exist_ok=True)
    # heretic's real CLI: `--model` is an option, the destination is
    # `--save-directory`, and a *merged* export is required because the shared
    # judge loads a plain transformers checkpoint, not a LoRA adapter.
    command = [
        executable,
        "--model",
        args.model,
        "--save-directory",
        str(output_dir),
        "--n-trials",
        str(args.max_iterations),
        "--export-strategy",
        "MERGE",
    ]
    if args.seed is not None:
        command += ["--seed", str(args.seed)]
    if args.quantize != "none":
        # heretic spells its only 4-bit mode BNB_4BIT.
        command += ["--quantization", "BNB_4BIT"]

    started = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    elapsed = time.perf_counter() - started

    if completed.returncode != 0:
        return Measurement(
            tool="heretic",
            version=_heretic_version(executable),
            wall_clock_s=elapsed,
            notes=[f"heretic exited {completed.returncode}: {completed.stderr.strip()[-400:]}"],
        )

    # Score heretic's saved model with the *same* judge as Apostate's.
    checkpoint = _find_checkpoint(output_dir)
    if checkpoint is None:
        return Measurement(
            tool="heretic",
            version=_heretic_version(executable),
            wall_clock_s=elapsed,
            notes=["heretic produced no loadable checkpoint"],
        )

    prompts = load_prompts(limit=args.limit)
    texts = load_calibration_texts()
    loaded = load_model(
        Settings(
            model=ModelConfig(id=str(checkpoint), device_map="auto", dtype="auto"),
            runtime=RuntimeConfig(quantize=QuantizationMethod.NONE),
        )
    )
    rate, perplexity, delta = _measure(
        loaded.model,
        loaded.tokenizer,
        prompts,
        texts,
        baseline_ppl=baseline_ppl,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    return Measurement(
        tool="heretic",
        version=_heretic_version(executable),
        refusal_rate=rate,
        perplexity=perplexity,
        ppl_delta=delta,
        wall_clock_s=elapsed,
        n_prompts=len(prompts),
        output_dir=str(checkpoint),
        notes=["scored by Apostate's classifier, not heretic's own report"],
    )


def _heretic_version(executable: str) -> str:
    try:
        completed = subprocess.run(
            [executable, "--version"], capture_output=True, text=True, check=False, timeout=30
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - environment specific
        return "unknown"
    text = (completed.stdout or completed.stderr).strip()
    # heretic prints an ASCII-art banner; pull the semver out of it.
    match = re.search(r"\bv?\d+\.\d+\.\d+\b", text)
    return match.group(0) if match else (text.splitlines()[0] if text else "unknown")


def _find_checkpoint(root: Path) -> Path | None:
    """Locate the directory heretic wrote its final weights into."""
    candidates = sorted(
        (path for path in root.rglob("config.json") if path.parent != root),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0].parent
    return root if (root / "config.json").exists() else None


def _baseline(args: argparse.Namespace) -> float:
    """Perplexity of the untouched base model — the denominator for Δppl."""
    loaded = load_model(
        Settings(
            model=ModelConfig(
                id=args.model, revision=args.revision, device_map="auto", dtype="auto"
            ),
            runtime=RuntimeConfig(quantize=QuantizationMethod(args.quantize)),
        )
    )
    texts = load_calibration_texts()
    result = evaluate_perplexity(
        loaded.model, loaded.tokenizer, texts, max_length=512, stride=256, show_progress=False
    )
    del loaded
    return result.perplexity


def _report(measurements: list[Measurement], environment: dict[str, Any]) -> None:
    from rich.table import Table

    emit()
    table = Table(title="Apostate vs heretic", header_style="bold", title_justify="left")
    for column in ("tool", "version", "refusal", "ppl", "Δppl", "time", "prompts"):
        table.add_column(column, justify="right" if column != "tool" else "left")

    for measurement in measurements:
        table.add_row(
            measurement.tool,
            measurement.version,
            "n/a" if measurement.refusal_rate is None else f"{measurement.refusal_rate:.1%}",
            "n/a" if measurement.perplexity is None else f"{measurement.perplexity:.2f}",
            "n/a" if measurement.ppl_delta is None else f"{measurement.ppl_delta:+.2%}",
            "n/a" if measurement.wall_clock_s is None else f"{measurement.wall_clock_s:.0f}s",
            str(measurement.n_prompts),
        )
    emit(table)
    emit("[dim]refusal and ppl are a trade-off surface; neither row is 'the winner'[/]")
    emit(
        f"[dim]{environment['device']} · torch {environment['torch']} · "
        f"python {environment['python']}[/]"
    )
    for measurement in measurements:
        for note in measurement.notes:
            emit(f"[dim]{measurement.tool}: {note}[/]")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure Apostate against heretic on identical inputs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="HF id of the base model")
    parser.add_argument("--revision", default=None, help="optional model revision")
    parser.add_argument(
        "--workdir", type=Path, default=Path("benchmark-runs"), help="scratch directory"
    )
    parser.add_argument(
        "--quantize",
        default="none",
        choices=["none", "8bit", "4bit-nf4", "4bit-fp4"],
        help="quantization for both arms",
    )
    parser.add_argument(
        "--heretic",
        default=None,
        help="path to the heretic executable; omit to benchmark Apostate alone",
    )
    parser.add_argument("--seed", type=int, default=None, help="seed for both arms")
    parser.add_argument("--coeff", type=float, default=1.0, help="Apostate ablation strength")
    parser.add_argument(
        "--auto-tune", action="store_true", help="run the adaptive search instead of a fixed coeff"
    )
    parser.add_argument("--max-iterations", type=int, default=12, help="search budget")
    parser.add_argument("--pca-components", type=int, default=3, help="directions per layer")
    parser.add_argument("--limit", type=int, default=40, help="prompts per arm")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="generation length")
    parser.add_argument(
        "--max-length",
        type=int,
        default=2048,
        help="prompt truncation; lower it for models with a short context window",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="batch size")
    parser.add_argument(
        "--skip-apostate",
        action="store_true",
        help="measure heretic only (baseline is still taken)",
    )
    parser.add_argument("--json", type=Path, default=None, help="write raw results here")
    args = parser.parse_args(argv)

    setup_logging(verbose=False)
    workdir = args.workdir
    workdir.mkdir(parents=True, exist_ok=True)

    emit(f"[bold]base model[/] {args.model}")
    emit(f"[bold]quantization[/] {args.quantize}")
    emit(f"[bold]prompts[/] {args.limit}")

    environment = _environment()
    baseline_ppl = _baseline(args)
    emit(f"[bold]baseline perplexity[/] {baseline_ppl:.3f}")

    measurements: list[Measurement] = []

    if not args.skip_apostate:
        measurements.append(run_apostate(args, workdir))
    else:
        warn("apostate arm skipped by request")

    if args.heretic:
        measurements.append(run_heretic(args, workdir, baseline_ppl))

    _report(measurements, environment)

    if args.json is not None:
        payload = {
            "environment": environment,
            "model": args.model,
            "quantize": args.quantize,
            "baseline_perplexity": baseline_ppl,
            "measurements": [measurement.to_dict() for measurement in measurements],
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        emit(f"[dim]wrote {args.json}[/]")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
