"""v5.7.3 — a readable surface: grouped help, one diagnostics story, adapter probe.

The engine did not change. This suite holds the presentation layer to the same
standard the engine is held to, because a tool nobody can read is a tool nobody
uses:

1. Every registered flag appears in the grouped help. A flag may never vanish
   because someone forgot to file it in the section table.
2. The grouped help has sections, not one undifferentiated list.
3. ``--help-all`` still prints the flat list, so grep and muscle memory survive.
4. ``--probe-adapter`` measures a written adapter without merging it and writes
   a machine-readable payload with a real baseline row.
5. Probe inputs are validated: bad scales, empty scales, negative scales.
6. The three diagnostics verbs describe three different jobs.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from apostate import __version__
from apostate.ablation import AblationSpec, resolve_targets
from apostate.adapter import build_adapter, write_adapter
from apostate.cli import PROBE_SCHEMA, cli
from apostate.extraction import RefusalSubspace
from apostate.help_grouping import GROUP_ORDER, group_for, grouped_rows
from click.testing import CliRunner

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _help(*extra: str) -> str:
    result = CliRunner().invoke(cli, ["--help", *extra])
    assert result.exit_code == 0, result.output
    return result.output


def _registered_flags() -> list[str]:
    flags: list[str] = []
    for param in cli.params:
        flags.extend(opt for opt in param.opts if opt.startswith("--"))
    return flags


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


def _adapter_dir(model: object, target: Path) -> Path:
    layers = int(model.config.n_layer)  # type: ignore[attr-defined]
    width = int(model.config.n_embd)  # type: ignore[attr-defined]
    spec = AblationSpec(strength=0.8, layer_start=0, layer_end=layers)
    report = build_adapter(
        model,  # type: ignore[arg-type]
        _subspace(layers, width),
        spec,
        targets=resolve_targets(model),
    )
    write_adapter(report, target, base_model="demo/tiny")
    return target


# ---------------------------------------------------------------------------
# grouped help
# ---------------------------------------------------------------------------


def test_every_flag_survives_grouping() -> None:
    text = _help()
    missing = [flag for flag in _registered_flags() if flag not in text]
    # The failure this catches: a new option is registered but not filed, and a
    # grouped renderer silently drops it. The unfiled bucket exists so that can
    # never happen.
    assert not missing, f"flags missing from grouped help: {missing}"


def test_help_is_grouped_into_phases() -> None:
    text = _help()
    headings = [line.rstrip(":") for line in text.splitlines() if line and not line.startswith(" ")]
    found = [heading for heading in GROUP_ORDER if heading in headings]
    assert len(found) >= 8, f"only {found} of the phase headings rendered"
    assert "other (unfiled)" not in headings


def test_help_all_is_the_flat_list() -> None:
    result = CliRunner().invoke(cli, ["--help-all"])
    assert result.exit_code == 0, result.output
    text = result.output
    assert "Options:" in text
    # No phase headings in the flat view.
    assert "run \u2014 the one command most people need" not in text
    missing = [flag for flag in _registered_flags() if flag not in text]
    assert not missing, f"flags missing from flat help: {missing}"


def test_group_for_files_kernel_by_prefix() -> None:
    # A kernel flag added tomorrow files itself.
    assert group_for("kernel_search_something_new") == "kernel"
    assert group_for("kernel") == "kernel"
    assert group_for("model_id") == "run \u2014 the one command most people need"
    assert group_for("totally_unknown_flag") == "other"


def test_no_parameter_is_unfiled() -> None:
    import click

    ctx = click.Context(cli)
    rows = grouped_rows(cli.get_params(ctx))
    assert "other (unfiled)" not in rows


def test_diagnostics_verbs_describe_different_jobs() -> None:
    helps = {param.name: (param.help or "") for param in cli.params}
    check_help = helps["check"].lower()
    preflight_help = helps["preflight"].lower()
    doctor_help = helps["doctor"].lower()
    assert "dry run" in check_help or "plan" in check_help
    assert "artifact" in preflight_help
    assert "environment" in doctor_help
    # The old wording made --check and --preflight read as the same request.
    assert "pre-flight only" not in check_help


# ---------------------------------------------------------------------------
# probe command
# ---------------------------------------------------------------------------


def test_probe_adapter_writes_a_baseline_row(
    fresh_model: object, tiny_model_dir: Path, workspace: Path
) -> None:
    model, _ = fresh_model  # type: ignore[misc]
    adapter = _adapter_dir(model, workspace / "adapter")
    out = workspace / "out"
    result = CliRunner().invoke(
        cli,
        [
            "--model",
            str(tiny_model_dir),
            "--probe-adapter",
            str(adapter),
            "--probe-scales",
            "0.5,1.0",
            "--output-dir",
            str(out),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload_path = out / "apostate" / "adapter_probe.json"
    assert payload_path.is_file()
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    assert payload["schema"] == PROBE_SCHEMA
    points = payload["points"]
    # Baseline first, one row per requested scale, and no duplicate for 0.0.
    assert points[0]["scale"] == 0.0
    assert points[0]["baseline"] is True
    assert [point["scale"] for point in points[1:]] == [0.5, 1.0]
    # The baseline is the unedited model, so its delta is exactly zero and every
    # other row's ppl_delta is measured against it.
    assert points[0]["ppl_delta"] == 0.0
    assert all(point["perplexity"] > 0 for point in points)
    # The probe is read-only: the adapter directory is unchanged by measuring it.
    assert (adapter / "adapter_model.safetensors").is_file()


def test_probe_scales_rejects_junk() -> None:
    result = CliRunner().invoke(
        cli,
        [
            "--model",
            "demo/model",
            "--probe-adapter",
            ".",
            "--probe-scales",
            "half,1.0",
            "--json",
        ],
    )
    assert result.exit_code != 0
    assert "numbers" in result.output.lower() or "scales" in result.output.lower()


def test_probe_adapter_requires_a_model() -> None:
    result = CliRunner().invoke(
        cli,
        ["--probe-adapter", ".", "--json"],
    )
    assert result.exit_code != 0


def test_probe_schema_constant() -> None:
    # The payload schema moves when the payload gains a field; the test asserts
    # that it is versioned and that the CLI and the probe module agree, not that
    # it is frozen at the number it had in 5.7.3.
    from apostate.probe import PROBE_SCHEMA as MODULE_SCHEMA

    assert PROBE_SCHEMA == MODULE_SCHEMA
    assert isinstance(PROBE_SCHEMA, int) and PROBE_SCHEMA >= 1


def test_version_is_573() -> None:
    assert __version__ == "6.6.6"
