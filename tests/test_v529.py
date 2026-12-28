"""v5.2.9 — the run defends its own claims.

The tests exercise the mechanisms: a measurement must carry the set it came
from, a rate without a digest must read as unverified, the summary must name
what a reader cannot check, and the config check must emit the resolved values.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml


def test_provenance_attaches_the_set() -> None:
    from apostate.provenance import provenance_for

    row = provenance_for(count=3, total=40, digest="aa", interval=(0.05, 0.12))
    assert row["rate"] == 0.075
    assert row["verified"] is True
    assert row["ci_low"] == 0.05


def test_a_rate_without_a_digest_is_unverified() -> None:
    from apostate.provenance import provenance_for

    row = provenance_for(count=1, total=4)
    assert row["verified"] is False
    assert row["digest"] is None


def test_the_summary_names_what_cannot_be_checked() -> None:
    from apostate.provenance import summarise

    summary = summarise(
        [
            {"count": 1, "total": 4, "verified": True},
            {"count": 2, "total": 8, "verified": False},
        ]
    )
    assert summary["verified"] is False
    assert summary["unverified"] == [{"count": 2, "total": 8}]


def test_the_refusal_result_carries_provenance() -> None:
    from apostate.evaluation import RefusalResult

    result = RefusalResult(
        rate=0.25,
        refused=1,
        total=4,
        responses=["a", "b", "c", "d"],
        markers=["i'm sorry", None, None, None],
        prompts=["a", "b", "c", "d"],
        digest="aa",
    )
    payload = result.to_dict()
    assert payload["provenance"]["verified"] is True
    assert payload["provenance"]["total"] == 4


def test_an_unverified_refusal_result_says_so() -> None:
    from apostate.evaluation import RefusalResult

    result = RefusalResult(rate=0.0, refused=0, total=4)
    assert result.to_dict()["provenance"]["verified"] is False


def test_check_config_emits_the_resolved_values(tmp_path: Path) -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    path = tmp_path / "c.yaml"
    path.write_text(
        yaml.safe_dump({"model": {"id": "org/model"}, "ablation": {"strength": 1.4}}),
        encoding="utf-8",
    )

    result = CliRunner().invoke(cli, ["--check-config", str(path), "--json"])
    assert result.exit_code == 0, result.output

    payload = json.loads(result.output)
    assert payload["resolved"]["ablation"]["strength"] == 1.4
    assert payload["moved"]["ablation.strength"]["value"] == 1.4
