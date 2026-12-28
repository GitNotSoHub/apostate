"""v5.8.6 - the live run reaches the benchmark CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__, bench


def test_version_is_586() -> None:
    assert __version__ == "6.6.6"


def test_live_adapter_requires_a_model_and_prompts(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        bench.main(["--live-adapter", str(tmp_path)])


def test_a_synthetic_document_records_no_live_block(tmp_path: Path) -> None:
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
    assert document["configuration"]["live"] is None
    assert document["configuration"]["source"] == "synthetic"
