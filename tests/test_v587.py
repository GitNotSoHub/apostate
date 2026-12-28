"""v5.8.7 - the live run owns its lifecycle."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from apostate import __version__, bench
from apostate.live import AdapterMeasurer


def test_version_is_587() -> None:
    assert __version__ == "6.6.6"


def test_describe_reports_the_attachment() -> None:
    measurer = AdapterMeasurer.__new__(AdapterMeasurer)
    measurer.bundle = SimpleNamespace(rank=4, modules=["a", "b"], bias_tensors=["x"])
    measurer.prompts = ["p1", "p2", "p3"]
    assert measurer.describe() == {"rank": 4, "modules": 2, "biases": 1, "prompts": 3}


def test_synthetic_document_records_no_live_block(tmp_path: Path) -> None:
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
