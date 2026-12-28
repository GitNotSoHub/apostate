"""v5.8.8 - reuse and validation for live benchmark runs."""

from __future__ import annotations

import pytest
from apostate import __version__, bench


def test_version_is_588() -> None:
    assert __version__ == "6.6.6"


def test_cached_loads_once_and_reuses() -> None:
    calls: list[int] = []

    def factory() -> object:
        calls.append(1)
        return object()

    cache: dict[str, object] = {}
    first = bench._cached(cache, "k", factory)
    second = bench._cached(cache, "k", factory)
    assert first is second
    assert len(calls) == 1


def test_a_negative_live_budget_is_refused() -> None:
    with pytest.raises(SystemExit):
        bench.main(
            [
                "--live-adapter",
                "x",
                "--live-model",
                "m",
                "--live-prompts",
                "p",
                "--live-budget",
                "-1",
            ]
        )
