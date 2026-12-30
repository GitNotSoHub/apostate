"""Shared fixtures.

The tiny model is built once per session from ``tests/fixtures/build_tiny_model.py``
so the suite has no network dependency and no binary assets in the repository.
It is a real ``GPT2LMHeadModel`` — four blocks, width 32, its own word-level
vocabulary — which means every code path (hidden-state indexing, chat templates,
``Conv1D`` weight orientation, generation, weight surgery, ``save_pretrained``)
is exercised exactly as it would be on a 7B model.
"""

from __future__ import annotations

import copy
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parent / "fixtures"
if str(FIXTURES) not in sys.path:
    sys.path.insert(0, str(FIXTURES))

from build_tiny_model import DATA_DIR, TINY_MODEL_DIR, build_tiny_model  # noqa: E402

__all__ = [
    "DATA_DIR",
    "TINY_MODEL_DIR",
    "fresh_model",
    "sample_prompts",
    "tiny_model",
    "tiny_model_dir",
    "tiny_tokenizer",
    "workspace",
]


@pytest.fixture(scope="session")
def tiny_model_dir() -> Path:
    """Directory holding the fixture checkpoint and its data files."""
    return build_tiny_model(TINY_MODEL_DIR)


@pytest.fixture(scope="session")
def tiny_tokenizer(tiny_model_dir: Path) -> object:
    """Tokenizer in the state every evaluation path expects (left padding)."""
    from apostate.utils import prepare_tokenizer
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny_model_dir)
    prepare_tokenizer(tokenizer)
    return tokenizer


@pytest.fixture(scope="session")
def tiny_model(tiny_model_dir: Path) -> tuple[object, object]:
    """The fixture model and its tokenizer, loaded once per session."""
    from apostate.utils import prepare_tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny_model_dir)
    prepare_tokenizer(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(tiny_model_dir)
    model.eval()
    return model, tokenizer


@pytest.fixture()
def fresh_model(tiny_model: tuple[object, object]) -> tuple[object, object]:
    """A deep copy, so tests that mutate weights cannot leak into each other."""
    model, tokenizer = tiny_model
    return copy.deepcopy(model).eval(), tokenizer


@pytest.fixture(scope="session")
def sample_prompts() -> list[str]:
    """Prompts that are in the fixture vocabulary."""
    from build_tiny_model import PROMPTS

    return list(PROMPTS)


@pytest.fixture()
def workspace(tmp_path: Path) -> Iterator[Path]:
    """An empty output directory."""
    directory = tmp_path / "run"
    directory.mkdir()
    yield directory
