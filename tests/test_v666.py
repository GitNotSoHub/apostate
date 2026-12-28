"""666 - metadata correction release: real author, repository URLs, license holder, clone links."""

from __future__ import annotations

from pathlib import Path

import tomllib
from apostate import __version__

ROOT = Path(__file__).resolve().parent.parent


def test_version_is_666() -> None:
    assert __version__ == "666"


def test_pyproject_metadata_uses_the_real_repository() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["authors"] == [
        {"name": "GitNotSoHub", "email": "arielscottgmail@gmail.com"}
    ]
    urls = data["project"]["urls"]
    assert urls["Homepage"] == "https://github.com/GitNotSoHub/apostate"
    assert urls["Repository"] == "https://github.com/GitNotSoHub/apostate"
    assert urls["Issues"] == "https://github.com/GitNotSoHub/apostate/issues"


def test_placeholder_repository_references_are_gone() -> None:
    for name in (
        "pyproject.toml",
        "CITATION.cff",
        "LICENSE",
        "README.md",
        "CONTRIBUTING.md",
        "templates/model_card.md.j2",
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "apostate-project" not in text, name
        assert "Apostate contributors" not in text, name
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert 'repository-code: "https://github.com/GitNotSoHub/apostate"' in citation
    assert 'version: "666"' in citation
    assert 'email: "arielscottgmail@gmail.com"' in citation
    assert "Copyright (c) 2026 GitNotSoHub" in (ROOT / "LICENSE").read_text(encoding="utf-8")
    template = (ROOT / "templates/model_card.md.j2").read_text(encoding="utf-8")
    assert "https://github.com/GitNotSoHub/apostate" in template
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "git clone https://github.com/GitNotSoHub/apostate" in readme
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "git clone https://github.com/GitNotSoHub/apostate" in contributing
