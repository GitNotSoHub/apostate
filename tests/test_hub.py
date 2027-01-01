"""Hub upload: credential handling, the API call shape, and error translation.

No network: `HfApi` is faked at the module boundary, which is the seam that
matters — the property under test is how `upload_model` behaves, not what the
Hub does.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from apostate import hub as hub_module
from apostate.hub import HubError, upload_model
from huggingface_hub.errors import HfHubHTTPError


class FakeApi:
    def __init__(self, token: str | None = None) -> None:
        self.token = token
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.whoami_error: Exception | None = None
        self.upload_error: Exception | None = None

    def whoami(self) -> dict[str, str]:
        if self.whoami_error is not None:
            raise self.whoami_error
        return {"name": "operator"}

    def create_repo(self, **kwargs: Any) -> None:
        self.calls.append(("create_repo", kwargs))

    def upload_folder(self, **kwargs: Any) -> None:
        if self.upload_error is not None:
            raise self.upload_error
        self.calls.append(("upload_folder", kwargs))


@pytest.fixture()
def folder(tmp_path: Path) -> Path:
    directory = tmp_path / "model"
    directory.mkdir()
    (directory / "config.json").write_text("{}", encoding="utf-8")
    return directory


def test_a_missing_folder_is_refused(tmp_path: Path) -> None:
    with pytest.raises(HubError, match="does not exist"):
        upload_model(tmp_path / "nope", "org/model")


def test_missing_credentials_are_reported_with_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi(token=None)
    api.whoami_error = RuntimeError("unauthorized")
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token=None: api)

    with pytest.raises(HubError, match="HF_TOKEN"):
        upload_model(Path(), "org/model", token=None)


def test_a_successful_upload_returns_the_repo_url(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = FakeApi(token="tok")
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token=None: api)

    url = upload_model(folder, "org/model", token="tok", private=True)

    assert url == "https://huggingface.co/org/model"
    kinds = [kind for kind, _ in api.calls]
    assert kinds == ["create_repo", "upload_folder"]
    create_kwargs = api.calls[0][1]
    assert create_kwargs["repo_id"] == "org/model"
    assert create_kwargs["private"] is True
    assert create_kwargs["repo_type"] == "model"
    upload_kwargs = api.calls[1][1]
    assert upload_kwargs["folder_path"] == str(folder)
    # The run's own bookkeeping must never be published.
    assert ".apostate_state.json" in upload_kwargs["ignore_patterns"]
    assert "*.npz" in upload_kwargs["ignore_patterns"]


def test_a_custom_commit_message_is_used(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi(token="tok")
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token=None: api)

    upload_model(folder, "org/model", token="tok", commit_message="abliterated")

    assert api.calls[1][1]["commit_message"] == "abliterated"


def test_an_http_error_becomes_a_hub_error(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi(token="tok")
    try:
        api.upload_error = HfHubHTTPError("upload exploded")
    except TypeError:
        import httpx2

        request = httpx2.Request("POST", "https://huggingface.co")
        api.upload_error = HfHubHTTPError(
            "upload exploded", response=httpx2.Response(500, request=request)
        )
    monkeypatch.setattr("huggingface_hub.HfApi", lambda token=None: api)

    with pytest.raises(HubError, match="upload failed"):
        upload_model(folder, "org/model", token="tok")


def test_the_module_exports_its_public_names() -> None:
    assert hub_module.__all__
