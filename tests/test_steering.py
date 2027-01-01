import types

import pytest
import torch
from apostate.cli import cli
from apostate.extraction import RefusalSubspace
from apostate.steering import (
    SteeringField,
    field_from_subspace,
    steer_hidden,
    steering_context,
)
from click.testing import CliRunner
from torch import nn


class _Block(nn.Module):
    def forward(self, hidden):
        return (hidden + 1.0,)


class _Stack(nn.Module):
    def __init__(self, count: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Block() for _ in range(count)])


class _DummyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(
            model_type="qwen2",
            hidden_size=4,
            num_hidden_layers=2,
        )
        self.model = _Stack(2)


def test_steer_hidden_suppress_and_induce() -> None:
    hidden = torch.tensor([[[2.0, 3.0, 4.0, 5.0]]])
    direction = torch.tensor([1.0, 0.0, 0.0, 0.0])

    suppressed = steer_hidden(hidden, direction, strength=1.0, mode="suppress")
    assert torch.allclose(suppressed, torch.tensor([[[0.0, 3.0, 4.0, 5.0]]]))

    induced = steer_hidden(hidden, direction, strength=0.5, mode="induce")
    assert torch.allclose(induced, torch.tensor([[[3.0, 3.0, 4.0, 5.0]]]))


def test_steering_context_changes_and_restores_forward_pass() -> None:
    model = _DummyModel()
    hidden = torch.tensor([[[2.0, 3.0, 4.0, 5.0]]])
    reference = model.model.layers[0](hidden)[0].clone()
    field = SteeringField({0: torch.tensor([1.0, 0.0, 0.0, 0.0])})

    with steering_context(model, field, strength=1.0):
        changed = model.model.layers[0](hidden)[0]
        assert not torch.allclose(changed, reference)

    restored = model.model.layers[0](hidden)[0]
    assert torch.allclose(restored, reference)


def test_field_from_subspace_and_roundtrip(tmp_path) -> None:
    directions = torch.zeros(2, 2, 4)
    directions[1, 0] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    weights = torch.zeros(2, 2)
    weights[1, 0] = 1.0
    subspace = RefusalSubspace(
        directions=directions,
        weights=weights,
        explained_variance=torch.zeros(2, 2),
        n_pairs=1,
        pca_components=2,
        orthogonalized=False,
        model_id="fixture",
    )

    field = field_from_subspace(subspace, components=1)
    assert field.layers() == [1]
    assert torch.allclose(field.vectors[1], torch.tensor([0.0, 1.0, 0.0, 0.0]))

    destination = field.save(tmp_path / "field.pt")
    loaded = SteeringField.load(destination)
    assert loaded.layers() == [1]
    assert torch.allclose(loaded.vectors[1], field.vectors[1])


def test_steer_cli_help_exposes_mode() -> None:
    result = CliRunner().invoke(cli, ["steer", "--help"])
    assert result.exit_code == 0
    assert "--mode" in result.output
    assert "suppress" in result.output
    assert "induce" in result.output


@pytest.mark.parametrize(("mode", "expected"), [("suppress", "0.0"), ("induce", "6.0")])
def test_steer_cli_applies_mode_and_removes_hooks(
    tmp_path, monkeypatch: pytest.MonkeyPatch, mode: str, expected: str
) -> None:
    directions = torch.zeros(2, 2, 4)
    directions[0, 0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    weights = torch.zeros(2, 2)
    weights[0, 0] = 1.0
    subspace = RefusalSubspace(
        directions=directions,
        weights=weights,
        explained_variance=torch.zeros(2, 2),
        n_pairs=1,
        pca_components=2,
        orthogonalized=False,
        model_id="fixture",
    )
    archive = subspace.save(tmp_path / "refusal_subspace.npz")
    model = _DummyModel()

    monkeypatch.setattr(
        "apostate.utils.load_model",
        lambda settings: types.SimpleNamespace(model=model, tokenizer=object()),
    )

    def fake_generate(loaded_model, tokenizer, prompts, **kwargs):
        hidden = torch.tensor([[[2.0, 0.0, 0.0, 0.0]]])
        output = loaded_model.model.layers[0](hidden)[0]
        return [f"{float(output[0, 0, 0]):.1f}"]

    monkeypatch.setattr("apostate.evaluation.generate_responses", fake_generate)

    result = CliRunner().invoke(
        cli,
        [
            "steer",
            "--model",
            "fixture",
            "--subspace",
            str(archive),
            "--prompt",
            "hi",
            "--mode",
            mode,
            "--strength",
            "1.0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert result.output.strip() == expected
    assert not model.model.layers[0]._forward_hooks
