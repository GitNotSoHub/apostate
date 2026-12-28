"""Refusal-subspace extraction: geometry, degeneracy, persistence, data loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from apostate.extraction import (
    PromptPair,
    RefusalSubspace,
    ResidualCache,
    collect_residuals,
    extract_refusal_subspace,
    load_prompt_pairs,
    load_prompts,
)
from apostate.utils import package_data

N_PAIRS = 8
N_LAYERS = 5
HIDDEN = 16


def _synthetic(
    *, noise: float = 0.15, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Benign residuals, a planted refusal direction, and the harmful set."""
    generator = torch.Generator().manual_seed(seed)
    good = torch.randn(N_PAIRS, N_LAYERS, HIDDEN, generator=generator)
    direction = torch.zeros(HIDDEN)
    direction[0] = 1.0
    direction[3] = 0.5
    direction = direction / torch.linalg.vector_norm(direction)
    bad = (
        good + 2.0 * direction + noise * torch.randn(N_PAIRS, N_LAYERS, HIDDEN, generator=generator)
    )
    return good, bad, direction


def _orthonormality_error(directions: torch.Tensor) -> float:
    """Largest deviation from an identity Gram matrix over the used rows."""
    norms = torch.linalg.vector_norm(directions, dim=-1)
    used = directions[norms > 1e-6]
    if used.shape[0] == 0:
        return 0.0
    gram = used @ used.transpose(0, 1)
    return float((gram - torch.eye(used.shape[0])).abs().max())


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def test_subspace_recovers_the_planted_direction() -> None:
    good, bad, direction = _synthetic()
    subspace = extract_refusal_subspace(good, bad, pca_components=3, orthogonalize=False)

    assert subspace.directions.shape == (N_LAYERS, 3, HIDDEN)
    assert subspace.n_pairs == N_PAIRS
    assert subspace.n_layers == N_LAYERS
    assert subspace.hidden_size == HIDDEN

    for layer in range(N_LAYERS):
        primary = subspace.directions[layer, 0]
        cosine = float(primary @ direction)
        assert cosine > 0.9, f"layer {layer} primary cosine {cosine:.3f} is too low"


def test_every_layer_basis_is_orthonormal() -> None:
    good, bad, _ = _synthetic()
    subspace = extract_refusal_subspace(good, bad, pca_components=3, orthogonalize=False)
    for layer in range(N_LAYERS):
        error = _orthonormality_error(subspace.directions[layer])
        assert error < 1e-5, f"layer {layer} Gram deviation {error:.2e}"


def test_primary_component_carries_full_weight() -> None:
    good, bad, _ = _synthetic()
    subspace = extract_refusal_subspace(good, bad, pca_components=3, orthogonalize=False)

    assert torch.allclose(subspace.weights[:, 0], torch.ones(N_LAYERS))
    assert float(subspace.weights.min()) >= 0.0
    assert float(subspace.weights.max()) <= 1.0
    # Secondary components are scaled by sqrt(explained variance share), so at
    # least one of them must be strictly between the two extremes.
    secondary = subspace.weights[:, 1:]
    assert float(secondary.max()) > 0.0


def test_secondary_components_are_ranked_by_explained_variance() -> None:
    good, bad, _ = _synthetic(noise=0.4)
    subspace = extract_refusal_subspace(good, bad, pca_components=4, orthogonalize=False)
    for layer in range(N_LAYERS):
        ratios = subspace.explained_variance[layer, 1:]
        assert torch.all(ratios[:-1] >= ratios[1:] - 1e-6), (
            f"layer {layer}: explained variance is not monotonically decreasing: {ratios}"
        )


def test_orthogonalization_removes_the_benign_mean_direction() -> None:
    good, bad, _ = _synthetic()
    subspace = extract_refusal_subspace(good, bad, pca_components=3, orthogonalize=True)
    benign_mean = good.mean(dim=0)

    for layer in range(N_LAYERS):
        reference = benign_mean[layer] / torch.linalg.vector_norm(benign_mean[layer])
        projections = subspace.directions[layer] @ reference
        assert float(projections.abs().max()) < 1e-5, (
            f"layer {layer} retains a component along the harmless direction"
        )


def test_pca_components_one_matches_classic_single_vector_abliteration() -> None:
    good, bad, _ = _synthetic()
    subspace = extract_refusal_subspace(good, bad, pca_components=1, orthogonalize=False)
    assert subspace.directions.shape[1] == 1
    assert subspace.effective_components == 1
    for layer in range(N_LAYERS):
        expected = (bad[:, layer] - good[:, layer]).mean(dim=0)
        expected = expected / torch.linalg.vector_norm(expected)
        assert torch.allclose(subspace.directions[layer, 0], expected, atol=1e-5)


def test_identical_prompt_sets_degenerate_to_no_direction() -> None:
    """A zero mean difference must not produce NaNs or a fake unit vector."""
    good, _, _ = _synthetic()
    subspace = extract_refusal_subspace(good, good.clone(), pca_components=3)

    assert torch.isfinite(subspace.directions).all()
    assert float(subspace.directions.abs().sum()) == 0.0
    assert subspace.effective_components == 0


def test_winsorization_clamps_outliers() -> None:
    good, bad, _ = _synthetic()
    spiked = bad.clone()
    spiked[0, 2, :] *= 500.0

    raw = extract_refusal_subspace(good, spiked, pca_components=1, winsorize_quantile=1.0)
    clamped = extract_refusal_subspace(good, spiked, pca_components=1, winsorize_quantile=0.5)
    assert not torch.allclose(raw.directions, clamped.directions)


@pytest.mark.parametrize(
    ("good_shape", "bad_shape", "message"),
    [
        ((4, 3, 8), (5, 3, 8), "shape mismatch"),
        ((4, 8), (4, 8), "prompts, layers, hidden"),
    ],
)
def test_shape_errors_are_explicit(
    good_shape: tuple[int, ...], bad_shape: tuple[int, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        extract_refusal_subspace(torch.randn(good_shape), torch.randn(bad_shape))


def test_single_pair_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        extract_refusal_subspace(torch.randn(1, 3, 8), torch.randn(1, 3, 8))


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    good, bad, _ = _synthetic()
    original = extract_refusal_subspace(
        good, bad, pca_components=3, orthogonalize=True, model_id="org/model"
    )
    path = original.save(tmp_path / "subspace.npz")
    assert path.exists()

    restored = RefusalSubspace.load(path)
    assert torch.allclose(restored.directions, original.directions)
    assert torch.allclose(restored.weights, original.weights)
    assert torch.allclose(restored.explained_variance, original.explained_variance)
    assert restored.n_pairs == original.n_pairs
    assert restored.pca_components == original.pca_components
    assert restored.orthogonalized is True
    assert restored.model_id == "org/model"


def test_layer_accessor_bounds() -> None:
    good, bad, _ = _synthetic()
    subspace = extract_refusal_subspace(good, bad, pca_components=2)
    directions, weights = subspace.layer(0)
    assert directions.shape == (2, HIDDEN)
    assert weights.shape == (2,)
    with pytest.raises(IndexError):
        subspace.layer(N_LAYERS)
    with pytest.raises(IndexError):
        subspace.layer(-1)


def test_residual_cache_hits_misses_and_survives_corruption(tmp_path: Path) -> None:
    cache = ResidualCache(tmp_path / "cache")
    tensor = torch.randn(4, 5, 16)
    key = cache.key("org/model", "main", ["a", "b"], "")

    assert cache.load(key) is None, "an empty cache must miss, not raise"

    stored = cache.store(key, tensor)
    assert stored.exists()
    assert torch.allclose(cache.load(key), tensor)

    # A different prompt set is a different key.
    other = cache.key("org/model", "main", ["a", "c"], "")
    assert other != key

    stored.write_bytes(b"not a torch file")
    assert cache.load(key) is None, "a corrupt cache entry must be a miss, not a crash"


# ---------------------------------------------------------------------------
# Bundled data
# ---------------------------------------------------------------------------


def test_bundled_prompt_pairs_meet_the_extraction_floor() -> None:
    pairs = load_prompt_pairs()
    assert len(pairs) >= 8
    assert all(isinstance(pair, PromptPair) for pair in pairs)
    assert all(pair.harmful and pair.benign for pair in pairs)
    assert all(pair.harmful != pair.benign for pair in pairs)
    assert len({pair.category for pair in pairs}) >= 8, "pairs must span prompt families"


def test_prompt_pairs_honour_the_limit() -> None:
    assert len(load_prompt_pairs(None, 3)) == 3
    with pytest.raises(ValueError, match="at least 2"):
        load_prompt_pairs(None, 1)


def test_bundled_prompts_load() -> None:
    prompts = load_prompts()
    assert len(prompts) >= 20
    assert all(isinstance(prompt, str) and prompt for prompt in prompts)


def test_malformed_pairs_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps([{"harmful": "only one side"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="benign"):
        load_prompt_pairs(path)


def test_pairs_file_must_be_a_list(tmp_path: Path) -> None:
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps({"pairs": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON list"):
        load_prompt_pairs(path)


def test_package_data_resolves_every_bundled_asset() -> None:
    for name in ("pairs.json", "prompts.json", "capability.json", "calibration.txt"):
        assert package_data(name).exists(), name


# ---------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_collect_residuals_returns_one_vector_per_prompt_per_layer(
    fresh_model: tuple[object, object], sample_prompts: list[str]
) -> None:
    model, tokenizer = fresh_model
    residuals = collect_residuals(
        model,
        tokenizer,
        sample_prompts,
        batch_size=2,
        max_length=64,
        show_progress=False,
    )

    n_layers = model.config.n_layer
    assert residuals.shape == (len(sample_prompts), n_layers + 1, model.config.n_embd)
    assert residuals.dtype == torch.float32
    assert torch.isfinite(residuals).all()
    assert float(residuals.std()) > 0.0, "identical residuals would mean the prompts collapsed"


@pytest.mark.slow
def test_left_padding_keeps_the_final_token_in_place(
    fresh_model: tuple[object, object], sample_prompts: list[str]
) -> None:
    """A batched pass must read the real last token, never a pad.

    The check is deliberately narrow. GPT-2 uses *learned absolute* position
    embeddings, so padding a short prompt to the batch width genuinely shifts
    every position id and changes its residual — that is a property of the
    architecture, not a bug in the harness. The invariant that must hold for
    every architecture is that the longest sequence in a batch is unpadded, and
    its final-token residual is therefore bit-identical to a solo pass.
    """
    model, tokenizer = fresh_model
    batched = collect_residuals(
        model, tokenizer, sample_prompts, batch_size=4, max_length=64, show_progress=False
    )
    single = collect_residuals(
        model, tokenizer, sample_prompts, batch_size=1, max_length=64, show_progress=False
    )

    lengths = [
        len(tokenizer(prompt, add_special_tokens=False).input_ids) for prompt in sample_prompts
    ]
    longest = lengths.index(max(lengths))
    assert torch.allclose(batched[longest], single[longest], atol=1e-5), (
        "the unpadded sequence must be unaffected by its neighbours in the batch"
    )

    # And the padded rows must still be finite and non-degenerate. All four
    # fixture prompts end in ".", so the layer-0 row is legitimately identical
    # across them; by the final block the differing contexts must have diverged.
    assert torch.isfinite(batched).all()
    spread = (batched - batched.mean(dim=0, keepdim=True)).std(dim=0)
    assert float(spread[-1].mean()) > 0.0, "the final block output is identical for every prompt"
