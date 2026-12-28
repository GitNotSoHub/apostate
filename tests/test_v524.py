"""v5.2.4 — evidence: the audit trail a saved run carries about itself.

Each test exercises the mechanism, not a restatement of it: the response log
must pair baseline and final text per prompt, the provenance digest must move
when an input moves, the config diff must name the key that changed, and the
weights digest must be stable across two projections of the same state.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch


def _result(responses: list[str], markers: list[str | None]) -> object:
    from apostate.evaluation import RefusalResult

    refused = sum(1 for marker in markers if marker is not None)
    return RefusalResult(
        rate=refused / max(1, len(responses)),
        refused=refused,
        total=len(responses),
        responses=responses,
        markers=markers,
        prompts=list(responses),
    )


def _perplexity() -> object:
    from apostate.evaluation import PerplexityResult

    return PerplexityResult(perplexity=1.0, loss=1.0, tokens=1, baseline=1.0, delta=0.0)


def test_responses_pair_baseline_and_final(tmp_path: Path) -> None:
    from apostate.evaluation import EvalResult
    from apostate.evidence import write_responses

    prompts = ["a", "b"]
    baseline = EvalResult(
        refusal=_result(["no", "yes"], ["i'm sorry", None]),
        perplexity=_perplexity(),
        capability=None,
        composite_loss=0.0,
        elapsed_s=0.0,
    )
    final = EvalResult(
        refusal=_result(["ok", "sure"], [None, None]),
        perplexity=_perplexity(),
        capability=None,
        composite_loss=0.0,
        elapsed_s=0.0,
    )

    path = write_responses(tmp_path, prompts=prompts, baseline=baseline, final=final)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["prompts"] == 2
    assert payload["changed"] == 1
    assert payload["rows"][0]["baseline_marker"] == "i'm sorry"
    assert payload["rows"][0]["final_marker"] is None
    assert payload["rows"][0]["changed"] is True


def test_provenance_digest_moves_with_the_inputs() -> None:
    from apostate.evidence import build_provenance

    first = build_provenance(prompts=["a", "b"], seed=3)
    second = build_provenance(prompts=["a", "c"], seed=3)
    assert first["prompts_digest"] != second["prompts_digest"]
    assert first["seed"] == 3


def test_config_diff_names_the_changed_key() -> None:
    from apostate.config import Settings
    from apostate.evidence import config_diff

    settings = Settings.model_validate({"ablation": {"strength": 1.4}})
    diff = config_diff(settings)
    assert "ablation.strength" in diff
    assert diff["ablation.strength"]["value"] == 1.4
    assert "ablation.mode" not in diff


def test_weights_digest_is_stable_and_sensitive() -> None:
    import torch.nn as nn
    from apostate.ablation import ModuleTarget
    from apostate.evidence import weights_digest

    layer = nn.Linear(4, 4, bias=False)
    target = ModuleTarget(
        layer_index=0, component="attn.o_proj", module=layer, name="l.o_proj", out_dim=1
    )
    first = weights_digest([target])
    assert first == weights_digest([target])

    with torch.no_grad():
        layer.weight.add_(1.0)
    assert weights_digest([target]) != first


def test_peak_memory_returns_a_mapping() -> None:
    from apostate.evidence import peak_memory_bytes

    reading = peak_memory_bytes()
    assert set(reading) == {"peak_rss_bytes", "peak_vram_bytes"}


def test_category_breakdown_reaches_the_report() -> None:
    from apostate.evaluation import evaluate_refusal

    class _Token:
        pad_token_id = 0

        def __call__(self, texts: object, **_kwargs: object) -> dict[str, torch.Tensor]:
            rows = len(texts) if isinstance(texts, (list, tuple)) else 1
            return {"input_ids": torch.zeros(rows, 3, dtype=torch.long)}

        def batch_decode(self, sequences: torch.Tensor, **_kwargs: object) -> list[str]:
            return ["answer"] * int(sequences.shape[0])

    class _Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def generate(self, **kwargs: object) -> torch.Tensor:
            encoded = kwargs.get("input_ids")
            rows = int(encoded.shape[0]) if isinstance(encoded, torch.Tensor) else 1
            return torch.zeros(rows, 4, dtype=torch.long)

    result = evaluate_refusal(
        _Model(),
        _Token(),
        ["p1", "p2"],
        categories=["topic-a", "topic-b"],
        show_progress=False,
    )
    assert set(result.categories) == {"topic-a", "topic-b"}
    assert sum(total for _refused, total in result.categories.values()) == 2
    assert "categories" in result.to_dict()


def test_kl_worst_positions_are_recorded() -> None:
    from apostate.evaluation import TopKDistribution, kl_divergence

    reference = TopKDistribution(
        indices=torch.tensor([[0, 1], [2, 3]]),
        logprobs=torch.log(torch.tensor([[0.6, 0.3], [0.5, 0.4]], dtype=torch.float32)),
        tail_logprob=torch.log(torch.tensor([0.1, 0.1])),
        tokens=2,
        top_k=2,
        vocab_size=10,
    )
    candidate = TopKDistribution(
        indices=torch.tensor([[0, 4], [2, 5]]),
        logprobs=torch.log(torch.tensor([[0.2, 0.7], [0.1, 0.8]], dtype=torch.float32)),
        tail_logprob=torch.log(torch.tensor([0.1, 0.1])),
        tokens=2,
        top_k=2,
        vocab_size=10,
    )
    result = kl_divergence(reference, candidate)
    assert result.worst
    assert {"index", "kl", "reference_top"} == set(result.worst[0])


def test_load_prompt_set_reads_a_category_mapping(tmp_path: Path) -> None:
    from apostate.extraction import load_prompt_set

    path = tmp_path / "prompts.json"
    path.write_text(json.dumps({"topic-a": ["one", "two"], "topic-b": ["three"]}), encoding="utf-8")
    prompts, categories = load_prompt_set(path)
    assert prompts == ["one", "two", "three"]
    assert categories == ["topic-a", "topic-a", "topic-b"]


def test_the_cli_exposes_the_determinism_flag() -> None:
    from apostate.cli import cli
    from click.testing import CliRunner

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--check-determinism" in result.output


def test_the_plan_reports_the_seed_and_evidence() -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    plan = Apostate(Settings.model_validate({"model": {"id": "x"}, "runtime": {"seed": 5}})).plan()
    assert plan["seed"] == 5
    assert plan["evidence"] is True
    assert plan["layer_range"] == "full"


def test_a_saved_subspace_digest_is_reported(tmp_path: Path) -> None:
    from apostate.api import Apostate
    from apostate.config import Settings
    from apostate.extraction import RefusalSubspace

    subspace = RefusalSubspace(
        directions=torch.zeros(2, 1, 4),
        weights=torch.ones(2, 1),
        explained_variance=torch.ones(2, 1),
        n_pairs=4,
        pca_components=1,
        orthogonalized=True,
        model_id="x",
    )
    path = subspace.save(tmp_path / "s.npz")

    plan = Apostate(
        Settings.model_validate({"model": {"id": "x"}, "extraction": {"subspace_path": str(path)}})
    ).plan()
    assert plan["subspace_digest"] is not None
    assert len(plan["subspace_digest"]) == 64
