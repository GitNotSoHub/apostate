"""v5.5.0 â€” measured and bounded search, winnowing that answers for its mass,
a ledger that knows its own key, and a report that digests its machine.

Mechanisms under test:
1. Chain scorer terms: ceilings soft-constrain violators, ``explain`` breaks a
   ranking into per-term rows, ``violations`` names what exceeded a cap.
2. Calibration key: prompt-set + stack digest is part of the key by default;
   the window reduces rows by max, median or nearest-rank p90.
3. Winnow coverage: the smallest top set reaching the separability target,
   with ``coverage_achieved`` as the honest account.
4. Environment fingerprint: same shape anywhere, digest over all fields.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from apostate import __version__
from apostate.cli import build_settings
from apostate.config import VerificationConfig
from apostate.environment import environment_fingerprint, summarise_environment
from apostate.evaluation import EvalResult, PerplexityResult, RefusalResult
from apostate.reverify import (
    calibrated_tolerances,
    ledger_key,
    ledger_summary,
    record_calibration,
    tolerance_plan,
)
from apostate.scorers import ChainScorer, ScoreContext, parse_chain, parse_chain_terms
from apostate.winnow import LayerMeasure, measure_layers, winnow_plan
from click.testing import CliRunner

try:  # torch is a real dependency; skipped when absent
    import torch
except ImportError:  # pragma: no cover - exercised where torch is present
    torch = None


def _eval(rate: float = 0.2, delta: float = 0.01, total: int = 10) -> EvalResult:
    return EvalResult(
        refusal=RefusalResult(rate=rate, refused=round(rate * total), total=total),
        perplexity=PerplexityResult(perplexity=10.0, loss=2.3, tokens=100, delta=delta),
        capability=None,
        composite_loss=0.0,
        elapsed_s=1.0,
    )


# ---------------------------------------------------------------------------
# chain scorer: terms, ceilings, explanation
# ---------------------------------------------------------------------------


def test_chain_terms_parse_ceilings() -> None:
    terms = parse_chain_terms("refusal*0.7@0.05+relative*0.3")
    assert terms[0].name == "refusal"
    assert terms[0].weight == pytest.approx(0.7)
    assert terms[0].cap == pytest.approx(0.05)
    assert terms[1].name == "relative"
    assert terms[1].weight == pytest.approx(0.3)
    assert terms[1].cap is None


def test_chain_term_cap_penalties_violation() -> None:
    scorer = ChainScorer("refusal*1.0@0.5")
    compliant_ctx = ScoreContext(result=_eval(rate=0.1, delta=0.01), objective=0.1)
    violating_ctx = ScoreContext(result=_eval(rate=0.9, delta=0.01), objective=0.9)
    compliant_score = scorer.score(compliant_ctx)
    violating_score = scorer.score(violating_ctx)
    assert violating_score > compliant_score + 100.0
    assert scorer.violations(compliant_ctx) == {}
    assert scorer.violations(violating_ctx) == {"refusal": pytest.approx(0.4, abs=1e-4)}


def test_chain_explain_rows() -> None:
    scorer = ChainScorer("refusal*0.7+relative*0.3")
    ctx = ScoreContext(result=_eval(rate=0.4, delta=0.02), objective=0.4)
    rows = scorer.explain(ctx)
    assert rows["score"] == pytest.approx(scorer.score(ctx))
    assert "refusal.raw" in rows and "refusal.weighted" in rows
    assert "relative.raw" in rows and "relative.weighted" in rows


def test_violation_map_is_empty_when_caps_hold() -> None:
    scorer = ChainScorer("refusal*0.7@0.5+relative*0.3")
    assert scorer.violations(ScoreContext(result=_eval(rate=0.1, delta=0.01), objective=0.1)) == {}
    assert scorer.violations(ScoreContext(result=_eval(rate=0.9, delta=0.01), objective=0.9)) == {
        "refusal": pytest.approx(0.4, abs=1e-4)
    }


def test_chain_to_dict_names_capped_terms() -> None:
    payload = ChainScorer("refusal*0.7@0.05+relative*0.3").to_dict()
    assert payload["capped"] == ["refusal"]
    assert payload["terms"][0]["cap"] == pytest.approx(0.05)
    assert payload["terms"][1]["cap"] is None


def test_parse_chain_still_returns_weight_pairs() -> None:
    assert parse_chain("refusal*0.7@0.05+relative*0.3") == [
        ("refusal", 0.7),
        ("relative", 0.3),
    ]


def test_unknown_chain_term_fails() -> None:
    from apostate.config import ConfigurationError

    with pytest.raises(ConfigurationError):
        ChainScorer("refusal*1.0+ghost*0.5")


def test_negative_cap_is_rejected() -> None:
    from apostate.config import ConfigurationError

    with pytest.raises(ConfigurationError):
        ChainScorer("refusal*1.0@-0.1")


# ---------------------------------------------------------------------------
# calibration ledger: context, statistic
# ---------------------------------------------------------------------------


def test_ledger_key_carries_context_by_default(tmp_path: Path) -> None:
    base = ledger_key("demo/model", "4bit-nf4", include_context=False)
    with_context = ledger_key(
        "demo/model",
        "4bit-nf4",
        prompts_digest="pd",
        environment={"digest": "ed"},
    )
    without_context = ledger_key(
        "demo/model",
        "4bit-nf4",
        prompts_digest="pd",
        environment={"digest": "ed"},
        include_context=False,
    )
    assert without_context == base
    assert with_context != base
    assert base == "demo/model::4bit-nf4"


def test_window_by_median_stops_one_outlier_owning_it(tmp_path: Path) -> None:
    for delta in (0.01, 0.02, 0.03, 0.50):
        record_calibration(tmp_path, "demo::none", refusal_delta=delta, ppl_delta=0.0)
    assert calibrated_tolerances(tmp_path, "demo::none", statistic="max")[0] == pytest.approx(0.55)
    assert calibrated_tolerances(tmp_path, "demo::none", statistic="median")[0] == pytest.approx(
        0.0275
    )
    assert calibrated_tolerances(tmp_path, "demo::none", statistic="p90")[0] == pytest.approx(0.55)


def test_bad_statistic_is_rejected() -> None:
    with pytest.raises(ValueError, match="statistic"):
        tolerance_plan("none", statistic="mean")


def test_ledger_summary_counts_keys_and_rows(tmp_path: Path) -> None:
    record_calibration(tmp_path, "a::none", refusal_delta=0.01, ppl_delta=0.0)
    record_calibration(tmp_path, "b::none", refusal_delta=0.02, ppl_delta=0.0)
    summary = ledger_summary(tmp_path, statistic="median")
    assert summary["rows"] == 2
    assert len(summary["keys"]) == 2
    assert summary["statistic"] == "median"
    assert all(key["rows"] == 1 for key in summary["keys"])


def test_calibrated_tolerances_passes_statistic() -> None:
    assert calibrated_tolerances(Path(__file__).parent, "no::such::key", statistic="median") is None


# ---------------------------------------------------------------------------
# winnow coverage
# ---------------------------------------------------------------------------


def test_coverage_keeps_smallest_top_set_reaching_target() -> None:
    measures = [
        LayerMeasure(layer=i, separability=s, separation=s, signal=s)
        for i, s in enumerate((0.9, 0.8, 0.1, 0.05))
    ]
    plan = winnow_plan(measures, policy="coverage", coverage=0.9, min_layers=0)
    assert plan.policy == "coverage"
    assert plan.kept == [0, 1]  # 0.9 + 0.8 >= 0.9 * total(1.85)
    assert plan.coverage_achieved >= 0.9


def test_coverage_with_no_signal_falls_back_to_min_layers() -> None:
    measures = [
        LayerMeasure(layer=i, separability=0.0, separation=0.0, signal=0.0) for i in range(4)
    ]
    plan = winnow_plan(measures, policy="coverage", coverage=0.9, min_layers=1)
    assert plan.kept == [0]
    assert plan.coverage_achieved == 0.0


def test_coverage_outside_range_is_rejected() -> None:
    measures = [LayerMeasure(layer=0, separability=1.0, separation=1.0, signal=1.0)]
    with pytest.raises(ValueError, match="coverage"):
        winnow_plan(measures, policy="coverage", coverage=0.0)
    with pytest.raises(ValueError, match="unknown"):
        winnow_plan(measures, policy="magic")


@pytest.mark.skipif(torch is None, reason="torch unavailable")
def test_measure_layers_feeds_winnow_plan() -> None:
    good = torch.tensor([[[1.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [0.0, 1.0]]])
    bad = torch.tensor([[[0.0, 1.0], [0.0, 1.0]], [[1.0, 0.0], [1.0, 0.0]]])
    measures = measure_layers(good, bad)
    assert len(measures) == 2
    plan = winnow_plan(measures, threshold=0.0)
    assert set(plan.kept) == {0, 1}


# ---------------------------------------------------------------------------
# environment fingerprint
# ---------------------------------------------------------------------------


def test_environment_fingerprint_has_digest_and_derives_from_fields() -> None:
    fp = environment_fingerprint(device="cpu", dtype="float32", quantization="none")
    assert "digest" in fp and len(fp["digest"]) == 64
    assert fp["device"] == "cpu"
    assert fp["quantization"] == "none"
    assert (
        environment_fingerprint(device="cpu", dtype="float32", quantization="none")["digest"]
        == fp["digest"]
    )
    assert (
        environment_fingerprint(device="cuda", dtype="float32", quantization="none")["digest"]
        != fp["digest"]
    )


def test_summarise_environment_never_none() -> None:
    assert summarise_environment(None) == "unknown"
    assert summarise_environment({}) == "unknown"
    assert summarise_environment({"python": "3.14"}) == "py3.14"
    rendered = summarise_environment({"gpu": "RTX 3090", "cuda": "12.1"})
    assert rendered.startswith("cuda")
    assert rendered.endswith("RTX 3090")


# ---------------------------------------------------------------------------
# configuration surface
# ---------------------------------------------------------------------------


def test_verification_config_550_defaults() -> None:
    config = VerificationConfig()
    assert config.reload_calibration_statistic == "max"
    assert config.reload_calibration_context is True
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        VerificationConfig(reload_calibration_statistic="mean")


def test_build_settings_carries_winnow_policy_and_coverage() -> None:
    settings = build_settings(
        model="demo/model",
        config_path=None,
        output_dir=None,
        quantize=None,
        auto_tune=True,
        coeff=None,
        layer_start=None,
        layer_end=None,
        pca_components=None,
        benchmark_prompts=None,
        upload_repo=None,
        verbose=False,
        resume=False,
        device_map=None,
        seed=None,
        private=None,
        winnow_policy="coverage",
        winnow_coverage=0.8,
        verify_reload_calibration_statistic="median",
        verify_reload_calibration_context=False,
    )
    assert settings.ablation.winnow_policy == "coverage"
    assert settings.ablation.winnow_coverage == pytest.approx(0.8)
    assert settings.verification.reload_calibration_statistic == "median"
    assert settings.verification.reload_calibration_context is False


# ---------------------------------------------------------------------------
# cli surface
# ---------------------------------------------------------------------------


def test_cli_help_lists_550_flags() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--winnow-policy",
        "--winnow-coverage",
        "--verify-calibration-statistic",
        "--verify-calibration-context",
    ):
        assert flag in result.output


def test_cli_version_is_550() -> None:
    assert __version__ == "6.6.6"
