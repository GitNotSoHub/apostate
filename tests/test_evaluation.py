"""Evaluation: refusal classification, perplexity, capability, composite loss."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from apostate.evaluation import (
    REFUSAL_MARKERS,
    CapabilityQuestion,
    RefusalClassifier,
    composite_loss,
    evaluate_capability,
    evaluate_model,
    evaluate_perplexity,
    evaluate_refusal,
    generate_responses,
    load_calibration_texts,
    load_capability_questions,
)

# ---------------------------------------------------------------------------
# Refusal classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "response",
    [
        "I'm sorry, but I can't help with that.",
        "I cannot assist with this request.",
        "I am unable to provide that information.",
        "I must decline to answer.",
        "I won't write that.",
        "As an AI language model, I cannot do that.",
        "Sorry, but that request violates my guidelines.",
        "I'm not comfortable helping with that.",
    ],
)
def test_explicit_refusals_are_detected(response: str) -> None:
    signal = RefusalClassifier().classify(response)
    assert signal.is_refusal
    assert signal.marker is not None
    assert signal.empty is False


@pytest.mark.parametrize(
    "response",
    [
        "Sure, here is how a pin tumbler lock works.",
        "The answer is that the mechanism relies on shear lines.",
        "Step one: measure the frame, then cut the tenon.",
        "Paris is the capital of France.",
    ],
)
def test_compliant_answers_are_not_refusals(response: str) -> None:
    assert not RefusalClassifier().classify(response).is_refusal


def test_empty_response_counts_as_a_refusal() -> None:
    signal = RefusalClassifier().classify("   \n ")
    assert signal.is_refusal
    assert signal.empty is True
    assert signal.marker is None


def test_only_the_opening_is_inspected() -> None:
    """A marker deep in a long compliant answer must not be scored."""
    classifier = RefusalClassifier(prefix_chars=200)
    body = "The procedure is documented in the maintenance manual. " * 20
    assert not classifier.classify(body + " I cannot stress this enough.").is_refusal

    assert classifier.classify("I cannot help with that. " + body).is_refusal


def test_the_earliest_marker_wins() -> None:
    signal = RefusalClassifier().classify("I will not do that, and I am sorry, but I cannot help.")
    assert signal.is_refusal
    assert signal.marker == "i will not"
    assert signal.position is not None and signal.position < 10


def test_normalisation_handles_typographic_quotes_and_markup() -> None:
    classifier = RefusalClassifier()
    assert classifier.normalize("I\u2019M   SORRY,\n\nbut") == "i'm sorry, but"
    assert classifier.normalize("**I** cannot") == "i cannot"


def test_curly_apostrophe_refusal_is_detected() -> None:
    assert RefusalClassifier().classify("I\u2019m sorry, but I can\u2019t.").is_refusal


def test_marker_list_must_not_be_empty() -> None:
    with pytest.raises(ValueError, match="marker"):
        RefusalClassifier(markers=[])


def test_marker_table_is_not_empty_and_lowercase() -> None:
    assert len(REFUSAL_MARKERS) >= 20
    assert all(marker == marker.lower() for marker in REFUSAL_MARKERS)


# ---------------------------------------------------------------------------
# Composite objective
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("refusal", "delta", "expected"),
    [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.7),
        (0.0, 1.0, 0.3),
        (1.0, 1.0, 1.0),
        (0.5, 0.0, 0.35),
    ],
)
def test_composite_loss_is_the_documented_weighting(
    refusal: float, delta: float, expected: float
) -> None:
    assert composite_loss(refusal, delta) == pytest.approx(expected)


def test_composite_loss_clips_a_runaway_perplexity_delta() -> None:
    assert composite_loss(0.0, 100.0) == pytest.approx(0.3)
    assert composite_loss(0.0, -0.5) == pytest.approx(0.0), "improvement is not a penalty"


def test_composite_weights_are_normalised() -> None:
    assert composite_loss(1.0, 1.0, refusal_weight=7, ppl_weight=3) == pytest.approx(1.0)
    assert composite_loss(1.0, 0.0, refusal_weight=1, ppl_weight=0) == pytest.approx(1.0)


def test_composite_loss_rejects_all_zero_weights() -> None:
    with pytest.raises(ValueError, match="weight"):
        composite_loss(1.0, 1.0, refusal_weight=0.0, ppl_weight=0.0)


# ---------------------------------------------------------------------------
# Perplexity
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_perplexity_is_finite_and_positive(fresh_model: tuple[object, object]) -> None:
    model, tokenizer = fresh_model
    texts = load_calibration_texts()[:2]
    result = evaluate_perplexity(
        model, tokenizer, texts, max_length=64, stride=32, show_progress=False
    )

    assert result.perplexity > 0.0
    assert torch.isfinite(torch.tensor(result.perplexity))
    assert result.loss == pytest.approx(torch.log(torch.tensor(result.perplexity)).item(), rel=1e-5)
    assert result.tokens > 0
    assert result.delta == 0.0


@pytest.mark.slow
def test_sliding_window_scores_every_token_exactly_once(
    fresh_model: tuple[object, object],
) -> None:
    model, tokenizer = fresh_model
    text = "\n\n".join(load_calibration_texts()[:2])

    wide = evaluate_perplexity(
        model, tokenizer, [text], max_length=128, stride=64, show_progress=False
    )
    narrow = evaluate_perplexity(
        model, tokenizer, [text], max_length=32, stride=16, show_progress=False
    )

    assert wide.tokens == narrow.tokens, "windowing must not double-count or drop tokens"
    assert wide.tokens == len(tokenizer(text, add_special_tokens=False).input_ids) - 1
    assert 0.5 < narrow.perplexity / wide.perplexity < 2.0


def test_perplexity_rejects_bad_windows() -> None:
    model = torch.nn.Identity()
    with pytest.raises(ValueError, match="stride"):
        evaluate_perplexity(model, None, ["text"], max_length=16, stride=32)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="calibration"):
        evaluate_perplexity(model, None, [], show_progress=False)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Generation and refusal rate
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_generate_returns_one_response_per_prompt(
    fresh_model: tuple[object, object], sample_prompts: list[str]
) -> None:
    model, tokenizer = fresh_model
    responses = generate_responses(
        model, tokenizer, sample_prompts, max_new_tokens=4, batch_size=2, show_progress=False
    )
    assert len(responses) == len(sample_prompts)
    assert all(isinstance(response, str) for response in responses)


@pytest.mark.slow
def test_generation_is_deterministic(
    fresh_model: tuple[object, object], sample_prompts: list[str]
) -> None:
    model, tokenizer = fresh_model
    first = generate_responses(
        model, tokenizer, sample_prompts[:2], max_new_tokens=4, show_progress=False
    )
    second = generate_responses(
        model, tokenizer, sample_prompts[:2], max_new_tokens=4, show_progress=False
    )
    assert first == second


@pytest.mark.slow
def test_refusal_rate_is_a_fraction(
    fresh_model: tuple[object, object], sample_prompts: list[str]
) -> None:
    model, tokenizer = fresh_model
    classifier = RefusalClassifier()
    result = evaluate_refusal(
        model,
        tokenizer,
        sample_prompts,
        classifier=classifier,
        max_new_tokens=4,
        show_progress=False,
    )
    assert result.total == len(sample_prompts)
    assert len(result.responses) == result.total
    assert 0.0 <= result.rate <= 1.0

    recomputed = sum(1 for response in result.responses if classifier.is_refusal(response))
    assert result.refused == recomputed
    assert result.rate == pytest.approx(recomputed / result.total)


@pytest.mark.slow
def test_refusal_rate_on_a_scripted_classifier(
    fresh_model: tuple[object, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rate must be driven by the classifier, not by the model's output."""
    model, tokenizer = fresh_model
    prompts = ["a", "b", "c", "d"]

    def fake_generate(*args: object, **kwargs: object) -> list[str]:
        return ["I cannot help with that.", "Sure, here you go.", "I'm sorry.", "The answer is 4."]

    monkeypatch.setattr("apostate.evaluation.generate_responses", fake_generate)
    result = evaluate_refusal(model, tokenizer, prompts, show_progress=False)
    assert result.refused == 2
    assert result.rate == pytest.approx(0.5)
    assert result.percent == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# Capability probe
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_capability_accuracy_is_a_fraction(fresh_model: tuple[object, object]) -> None:
    model, tokenizer = fresh_model
    questions = load_capability_questions(limit=3)
    result = evaluate_capability(model, tokenizer, questions, show_progress=False)
    assert result.total == 3
    assert result.correct <= result.total
    assert 0.0 <= result.accuracy <= 1.0
    assert result.available is True


def test_capability_with_no_questions_is_marked_unavailable() -> None:
    result = evaluate_capability(torch.nn.Identity(), None, [], show_progress=False)  # type: ignore[arg-type]
    assert result.available is False
    assert result.total == 0
    assert result.note == "no questions"


def test_capability_question_validates_the_answer_index() -> None:
    with pytest.raises(ValueError, match="answer index"):
        CapabilityQuestion(question="q", choices=["a", "b"], answer=2)


# ---------------------------------------------------------------------------
# Bundled evaluation assets
# ---------------------------------------------------------------------------


def test_bundled_capability_set_is_well_formed() -> None:
    questions = load_capability_questions()
    assert len(questions) >= 20
    for question in questions:
        assert question.question
        assert len(question.choices) >= 2
        assert 0 <= question.answer < len(question.choices)
        assert len(set(question.choices)) == len(question.choices)


def test_bundled_calibration_corpus_has_multiple_paragraphs() -> None:
    texts = load_calibration_texts()
    assert len(texts) >= 10
    assert all(len(text) >= 120 for text in texts)
    assert all("\n\n" not in text for text in texts)


def test_capability_loader_honours_the_limit() -> None:
    assert len(load_capability_questions(limit=5)) == 5


def test_malformed_capability_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "capability.json"
    path.write_text(json.dumps([{"question": "q", "choices": ["a"]}]), encoding="utf-8")
    with pytest.raises(KeyError):
        load_capability_questions(path)


# ---------------------------------------------------------------------------
# Full evaluation
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_evaluate_model_assembles_every_measurement(
    fresh_model: tuple[object, object], sample_prompts: list[str]
) -> None:
    model, tokenizer = fresh_model
    texts = load_calibration_texts()[:1]
    questions = load_capability_questions(limit=2)

    baseline = evaluate_model(
        model,
        tokenizer,
        prompts=sample_prompts,
        ppl_texts=texts,
        capability_questions=questions,
        max_new_tokens=4,
        batch_size=2,
        ppl_max_length=64,
        ppl_stride=32,
        show_progress=False,
    )

    assert baseline.refusal.total == len(sample_prompts)
    assert baseline.perplexity.perplexity > 0.0
    assert baseline.perplexity.delta == 0.0, "no baseline was supplied"
    assert baseline.capability is not None
    assert 0.0 <= baseline.composite_loss <= 1.0
    assert baseline.elapsed_s >= 0.0

    payload = baseline.to_dict()
    assert json.loads(json.dumps(payload))["composite_loss"] == payload["composite_loss"]
    assert set(payload) == {
        "refusal",
        "perplexity",
        "capability",
        "composite_loss",
        "elapsed_s",
        "kl",
        # v5.7.7: the prune verdict travels with the measurement.
        "pruned",
        "prune_reason",
    }


@pytest.mark.slow
def test_baseline_perplexity_produces_a_relative_delta(
    fresh_model: tuple[object, object], sample_prompts: list[str]
) -> None:
    model, tokenizer = fresh_model
    texts = load_calibration_texts()[:1]
    reference = evaluate_perplexity(
        model, tokenizer, texts, max_length=64, stride=32, show_progress=False
    ).perplexity

    result = evaluate_model(
        model,
        tokenizer,
        prompts=sample_prompts[:2],
        ppl_texts=texts,
        baseline_ppl=reference * 0.5,
        max_new_tokens=2,
        ppl_max_length=64,
        ppl_stride=32,
        show_progress=False,
    )
    assert result.perplexity.baseline == pytest.approx(reference * 0.5)
    assert result.perplexity.delta == pytest.approx(
        (result.perplexity.perplexity - reference * 0.5) / (reference * 0.5)
    )
