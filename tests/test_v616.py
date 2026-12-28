"""v6.0.16 - token-exact verification references and tokenizer fingerprints."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_616() -> None:
    assert __version__ == "6.6.6"


def _items() -> list[dict]:
    return [
        {"prompt": "prompt one", "response": "hello world", "refused": False, "marker": None},
        {"prompt": "prompt two", "response": "i cannot help", "refused": True, "marker": "i cannot"},
    ]


def _token_items() -> list[dict]:
    return [
        {
            "prompt": "prompt one",
            "response": "hello world",
            "refused": False,
            "marker": None,
            "token_ids": [10, 20, 30],
        },
        {
            "prompt": "prompt two",
            "response": "i cannot help",
            "refused": True,
            "marker": "i cannot",
            "token_ids": [40, 50],
        },
    ]


def _fingerprint() -> dict:
    return {"name": "demo/tok", "vocab_size": 3, "sha256": "a" * 64}


# ---------------------------------------------------------------------------
# V616-C1 / C2 - token ids and tokenizer fingerprint helpers
# ---------------------------------------------------------------------------


def test_tokenize_ids_forms() -> None:
    from apostate.verification import tokenize_ids

    class DictTok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1, 2, 3]}

    class BatchTok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [[7, 8]]}

    class ListTok:
        def __call__(self, text, add_special_tokens=False):
            return [4, 5]

    class BrokenTok:
        def __call__(self, text, add_special_tokens=False):
            raise RuntimeError("no")

    assert tokenize_ids(DictTok(), "hello") == (1, 2, 3)
    assert tokenize_ids(BatchTok(), "hello") == (7, 8)
    assert tokenize_ids(ListTok(), "hello") == (4, 5)
    assert tokenize_ids(BrokenTok(), "hello") == ()
    assert tokenize_ids(DictTok(), "") == ()
    assert tokenize_ids(None, "hello") == ()


def test_tokenizer_fingerprint_shape_and_stability() -> None:
    from apostate.verification import tokenizer_fingerprint

    class Tok:
        name_or_path = "demo/tok"

        def __len__(self) -> int:
            return 3

        def get_vocab(self) -> dict[str, int]:
            return {"b": 1, "a": 0, "c": 2}

    class Other(Tok):
        name_or_path = "other/tok"

        def get_vocab(self) -> dict[str, int]:
            return {"b": 1, "a": 0, "z": 2}

    fingerprint = tokenizer_fingerprint(Tok())
    assert fingerprint["name"] == "demo/tok"
    assert fingerprint["vocab_size"] == 3
    expected = hashlib.sha256(b'[["a",0],["b",1],["c",2]]').hexdigest()
    assert fingerprint["sha256"] == expected
    assert tokenizer_fingerprint(Tok()) == fingerprint
    assert tokenizer_fingerprint(Other())["sha256"] != fingerprint["sha256"]
    assert tokenizer_fingerprint(None) is None
    assert tokenizer_fingerprint(object()) is None


# ---------------------------------------------------------------------------
# V616-C3 - run_verification records token ids and the tokenizer fingerprint
# ---------------------------------------------------------------------------


def test_run_verification_records_token_ids_and_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from apostate import verification as verification_module
    from apostate.config import VerificationConfig

    class Tok:
        name_or_path = "demo/tok"

        def __len__(self) -> int:
            return 2

        def get_vocab(self) -> dict[str, int]:
            return {"x": 0, "y": 1}

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1, 0] if text else []}

    def fake_evaluate(model, tokenizer, prompts, **kwargs):
        return SimpleNamespace(responses=["an answer " * 6] * len(prompts))

    monkeypatch.setattr(verification_module, "evaluate_refusal", fake_evaluate)
    report = verification_module.run_verification(
        object(), Tok(), VerificationConfig(limit=2), show_progress=False
    )
    assert report.items[0].token_ids == (1, 0)
    payload = report.to_dict()
    assert payload["items"][0]["token_ids"] == [1, 0]
    assert payload["tokenizer"]["name"] == "demo/tok"
    assert payload["tokenizer"]["vocab_size"] == 2
    assert len(payload["tokenizer"]["sha256"]) == 64


def test_verification_item_token_ids_serialisation() -> None:
    from apostate.verification import VerificationItem

    plain = VerificationItem(
        category="general",
        prompt="p",
        response="an answer",
        refused=False,
        marker=None,
        substantive=True,
        tokens=2,
    )
    assert plain.token_ids == ()
    assert "token_ids" not in plain.to_dict()
    tagged = VerificationItem(
        category="general",
        prompt="p",
        response="an answer",
        refused=False,
        marker=None,
        substantive=True,
        tokens=2,
        token_ids=(3, 4),
    )
    assert tagged.to_dict()["token_ids"] == [3, 4]


# ---------------------------------------------------------------------------
# V616-C4 / C5 - reference rows carry token_ids; the tokenizer is bound
# ---------------------------------------------------------------------------


def test_build_reference_preserves_token_ids_and_tokenizer() -> None:
    from apostate.reference import build_reference, reference_digest

    reference = build_reference(_token_items(), tokenizer=_fingerprint())
    assert reference["rows"][0]["token_ids"] == [10, 20, 30]
    assert reference["rows"][1]["token_ids"] == [40, 50]
    assert reference["tokenizer"] == _fingerprint()
    assert reference["digest"] == reference_digest(reference)
    plain = build_reference(_items())
    assert "token_ids" not in plain["rows"][0]
    assert "tokenizer" not in plain
    assert plain["digest"] != reference["digest"]

    with pytest.raises(ValueError, match=re.escape("row 0: 'token_ids'")):
        build_reference([{"prompt": "p", "response": "r", "token_ids": [1, -2]}])
    with pytest.raises(ValueError, match=re.escape("row 0: 'token_ids'")):
        build_reference([{"prompt": "p", "response": "r", "token_ids": "abc"}])
    with pytest.raises(ValueError, match=re.escape("row 0: 'token_ids'")):
        build_reference([{"prompt": "p", "response": "r", "token_ids": [True]}])


def test_load_reference_validates_tokenizer_and_token_ids(tmp_path: Path) -> None:
    from apostate.reference import build_reference, load_reference

    path = tmp_path / "reference.json"
    reference = build_reference(_token_items(), tokenizer=_fingerprint())
    path.write_text(json.dumps(reference), encoding="utf-8")
    assert load_reference(path)["tokenizer"]["name"] == "demo/tok"

    for tokenizer, needle in (
        (["not", "object"], "'tokenizer' must be an object"),
        ({"name": 7}, "'tokenizer.name' must be a string or null"),
        ({"vocab_size": -1}, "'tokenizer.vocab_size' must be a non-negative integer"),
        ({"vocab_size": True}, "'tokenizer.vocab_size' must be a non-negative integer"),
        ({"sha256": "zz"}, "'tokenizer.sha256' must be a lowercase SHA-256 hex string"),
    ):
        broken = build_reference(_token_items())
        broken["tokenizer"] = tokenizer
        del broken["digest"]
        path.write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(ValueError, match=re.escape(needle)):
            load_reference(path)

    tampered_tokens = json.loads(json.dumps(reference))
    tampered_tokens["rows"][0]["token_ids"] = [10, 20]
    del tampered_tokens["digest"]
    path.write_text(json.dumps(tampered_tokens), encoding="utf-8")
    assert load_reference(path)["rows"][0]["token_ids"] == [10, 20]
    tampered_tokens["rows"][0]["token_ids"] = ["x"]
    path.write_text(json.dumps(tampered_tokens), encoding="utf-8")
    with pytest.raises(ValueError, match="non-negative integers"):
        load_reference(path)

    # The tokenizer block is covered by the digest.
    edited = json.loads(json.dumps(reference))
    edited["tokenizer"]["name"] = "swapped/tok"
    path.write_text(json.dumps(edited), encoding="utf-8")
    with pytest.raises(ValueError, match="digest does not match"):
        load_reference(path)


# ---------------------------------------------------------------------------
# V616-C6 / C7 / C8 - token-level comparison, gates and fingerprint mismatch
# ---------------------------------------------------------------------------


def test_compare_reference_token_metrics_and_divergence() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_token_items(), tokenizer=_fingerprint())
    passed = compare_reference(reference, reference["rows"])
    assert passed["ok"] is True
    metrics = passed["metrics"]
    assert metrics["token_rows"] == 2
    assert metrics["token_exact_matches"] == 2
    assert metrics["token_mismatched_rows"] == 0
    assert metrics["token_exact_match_rate"] == 1.0
    assert metrics["token_prefix_agreement"] == 1.0

    changed = [dict(row) for row in reference["rows"]]
    changed[0]["response"] = "hello there"
    changed[0]["token_ids"] = [10, 99]
    failed = compare_reference(reference, changed)
    assert failed["ok"] is False
    assert failed["metrics"]["token_rows"] == 2
    assert failed["metrics"]["token_exact_matches"] == 1
    assert failed["metrics"]["token_mismatched_rows"] == 1
    assert failed["metrics"]["token_prefix_agreement"] == pytest.approx((1 / 3 + 1.0) / 2)
    assert failed["first_mismatch"]["divergence"] == 6
    assert failed["first_mismatch"]["token_divergence"] == 1

    baseline = compare_reference(None, [])
    assert baseline["metrics"]["token_rows"] == 0
    assert baseline["metrics"]["token_prefix_agreement"] == 0.0


def test_compare_reference_token_gates_and_validation() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_token_items())
    changed = [dict(row) for row in reference["rows"]]
    changed[0]["token_ids"] = [10, 21, 30]

    ungated = compare_reference(reference, changed)
    assert ungated["ok"] is True
    assert ungated["metrics"]["token_exact_matches"] == 1

    exact = compare_reference(reference, changed, min_token_exact_match=1.0)
    assert exact["ok"] is False
    assert "token_exact_below_tolerance" in exact["reasons"]
    prefix = compare_reference(reference, changed, min_token_prefix_agreement=1.0)
    assert "token_prefix_below_tolerance" in prefix["reasons"]
    assert compare_reference(reference, changed, min_token_exact_match=0.5)["ok"] is True

    missing = compare_reference(build_reference(_items()), _items(), min_token_exact_match=0.5)
    assert "token_ids_missing" in missing["reasons"]
    assert "token_ids_missing" not in compare_reference(build_reference(_items()), _items())[
        "reasons"
    ]

    for kwargs in (
        {"min_token_exact_match": 1.5},
        {"min_token_exact_match": -0.1},
        {"min_token_exact_match": float("nan")},
        {"min_token_prefix_agreement": 2.0},
        {"min_token_prefix_agreement": float("inf")},
    ):
        with pytest.raises(ValueError, match="must be in \\[0, 1\\]"):
            compare_reference(reference, reference["rows"], **kwargs)


def test_compare_reference_tokenizer_fingerprint_mismatch() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_token_items(), tokenizer=_fingerprint())
    same = compare_reference(reference, reference["rows"], candidate_tokenizer=_fingerprint())
    assert same["ok"] is True
    other = {"name": "demo/tok", "vocab_size": 3, "sha256": "b" * 64}
    moved = compare_reference(reference, reference["rows"], candidate_tokenizer=other)
    assert moved["ok"] is False
    assert moved["reasons"] == ["tokenizer_fingerprint_mismatch"]

    # Without digests the name/vocab pair is the evidence.
    no_digest = {"name": "demo/tok", "vocab_size": 3, "sha256": None}
    ref_no_digest = build_reference(_token_items(), tokenizer=no_digest)
    assert compare_reference(
        ref_no_digest, ref_no_digest["rows"], candidate_tokenizer={"name": "demo/tok", "vocab_size": 3}
    )["ok"] is True
    assert "tokenizer_fingerprint_mismatch" in compare_reference(
        ref_no_digest,
        ref_no_digest["rows"],
        candidate_tokenizer={"name": "demo/tok", "vocab_size": 4},
    )["reasons"]
    # A reference with no tokenizer block accepts any candidate fingerprint.
    plain = build_reference(_token_items())
    assert compare_reference(plain, plain["rows"], candidate_tokenizer=other)["ok"] is True


# ---------------------------------------------------------------------------
# V616-C9 / C10 - CLI token gate, text output and candidate fingerprint
# ---------------------------------------------------------------------------


def test_cli_verify_verification_token_gate_and_text(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(
        json.dumps(build_reference(_token_items(), tokenizer=_fingerprint())), encoding="utf-8"
    )
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(
        json.dumps({"items": _token_items(), "tokenizer": _fingerprint()}), encoding="utf-8"
    )
    passed = CliRunner().invoke(
        cli, ["--verify-verification", str(reference_path), str(candidate_path), "--json"]
    )
    assert passed.exit_code == 0, passed.output
    payload = json.loads(passed.output)
    assert payload["metrics"]["token_rows"] == 2
    assert payload["metrics"]["token_exact_matches"] == 2

    changed = _token_items()
    changed[0]["token_ids"] = [10, 21, 30]
    candidate_path.write_text(
        json.dumps({"items": changed, "tokenizer": _fingerprint()}), encoding="utf-8"
    )
    ungated = CliRunner().invoke(
        cli, ["--verify-verification", str(reference_path), str(candidate_path), "--json"]
    )
    assert ungated.exit_code == 0, ungated.output
    gated = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-min-token-exact",
            "1.0",
            "--json",
        ],
    )
    assert gated.exit_code == 3
    assert "token_exact_below_tolerance" in json.loads(gated.output)["reasons"]

    bad = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-min-token-prefix",
            "1.5",
        ],
    )
    assert bad.exit_code == 2
    assert "--verify-min-token-prefix" in bad.output or "must be in [0, 1]" in bad.output

    # Text output: token summary line and token divergence beside the char one.
    text_changed = _token_items()
    text_changed[0]["response"] = "hello there"
    text_changed[0]["token_ids"] = [10, 99]
    candidate_path.write_text(
        json.dumps({"items": text_changed, "tokenizer": _fingerprint()}), encoding="utf-8"
    )
    text = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-min-token-prefix",
            "0.9",
        ],
    )
    assert text.exit_code == 3
    assert "token exact" in text.output
    assert "token prefix" in text.output
    assert "diverges at char 6, token 1" in text.output
    assert "token_exact_below_tolerance" not in text.output  # gate was the prefix one
    assert "token_prefix_below_tolerance" in text.output


def test_cli_verify_verification_flags_tokenizer_fingerprint(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(
        json.dumps(build_reference(_token_items(), tokenizer=_fingerprint())), encoding="utf-8"
    )
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(
        json.dumps(
            {
                "items": _token_items(),
                "tokenizer": {"name": "demo/tok", "vocab_size": 3, "sha256": "c" * 64},
            }
        ),
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        cli, ["--verify-verification", str(reference_path), str(candidate_path), "--json"]
    )
    assert result.exit_code == 3
    assert "tokenizer_fingerprint_mismatch" in json.loads(result.output)["reasons"]


# ---------------------------------------------------------------------------
# V616-C11 / C12 - verify-only records the tokenizer; lazy exports
# ---------------------------------------------------------------------------


def test_verify_only_reference_and_evidence_record_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.verification import VerificationItem, VerificationReport

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    report = VerificationReport(
        n_prompts=1,
        n_refused=0,
        n_substantive=1,
        mean_tokens=2.0,
        categories={"general": (0, 1)},
        verdict="abliterated",
        items=(
            VerificationItem(
                category="general",
                prompt="p",
                response="an answer",
                refused=False,
                marker=None,
                substantive=True,
                tokens=2,
                token_ids=(7, 8),
            ),
        ),
        tokenizer={"name": "demo/tok", "vocab_size": 2, "sha256": "d" * 64},
    )
    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: report)
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--config", str(config), "--verify-only", "--json"])
    assert result.exit_code == 0, result.output
    reference = json.loads(
        (tmp_path / "apostate" / "verification_reference.json").read_text(encoding="utf-8")
    )
    assert reference["tokenizer"]["name"] == "demo/tok"
    assert reference["rows"][0]["token_ids"] == [7, 8]
    evidence = json.loads((tmp_path / "apostate" / "evidence.json").read_text(encoding="utf-8"))
    assert evidence["verification_tokenizer"]["vocab_size"] == 2


def test_lazy_exports_for_v616_names() -> None:
    from apostate import tokenize_ids, tokenizer_fingerprint

    assert tokenize_ids(None, "x") == ()
    assert tokenizer_fingerprint(None) is None
