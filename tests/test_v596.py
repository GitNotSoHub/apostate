"""v5.9.6 - the document the writer writes, and paired comparisons."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__, bench


def _payload(tpe: float, multivariate: float | None = None) -> dict[str, object]:
    proposers: dict[str, dict[str, float]] = {"tpe": {"median": tpe}}
    if multivariate is not None:
        proposers["tpe-multivariate"] = {"median": multivariate}
    return {
        "surface": "paraboloid",
        "dimension": 2,
        "budget": 4,
        "seeds": 2,
        "note": "fixture",
        "proposers": proposers,
    }


def _document(payloads: list[dict[str, object]]) -> dict[str, object]:
    return {
        "environment": {"system": "A", "machine": "m", "implementation": "cpython"},
        "payloads": payloads,
    }


def test_version_is_596() -> None:
    assert __version__ == "6.6.6"


def test_an_indented_document_reads_back(tmp_path: Path) -> None:
    path = tmp_path / "doc.json"
    path.write_text(json.dumps(_document([_payload(0.10)]), indent=2) + "\n", encoding="utf-8")
    documents = bench.read_bench_documents(path)
    assert len(documents) == 1
    assert documents[0]["payloads"][0]["surface"] == "paraboloid"
    assert bench.summarise_ledger(path)["runs"] == 1


def test_an_array_of_documents_reads_as_runs(tmp_path: Path) -> None:
    path = tmp_path / "array.json"
    path.write_text(
        json.dumps([_document([_payload(0.1)]), _document([_payload(0.2)])]),
        encoding="utf-8",
    )
    summary = bench.summarise_ledger(path)
    assert summary["runs"] == 2
    assert summary["rows"][0]["runs"] == 2


def test_a_broken_line_names_the_line(tmp_path: Path) -> None:
    path = tmp_path / "broken.jsonl"
    path.write_text('{"payloads": []}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"broken\.jsonl: line 2"):
        bench.read_bench_documents(path)


def test_the_sign_test_is_exact() -> None:
    result = bench.sign_test([-1.0] * 10)
    assert result["wins"] == 10
    assert result["p"] == pytest.approx(2.0 / 1024.0)


def test_ties_carry_no_direction() -> None:
    result = bench.sign_test([-0.5, 0.0, 0.0])
    assert result["pairs"] == 1
    assert result["ties"] == 2
    assert result["p"] == pytest.approx(1.0)


def test_a_sign_test_needs_a_pair() -> None:
    with pytest.raises(ValueError, match="at least one difference"):
        bench.sign_test([])


def test_holm_is_monotone_and_capped() -> None:
    assert bench.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert bench.holm_adjust([0.9, 0.9]) == pytest.approx([1.0, 1.0])


def test_holm_refuses_impossible_values() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        bench.holm_adjust([0.5, 1.5])


def test_comparisons_pair_the_same_runs(tmp_path: Path) -> None:
    ledger = tmp_path / "l.jsonl"
    for _ in range(6):
        bench.append_runs(ledger, [_payload(0.20, 0.10)])
    summary = bench.summarise_ledger(ledger)
    assert len(summary["comparisons"]) == 1
    row = summary["comparisons"][0]
    assert (row["reference"], row["candidate"]) == ("tpe", "tpe-multivariate")
    assert row["pairs"] == 6
    assert row["wins"] == 6
    assert row["shift"] == pytest.approx(-0.10)
    assert row["p"] == pytest.approx(2.0 / 64.0)
    assert row["significant"] is True


def test_one_proposer_has_nothing_to_compare(tmp_path: Path) -> None:
    ledger = tmp_path / "l.jsonl"
    bench.append_runs(ledger, [_payload(0.10)])
    assert bench.summarise_ledger(ledger)["comparisons"] == []


def test_several_ledgers_read_as_one(tmp_path: Path) -> None:
    first = tmp_path / "a.jsonl"
    second = tmp_path / "b.jsonl"
    bench.append_runs(first, [_payload(0.10)])
    bench.append_runs(second, [_payload(0.20)])
    summary = bench.summarise_ledger([first, second])
    assert summary["runs"] == 2
    assert summary["rows"][0]["runs"] == 2


def test_the_cli_accepts_repeated_summaries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = tmp_path / "a.jsonl"
    second = tmp_path / "b.jsonl"
    bench.append_runs(first, [_payload(0.20, 0.10)])
    bench.append_runs(second, [_payload(0.20, 0.10)])
    code = bench.main(["--ledger-summary", str(first), "--ledger-summary", str(second)])
    assert code == 0
    printed = capsys.readouterr().out
    assert "2 run(s)" in printed
    assert "compare" in printed
