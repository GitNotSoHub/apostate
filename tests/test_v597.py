"""v5.9.7 - the ledger orders itself by the stamps it writes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from apostate import __version__, bench

_ENV = {"system": "A", "machine": "m", "implementation": "cpython"}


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


def _document(
    payloads: list[dict[str, object]], created: str | None = None, **extra: object
) -> dict[str, object]:
    document: dict[str, object] = {"environment": _ENV, "payloads": payloads}
    if created is not None:
        document["created_at"] = created
    document.update(extra)
    return document


def _write(path: Path, documents: list[dict[str, object]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(document) for document in documents) + "\n",
        encoding="utf-8",
    )
    return path


def test_version_is_597() -> None:
    assert __version__ == "6.6.6"


def test_merged_ledgers_follow_the_clock_not_the_path_order(tmp_path: Path) -> None:
    newer = _write(tmp_path / "newer.jsonl", [_document([_payload(0.10)], "2026-02-01T00:00:00Z")])
    older = _write(tmp_path / "older.jsonl", [_document([_payload(0.30)], "2026-01-01T00:00:00Z")])
    row = bench.summarise_ledger([newer, older])["rows"][0]
    assert row["ordered"] is True
    assert row["first_at"] == "2026-01-01T00:00:00Z"
    assert row["last_at"] == "2026-02-01T00:00:00Z"
    assert row["trend"] == pytest.approx((0.10 - 0.30) / 0.30)


def test_identical_stamps_keep_the_file_order(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "same.jsonl",
        [
            _document([_payload(0.10)], "2026-01-01T00:00:00Z"),
            _document([_payload(0.20)], "2026-01-01T00:00:00Z"),
        ],
    )
    row = bench.summarise_ledger(path)["rows"][0]
    assert row["ordered"] is True
    assert row["trend"] == pytest.approx(1.0)


def test_a_missing_stamp_is_reported_not_invented(tmp_path: Path) -> None:
    path = _write(tmp_path / "plain.jsonl", [_document([_payload(0.10)])])
    row = bench.summarise_ledger(path)["rows"][0]
    assert row["ordered"] is False
    assert row["first_at"] is None
    assert row["last_at"] is None


def test_an_unparseable_stamp_does_not_take_the_summary_down(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "bad.jsonl",
        [_document([_payload(0.10)], "not a date"), _document([_payload(0.20)], "also not")],
    )
    row = bench.summarise_ledger(path)["rows"][0]
    assert row["runs"] == 2
    assert row["ordered"] is False


def test_naive_and_aware_stamps_still_order(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "mixed.jsonl",
        [
            _document([_payload(0.10)], "2026-01-02T00:00:00"),
            _document([_payload(0.20)], "2026-01-01T00:00:00Z"),
        ],
    )
    row = bench.summarise_ledger(path)["rows"][0]
    assert row["ordered"] is True
    assert row["trend"] == pytest.approx((0.10 - 0.20) / 0.20)


def test_the_writer_stamps_microseconds(tmp_path: Path) -> None:
    ledger = tmp_path / "l.jsonl"
    bench.append_runs(ledger, [_payload(0.10)])
    line = json.loads(ledger.read_text(encoding="utf-8").splitlines()[0])
    assert "." in line["created_at"]
    assert line["created_at"].endswith("+00:00")


def test_reordering_keeps_the_pairs_aligned(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "paired.jsonl",
        [
            _document([_payload(0.20, 0.10)], "2026-01-03T00:00:00Z"),
            _document([_payload(0.20, 0.10)], "2026-01-01T00:00:00Z"),
            _document([_payload(0.20, 0.10)], "2026-01-02T00:00:00Z"),
        ],
    )
    comparison = bench.summarise_ledger(path)["comparisons"][0]
    assert comparison["pairs"] == 3
    assert comparison["wins"] == 3
    assert comparison["shift"] == pytest.approx(-0.10)


def test_the_cli_marks_an_unordered_series(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "doc.json"
    path.write_text(json.dumps({"payloads": [_payload(0.10)]}), encoding="utf-8")
    assert bench.main(["--ledger-summary", str(path)]) == 0
    assert "unordered" in capsys.readouterr().out


def test_provenance_survives_a_missing_archive(tmp_path: Path) -> None:
    from apostate.evidence import build_provenance

    missing = tmp_path / "gone.npz"
    block = build_provenance(prompts=["a"], subspace_path=missing, seed=7)
    assert block["subspace"] == str(missing)
    assert block["subspace_digest"] is None
    assert block["seed"] == 7


def test_provenance_digests_the_basis_it_holds() -> None:
    import torch
    from apostate.evidence import build_provenance
    from apostate.subspace import subspace_digest_of

    class Basis:
        directions = torch.zeros(2, 3, 2)
        weights = torch.ones(2)
        explained_variance = torch.ones(2)
        stability = None

    block = build_provenance(subspace=Basis())
    assert block["subspace_digest"] == subspace_digest_of(Basis())
    assert block["subspace_digest"] is not None
