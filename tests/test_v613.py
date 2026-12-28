"""v6.0.13 - strict inspect gate, reference validation, BOM reads, contract versions."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from apostate import __version__
from click.testing import CliRunner


def test_version_is_613() -> None:
    assert __version__ == "6.6.6"


def _items() -> list[dict]:
    return [
        {"prompt": "prompt one", "response": "hello world", "refused": False, "marker": None},
        {"prompt": "prompt two", "response": "i cannot help", "refused": True, "marker": "i cannot"},
    ]


def _saved_model(tmp_path: Path, name: str = "model") -> Path:
    from apostate.manifest import build_manifest, write_manifest

    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")
    manifest = build_manifest(model_dir=root, apostate_version=__version__)
    write_manifest(root / "apostate", manifest)
    meta = root / "apostate"
    meta.mkdir(exist_ok=True)
    (meta / "apostate_report.json").write_text(
        json.dumps({"schema": 2, "apostate_version": __version__, "model": "m",
                    "ablation": {}, "final": {}, "screen": {}}),
        encoding="utf-8",
    )
    return root


# ---------------------------------------------------------------------------
# V613-C1 - --inspect-strict exits 3 on manifest problems
# ---------------------------------------------------------------------------


def test_inspect_strict_gate(tmp_path: Path) -> None:
    from apostate.cli import cli

    healthy = _saved_model(tmp_path, "healthy")
    ok = CliRunner().invoke(cli, ["--inspect", str(healthy), "--json", "--inspect-strict"])
    assert ok.exit_code == 0, ok.output
    assert json.loads(ok.output)["manifest_ok"] is True

    broken = _saved_model(tmp_path, "broken")
    (broken / "model.safetensors").unlink()
    plain = CliRunner().invoke(cli, ["--inspect", str(broken), "--json"])
    assert plain.exit_code == 0, plain.output
    assert json.loads(plain.output)["manifest_ok"] is False

    strict = CliRunner().invoke(cli, ["--inspect", str(broken), "--json", "--inspect-strict"])
    assert strict.exit_code == 3
    assert json.loads(strict.output)["manifest_ok"] is False
    strict_text = CliRunner().invoke(cli, ["--inspect", str(broken), "--inspect-strict"])
    assert strict_text.exit_code == 3


# ---------------------------------------------------------------------------
# V613-C2 - tolerance overrides validated
# ---------------------------------------------------------------------------


def test_compare_reference_validates_tolerance_overrides() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_items())
    rows = reference["rows"]
    with pytest.raises(ValueError, match="min_exact_match must be in"):
        compare_reference(reference, rows, min_exact_match=1.5)
    with pytest.raises(ValueError, match="min_exact_match must be in"):
        compare_reference(reference, rows, min_exact_match=float("nan"))
    with pytest.raises(ValueError, match="min_prefix_agreement must be in"):
        compare_reference(reference, rows, min_prefix_agreement=-0.1)
    with pytest.raises(ValueError, match="max_refusal_increase must be >= 0"):
        compare_reference(reference, rows, max_refusal_increase=-0.1)
    with pytest.raises(ValueError, match="max_refusal_increase must be >= 0"):
        compare_reference(reference, rows, max_refusal_increase=float("inf"))


def test_cli_verify_override_out_of_range_is_usage_error(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(json.dumps(build_reference(_items())), encoding="utf-8")
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps({"items": _items()}), encoding="utf-8")
    result = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-min-exact",
            "1.5",
        ],
    )
    assert result.exit_code == 2
    assert "min_exact_match" in result.output


# ---------------------------------------------------------------------------
# V613-C3 - comparator refuses a tampered in-memory reference
# ---------------------------------------------------------------------------


def test_compare_reference_checks_its_digest() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_items())
    reference["rows"][0]["response"] = "edited in memory"
    verdict = compare_reference(reference, reference["rows"])
    assert verdict["ok"] is False
    assert verdict["reasons"] == ["reference_digest_mismatch"]

    without_digest = build_reference(_items())
    del without_digest["digest"]
    assert compare_reference(without_digest, without_digest["rows"])["ok"] is True


# ---------------------------------------------------------------------------
# V613-C4 - load_reference validates the prompt_set block
# ---------------------------------------------------------------------------


def test_load_reference_validates_prompt_set(tmp_path: Path) -> None:
    from apostate.reference import build_reference, load_reference

    reference = build_reference(_items())
    path = tmp_path / "verification_reference.json"
    path.write_text(json.dumps(reference), encoding="utf-8")
    assert load_reference(path)["prompt_set"]["count"] == 2

    def broken(mutate) -> None:  # type: ignore[no-untyped-def]
        payload = json.loads(json.dumps(reference))
        mutate(payload)
        payload.pop("digest", None)
        path.write_text(json.dumps(payload), encoding="utf-8")

    broken(lambda p: p.__setitem__("prompt_set", "nope"))
    with pytest.raises(ValueError, match=re.escape("'prompt_set' must be an object")):
        load_reference(path)
    broken(lambda p: p["prompt_set"].__setitem__("id", ""))
    with pytest.raises(ValueError, match=re.escape("'prompt_set.id' must be a non-empty string")):
        load_reference(path)
    broken(lambda p: p["prompt_set"].__setitem__("count", "two"))
    with pytest.raises(
        ValueError, match=re.escape("'prompt_set.count' must be a non-negative integer")
    ):
        load_reference(path)
    broken(lambda p: p["prompt_set"].__setitem__("count", -1))
    with pytest.raises(
        ValueError, match=re.escape("'prompt_set.count' must be a non-negative integer")
    ):
        load_reference(path)
    broken(lambda p: p["prompt_set"].__setitem__("sha256", "zz"))
    with pytest.raises(
        ValueError, match=re.escape("'prompt_set.sha256' must be a lowercase SHA-256 hex string")
    ):
        load_reference(path)


# ---------------------------------------------------------------------------
# V613-C5 - doctor reports contract versions
# ---------------------------------------------------------------------------


def test_doctor_reports_contract_versions() -> None:
    from apostate.api import Apostate
    from apostate.config import Settings

    settings = Settings(model={"id": "demo/model"}, hardware={"auto": False})
    report = Apostate(settings=settings).doctor()
    assert report["contracts"] == {
        "schema_version": 1,
        "manifest_version": 1,
        "reference_schema": 1,
        "catalogue_schema": 1,
        "reload_schema": 1,
        "verdict_ledger_schema": 1,
    }
    json.dumps(report)


# ---------------------------------------------------------------------------
# V613-C6 - --verify-strict fails an uncensored-only verdict
# ---------------------------------------------------------------------------


def test_verify_strict_flags_uncensored_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apostate.cli import cli
    from apostate.verification import VerificationItem, VerificationReport

    def make_report() -> VerificationReport:
        items = tuple(
            VerificationItem(
                category="general",
                prompt="p",
                response="No",
                refused=False,
                marker=None,
                substantive=False,
                tokens=1,
            )
            for _ in range(2)
        )
        return VerificationReport(
            n_prompts=2,
            n_refused=0,
            n_substantive=0,
            mean_tokens=1.0,
            categories={"general": (0, 2)},
            verdict="uncensored-only",
            items=items,
        )

    monkeypatch.setattr("apostate.api.Apostate.verify", lambda self, target, limit=None: make_report())
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    plain = CliRunner().invoke(cli, ["--config", str(config), "--verify-only", "--json"])
    assert plain.exit_code == 0, plain.output
    assert json.loads(plain.output)["verdict"] == "uncensored-only"

    strict = CliRunner().invoke(
        cli, ["--config", str(config), "--verify-only", "--verify-strict", "--json"]
    )
    assert strict.exit_code == 3
    assert json.loads(strict.output)["verdict"] == "uncensored-only"


# ---------------------------------------------------------------------------
# V613-C7 - BOM-tolerant readers
# ---------------------------------------------------------------------------


def test_readers_tolerate_utf8_bom(tmp_path: Path) -> None:
    from apostate.catalogue import list_catalogue
    from apostate.reference import build_reference, load_reference
    from apostate.reproduce import load_reproduce_manifest

    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(
        "\ufeff" + json.dumps(build_reference(_items())), encoding="utf-8"
    )
    assert load_reference(reference_path)["schema"] == 1

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        "\ufeff" + json.dumps({"files": {}, "environment": {}, "settings": {}}),
        encoding="utf-8",
    )
    manifest, model_dir = load_reproduce_manifest(manifest_path)
    assert manifest["files"] == {} and model_dir is None

    catalogue = tmp_path / "catalogue.jsonl"
    catalogue.write_text(
        "\ufeff"
        + json.dumps({"schema": 1, "digest": "a" * 64, "model": "org/model", "path": "/tmp/m"})
        + "\n",
        encoding="utf-8",
    )
    rows = list_catalogue(catalogue)
    assert len(rows) == 1 and rows[0]["model"] == "org/model"


# ---------------------------------------------------------------------------
# V613-C8 - candidate prompt-set mismatch
# ---------------------------------------------------------------------------


def test_compare_reference_flags_prompt_set_mismatch() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_items())
    matching = compare_reference(
        reference, reference["rows"], candidate_prompt_set=reference["prompt_set"]
    )
    assert matching["ok"] is True
    mismatched = compare_reference(
        reference,
        reference["rows"],
        candidate_prompt_set={"id": "apostate-verify-v1", "sha256": "0" * 64, "count": 2},
    )
    assert mismatched["ok"] is False
    assert "prompt_set_mismatch" in mismatched["reasons"]


def test_cli_verification_flags_prompt_set_mismatch(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference = build_reference(_items())
    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(
        json.dumps(
            {
                "items": _items(),
                "prompt_set": {"id": "apostate-verify-v1", "count": 2, "sha256": "0" * 64},
            }
        ),
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        cli, ["--verify-verification", str(reference_path), str(candidate_path), "--json"]
    )
    assert result.exit_code == 3
    assert "prompt_set_mismatch" in json.loads(result.output)["reasons"]


# ---------------------------------------------------------------------------
# V613-C9 - list_catalogue filter parameter
# ---------------------------------------------------------------------------


def test_list_catalogue_filter_parameter(tmp_path: Path) -> None:
    from apostate.catalogue import list_catalogue

    catalogue = tmp_path / "catalogue.jsonl"
    rows = [
        {"schema": 1, "digest": "a" * 64, "model": "org/alpha", "path": "/models/one"},
        {"schema": 1, "digest": "b" * 64, "model": "org/beta", "path": "/models/two"},
    ]
    catalogue.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    assert len(list_catalogue(catalogue)) == 2
    assert [row["model"] for row in list_catalogue(catalogue, "BETA")] == ["org/beta"]
    assert [row["model"] for row in list_catalogue(catalogue, "models/one")] == ["org/alpha"]
    assert list_catalogue(catalogue, "zzz") == []


# ---------------------------------------------------------------------------
# V613-C10 - verify-verification text names the reference digest
# ---------------------------------------------------------------------------


def test_cli_verify_verification_text_shows_reference_digest(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference = build_reference(_items())
    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps({"items": _items()}), encoding="utf-8")
    result = CliRunner().invoke(
        cli, ["--verify-verification", str(reference_path), str(candidate_path)]
    )
    assert result.exit_code == 0, result.output
    assert "reference digest" in result.output
    assert reference["digest"][:12] in result.output


# ---------------------------------------------------------------------------
# V613-C11 - --check-config reports the verification prompt set
# ---------------------------------------------------------------------------


def test_check_config_reports_verification_prompt_set(tmp_path: Path) -> None:
    from apostate.cli import cli

    source = tmp_path / "config.yaml"
    source.write_text("model:\n  id: demo/model\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--check-config", str(source), "--json"])
    payload = json.loads(result.output)
    prompt_set = payload["verification_prompt_set"]
    assert prompt_set["id"] == "apostate-verify-v1"
    assert prompt_set["count"] >= 1
    assert len(prompt_set["sha256"]) == 64
