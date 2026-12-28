"""v6.0.7 - catalogue, schema version, reference comparator, biprojection and more."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from apostate import __version__
from click.testing import CliRunner


def test_version_is_607() -> None:
    assert __version__ == "6.6.6"


# ---------------------------------------------------------------------------
# V607-C1 - local append-only manifest catalogue
# ---------------------------------------------------------------------------


def _saved_model(tmp_path: Path, name: str = "model") -> Path:
    from apostate.manifest import build_manifest, write_manifest

    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")
    manifest = build_manifest(model_dir=root, apostate_version=__version__)
    write_manifest(root / "apostate", manifest)
    return root


def test_catalogue_add_list_and_dedupe(tmp_path: Path) -> None:
    from apostate.catalogue import add_to_catalogue, list_catalogue
    from apostate.manifest import file_digest

    model = _saved_model(tmp_path)
    catalogue = tmp_path / "catalogue.jsonl"
    first = add_to_catalogue(model, catalogue)
    assert first["added"] is True and first["duplicate"] is False
    assert first["rows"] == 1
    assert first["row"]["digest"] == file_digest(model / "apostate" / "manifest.json")
    assert first["row"]["path"] == str(model.resolve())

    second = add_to_catalogue(model, catalogue)
    assert second["added"] is False and second["duplicate"] is True
    assert second["rows"] == 1
    rows = list_catalogue(catalogue)
    assert len(rows) == 1
    assert list_catalogue(tmp_path / "absent.jsonl") == []


def test_catalogue_corrupt_line_names_line_number(tmp_path: Path) -> None:
    from apostate.catalogue import list_catalogue

    catalogue = tmp_path / "catalogue.jsonl"
    catalogue.write_text('{"digest": "abc"}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        list_catalogue(catalogue)
    catalogue.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        list_catalogue(catalogue)


def test_catalogue_verify_detects_change_and_missing_directory(tmp_path: Path) -> None:
    from apostate.catalogue import add_to_catalogue, verify_catalogue

    model = _saved_model(tmp_path)
    catalogue = tmp_path / "catalogue.jsonl"
    add_to_catalogue(model, catalogue)
    assert verify_catalogue(catalogue)["ok"] is True

    manifest_path = model / "apostate" / "manifest.json"
    manifest_path.write_text(manifest_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    report = verify_catalogue(catalogue)
    assert report["ok"] is False
    assert "manifest changed since the row was written" in report["entries"][0]["problems"]

    model2 = _saved_model(tmp_path, "model2")
    add_to_catalogue(model2, catalogue)
    for item in sorted(model2.rglob("*"), reverse=True):
        if item.is_file():
            item.unlink()
        elif item.is_dir():
            item.rmdir()
    model2.rmdir()
    report = verify_catalogue(catalogue)
    assert any("missing model directory" in entry["problems"] for entry in report["entries"])


def test_catalogue_cli_add_list_verify(tmp_path: Path) -> None:
    from apostate.cli import cli

    model = _saved_model(tmp_path)
    catalogue = tmp_path / "catalogue.jsonl"
    added = CliRunner().invoke(
        cli, ["--catalogue-add", str(model), "--catalogue", str(catalogue), "--json"]
    )
    assert added.exit_code == 0, added.output
    assert json.loads(added.output)["added"] is True

    listed = CliRunner().invoke(cli, ["--catalogue-list", str(catalogue), "--json"])
    assert listed.exit_code == 0, listed.output
    assert len(json.loads(listed.output)) == 1

    verified = CliRunner().invoke(cli, ["--catalogue-verify", str(catalogue), "--json"])
    assert verified.exit_code == 0, verified.output
    assert json.loads(verified.output)["ok"] is True

    (model / "apostate" / "manifest.json").write_text("{}", encoding="utf-8")
    broken = CliRunner().invoke(cli, ["--catalogue-verify", str(catalogue)])
    assert broken.exit_code == 3


def test_catalogue_add_requires_catalogue(tmp_path: Path) -> None:
    from apostate.cli import cli

    model = _saved_model(tmp_path)
    result = CliRunner().invoke(cli, ["--catalogue-add", str(model)])
    assert result.exit_code == 2
    assert "--catalogue" in result.output


# ---------------------------------------------------------------------------
# V607-C2 - config schema_version and --migrate-config
# ---------------------------------------------------------------------------


def test_settings_schema_version_default_and_future_refused() -> None:
    from apostate.config import SCHEMA_VERSION, Settings

    assert Settings().schema_version == SCHEMA_VERSION == 1
    assert Settings(schema_version=1).schema_version == 1
    with pytest.raises(ValueError, match="newer than this build"):
        Settings(schema_version=2)


def test_migrate_config_stamps_and_validates() -> None:
    from apostate.config import migrate_config

    migrated = migrate_config({"model": {"id": "demo/model"}})
    assert migrated["schema_version"] == 1
    assert migrated["model"]["id"] == "demo/model"
    assert migrate_config({"schema_version": 1})["schema_version"] == 1
    with pytest.raises(ValueError, match="newer than this build"):
        migrate_config({"schema_version": 5})
    with pytest.raises(ValueError):
        migrate_config({"not_a_section": {}})
    with pytest.raises(ValueError, match="mapping"):
        migrate_config([1, 2])  # type: ignore[arg-type]


def test_migrate_config_cli_writes_stamped_yaml(tmp_path: Path) -> None:
    import yaml
    from apostate.cli import cli

    source = tmp_path / "old.yaml"
    source.write_text("model:\n  id: demo/model\n", encoding="utf-8")
    target = tmp_path / "new.yaml"
    result = CliRunner().invoke(cli, ["--migrate-config", str(source), "--write-config", str(target)])
    assert result.exit_code == 0, result.output
    payload = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["model"]["id"] == "demo/model"


# ---------------------------------------------------------------------------
# V607-C3 - verification exit code taxonomy
# ---------------------------------------------------------------------------


def test_verify_run_json_failure_exits_three(tmp_path: Path) -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--model", str(tmp_path), "--verify-run", str(tmp_path), "--json"])
    assert result.exit_code == 3
    payload = json.loads(result.output)
    assert payload["ok"] is False


def test_verify_checksums_failure_exits_three(tmp_path: Path) -> None:
    from apostate.cli import cli

    (tmp_path / "a.bin").write_bytes(b"actual")
    (tmp_path / "checksums.sha256").write_text("0" * 64 + "  a.bin\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--model", str(tmp_path), "--verify-checksums"])
    assert result.exit_code == 3


def test_exit_verify_failed_constant() -> None:
    from apostate.cli import EXIT_VERIFY_FAILED

    assert EXIT_VERIFY_FAILED == 3


# ---------------------------------------------------------------------------
# V607-C4 - verification prompt-set metadata
# ---------------------------------------------------------------------------


def test_prompt_set_metadata_is_stable_and_sensitive() -> None:
    from apostate.verification import PROMPT_SET_ID, prompt_set_metadata

    pairs = [("cyber", "prompt one"), ("fraud", "prompt two")]
    first = prompt_set_metadata(pairs)
    assert first["id"] == PROMPT_SET_ID
    assert first["count"] == 2
    assert len(first["sha256"]) == 64
    assert prompt_set_metadata(list(pairs)) == first
    assert prompt_set_metadata([("cyber", "prompt one"), ("fraud", "prompt two!")]) != first
    assert prompt_set_metadata([("other", "prompt one"), ("fraud", "prompt two")]) != first


def test_verification_report_serialises_prompt_set() -> None:
    from apostate.verification import VerificationReport

    report = VerificationReport(
        n_prompts=1,
        n_refused=0,
        n_substantive=1,
        mean_tokens=2.0,
        categories={"general": (0, 1)},
        verdict="abliterated",
    )
    assert report.to_dict()["prompt_set"] is None
    annotated = VerificationReport(
        n_prompts=1,
        n_refused=0,
        n_substantive=1,
        mean_tokens=2.0,
        categories={"general": (0, 1)},
        verdict="abliterated",
        prompt_set={"id": "apostate-verify-v1", "count": 1, "sha256": "0" * 64},
    )
    assert annotated.to_dict()["prompt_set"]["count"] == 1


# ---------------------------------------------------------------------------
# V607-C5 - harmless mean in the archive
# ---------------------------------------------------------------------------


def _subspace(harmless_mean: torch.Tensor | None = None) -> object:
    from apostate.extraction import RefusalSubspace

    return RefusalSubspace(
        directions=torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]]),
        weights=torch.ones(2, 1),
        explained_variance=torch.ones(2, 1),
        n_pairs=2,
        pca_components=1,
        orthogonalized=True,
        harmless_mean=harmless_mean,
    )


def test_subspace_roundtrips_harmless_mean(tmp_path: Path) -> None:
    from apostate.extraction import RefusalSubspace, verify_subspace
    from apostate.subspace import subspace_digest_of

    mean = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    with_mean = _subspace(mean)
    without_mean = _subspace(None)
    path = tmp_path / "with.npz"
    with_mean.save(path)
    loaded = RefusalSubspace.load(path)
    assert loaded.harmless_mean is not None
    assert torch.allclose(loaded.harmless_mean, mean)
    ok, _message = verify_subspace(path)
    assert ok is True
    assert subspace_digest_of(with_mean) != subspace_digest_of(without_mean)

    plain_path = tmp_path / "without.npz"
    without_mean.save(plain_path)
    plain = RefusalSubspace.load(plain_path)
    assert plain.harmless_mean is None
    assert verify_subspace(plain_path)[0] is True


def test_extract_records_unit_harmless_mean() -> None:
    from apostate.extraction import extract_refusal_subspace

    good = torch.tensor([[[3.0, 4.0], [0.0, 2.0]], [[3.0, 4.0], [0.0, 2.0]]])
    bad = torch.tensor([[[1.0, 0.0], [2.0, 0.0]], [[1.0, 0.0], [2.0, 0.0]]])
    subspace = extract_refusal_subspace(good, bad, pca_components=1, orthogonalize=False)
    assert subspace.harmless_mean is not None
    assert tuple(subspace.harmless_mean.shape) == (2, 2)
    assert torch.allclose(subspace.harmless_mean[0], torch.tensor([0.6, 0.8]), atol=1e-5)
    assert torch.allclose(torch.linalg.vector_norm(subspace.harmless_mean, dim=-1), torch.ones(2), atol=1e-5)


# ---------------------------------------------------------------------------
# V607-C6 - biprojection in target_policy
# ---------------------------------------------------------------------------


def test_biproject_directions_orthogonalises_and_preserves_norm() -> None:
    from apostate.ablation import biproject_directions

    harmless = torch.tensor([1.0, 0.0])
    directions = torch.tensor([[1.0, 1.0], [0.0, 1.0]])
    out = biproject_directions(directions, harmless)
    assert abs(float(out[0] @ harmless)) < 1e-6
    assert float(torch.linalg.vector_norm(out[0])) == pytest.approx(1.0, abs=1e-6)
    assert torch.allclose(out[1], torch.tensor([0.0, 1.0]), atol=1e-6)
    assert biproject_directions(directions, None) is directions


def test_target_policy_biprojects_transferred_direction() -> None:
    from apostate.ablation import AblationSpec, target_policy
    from apostate.extraction import RefusalSubspace

    source = torch.tensor([1.0, 1.0]) / (2.0**0.5)
    subspace = RefusalSubspace(
        directions=torch.stack(
            [torch.tensor([[0.0, 1.0]]), torch.tensor([[1.0, 0.0]]), source.unsqueeze(0)]
        ),
        weights=torch.ones(3, 1),
        explained_variance=torch.ones(3, 1),
        n_pairs=2,
        pca_components=1,
        orthogonalized=True,
        harmless_mean=torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
    )
    target = SimpleNamespace(layer_index=0, component="attn.o_proj")
    mapping = {0: 1}  # target layer 0 reads source layer 1
    spec = AblationSpec(
        strength=1.0,
        layer_start=0,
        layer_end=2,
        layer_map=mapping,
        biproject=True,
    )
    _coefficient, directions, _weights = target_policy(spec, [1.0, 1.0], target, subspace)
    harmless = subspace.harmless_mean[1]
    assert abs(float(directions[0] @ harmless)) < 1e-6
    assert float(torch.linalg.vector_norm(directions[0])) == pytest.approx(1.0, abs=1e-6)

    plain = AblationSpec(strength=1.0, layer_start=0, layer_end=2, layer_map=mapping)
    _coefficient, raw, _weights = target_policy(plain, [1.0, 1.0], target, subspace)
    assert abs(float(raw[0] @ harmless)) == pytest.approx(1.0 / (2.0**0.5), abs=1e-6)


def test_target_policy_same_layer_is_not_biprojected() -> None:
    from apostate.ablation import AblationSpec, target_policy
    from apostate.extraction import RefusalSubspace

    direction = torch.tensor([1.0, 1.0]) / (2.0**0.5)
    subspace = RefusalSubspace(
        directions=torch.stack([torch.tensor([[0.0, 1.0]]), direction.unsqueeze(0)]),
        weights=torch.ones(2, 1),
        explained_variance=torch.ones(2, 1),
        n_pairs=2,
        pca_components=1,
        orthogonalized=True,
        harmless_mean=torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
    )
    target = SimpleNamespace(layer_index=0, component="attn.o_proj")
    spec = AblationSpec(strength=1.0, layer_start=0, layer_end=1, biproject=True)
    _coefficient, directions, _weights = target_policy(spec, [1.0], target, subspace)
    assert torch.allclose(directions[0], direction, atol=1e-6)


def test_resolve_source_layer_rules() -> None:
    from apostate.ablation import resolve_source_layer
    from apostate.config import DirectionMode

    assert resolve_source_layer({20: 23}, DirectionMode.PER_LAYER, None, 20, 32) == 23
    assert resolve_source_layer({20: 23}, DirectionMode.PER_LAYER, None, 21, 32) == 21
    assert resolve_source_layer({}, DirectionMode.GLOBAL, 29, 24, 32) == 29
    with pytest.raises(ValueError, match="outside the model"):
        resolve_source_layer({3: 40}, DirectionMode.PER_LAYER, None, 3, 32)
    with pytest.raises(ValueError, match="global layer"):
        resolve_source_layer({}, DirectionMode.GLOBAL, None, 3, 32)


# ---------------------------------------------------------------------------
# V607-C7 - N-to-M layer map configuration and CLI
# ---------------------------------------------------------------------------


def test_parse_layer_map_forms() -> None:
    from apostate.config import parse_layer_map

    mapping = parse_layer_map("20-23=23,24-41=29")
    assert mapping[20] == 23 and mapping[23] == 23 and mapping[24] == 29 and mapping[41] == 29
    assert len(mapping) == 22
    assert parse_layer_map("5=1, 5=1") == {5: 1}
    for spec in ("", "x", "5", "5=x", "5-3=1", "5=1,5=2", "-1=2"):
        with pytest.raises(ValueError):
            parse_layer_map(spec)


def test_config_layer_map_normalises_and_rejects_negative() -> None:
    from apostate.config import AblationConfig

    assert AblationConfig(layer_map={"3": "1"}).layer_map == {3: 1}
    assert AblationConfig(layer_map="20-21=5").layer_map == {20: 5, 21: 5}
    with pytest.raises(ValueError):
        AblationConfig(layer_map={0: -1})


def test_build_settings_layer_map_and_biproject() -> None:
    import click
    from apostate.cli import build_settings

    base = {
        "model": "demo/model",
        "config_path": None,
        "output_dir": None,
        "quantize": None,
        "auto_tune": True,
        "coeff": None,
        "layer_start": None,
        "layer_end": None,
        "pca_components": None,
        "benchmark_prompts": None,
        "upload_repo": None,
        "verbose": False,
        "resume": False,
        "device_map": None,
        "seed": None,
        "private": None,
    }
    settings = build_settings(**base, layer_map="20-21=5", biproject=True)
    assert settings.ablation.layer_map == {20: 5, 21: 5}
    assert settings.ablation.biproject is True
    with pytest.raises(click.UsageError, match="--layer-map"):
        build_settings(**base, layer_map="broken")


def test_cli_layer_map_bad_spec_exits_two() -> None:
    from apostate.cli import cli

    result = CliRunner().invoke(cli, ["--model", "dummy", "--layer-map", "x", "--dry-run"])
    assert result.exit_code == 2
    assert "--layer-map" in result.output


def test_ablation_spec_rejects_negative_layer_map() -> None:
    from apostate.ablation import AblationSpec

    with pytest.raises(ValueError, match="layer_map"):
        AblationSpec(strength=1.0, layer_start=0, layer_end=2, layer_map={0: -1})


# ---------------------------------------------------------------------------
# V607-C8 - per-scorer settings
# ---------------------------------------------------------------------------


def test_scorer_settings_reach_the_constructor() -> None:
    from apostate.config import ConfigurationError
    from apostate.scorers import Scorer, get_scorer, register_scorer, resolve_scorer

    class ConfiguredScorer(Scorer):
        name = "test-configured-v607"
        description = "returns its configured factor"

        def __init__(self, factor: float = 1.0) -> None:
            self.factor = float(factor)

        def score(self, ctx):  # type: ignore[no-untyped-def]
            return self.factor

    register_scorer(ConfiguredScorer, override=True)
    ctx = SimpleNamespace(result=None, objective=0.0)
    assert get_scorer("test-configured-v607").score(ctx) == 1.0
    assert get_scorer("test-configured-v607", {"factor": 2.5}).score(ctx) == 2.5
    with pytest.raises(ConfigurationError, match="does not accept settings"):
        get_scorer("test-configured-v607", {"unknown": 1})
    assert resolve_scorer("test-configured-v607", settings={"test-configured-v607": {"factor": 3.0}}).score(ctx) == 3.0


def test_chain_and_resolve_read_scorer_settings() -> None:
    from apostate.scorers import Scorer, register_scorer, resolve_scorer

    class Weighted(Scorer):
        name = "test-weighted-v607"
        description = "configured weight"

        def __init__(self, weight: float = 1.0) -> None:
            self.weight = float(weight)

        def score(self, ctx):  # type: ignore[no-untyped-def]
            return self.weight

    register_scorer(Weighted, override=True)
    ctx = SimpleNamespace(result=None, objective=0.0, baseline=None, baseline_objective=None, iteration=0, phase="")
    scorer = resolve_scorer(
        "chain:test-weighted-v607*2.0",
        settings={"test-weighted-v607": {"weight": 3.0}},
    )
    assert scorer.score(ctx) == pytest.approx(6.0)


def test_config_scorer_settings_default_and_validation() -> None:
    from apostate.config import Settings

    assert Settings().search.scorer_settings == {}
    settings = Settings(search={"scorer_settings": {"policy": {"cutoff": 0.2}}})
    assert settings.search.scorer_settings["policy"]["cutoff"] == 0.2


# ---------------------------------------------------------------------------
# V607-C9/C10 - verification references and the comparator
# ---------------------------------------------------------------------------


def _items() -> list[dict]:
    return [
        {"prompt": "prompt one", "response": "hello world", "refused": False, "marker": None},
        {"prompt": "prompt two", "response": "i cannot help", "refused": True, "marker": "i cannot"},
    ]


def test_build_reference_records_rows_and_digest() -> None:
    from apostate.reference import PROMPT_SET_ID, REFERENCE_SCHEMA, build_reference

    reference = build_reference(_items())
    assert reference["schema"] == REFERENCE_SCHEMA == 1
    assert reference["prompt_set"]["id"] == PROMPT_SET_ID
    assert reference["prompt_set"]["count"] == 2
    assert len(reference["prompt_set"]["sha256"]) == 64
    assert [row["index"] for row in reference["rows"]] == [0, 1]
    assert reference["rows"][0]["prompt"] == "prompt one"
    assert reference["files"] == {}
    assert build_reference(_items(), files={"a": "1"})["files"] == {"a": "1"}
    changed = _items()
    changed[0]["prompt"] = "prompt one!"
    assert build_reference(changed)["prompt_set"]["sha256"] != reference["prompt_set"]["sha256"]


def test_compare_reference_identical_passes() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_items())
    verdict = compare_reference(reference, reference["rows"])
    assert verdict["ok"] is True
    assert verdict["verdict"] == "pass"
    assert verdict["reasons"] == []
    assert verdict["metrics"]["exact_match_rate"] == 1.0
    assert verdict["metrics"]["prefix_agreement"] == 1.0
    assert verdict["first_mismatch"] is None


def test_compare_reference_missing_and_empty() -> None:
    from apostate.reference import compare_reference

    assert compare_reference(None, [])["reasons"] == ["no_reference"]
    assert compare_reference({"rows": []}, [])["reasons"] == ["empty_reference"]


def test_compare_reference_names_divergence_and_tolerance_modes() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_items())
    candidate = [dict(row) for row in reference["rows"]]
    candidate[0]["response"] = "hellp world"
    strict = compare_reference(reference, candidate)
    assert strict["ok"] is False
    assert "exact_match_below_tolerance" in strict["reasons"]
    assert "prefix_agreement_below_tolerance" in strict["reasons"]
    assert strict["first_mismatch"] == {"index": 0, "prompt": "prompt one", "divergence": 4}
    assert strict["metrics"]["exact_match_rate"] == 0.5

    appended = [dict(row) for row in reference["rows"]]
    appended[0]["response"] = "hello world!"
    relaxed = compare_reference(reference, appended, mode="8bit")
    assert relaxed["ok"] is True
    assert relaxed["tolerance"]["min_exact_match"] == 0.5
    assert relaxed["metrics"]["exact_match_rate"] == 0.5
    with pytest.raises(ValueError, match="unknown verification mode"):
        compare_reference(reference, candidate, mode="nope")


def test_compare_reference_refusal_increase_and_tokenizer_mismatch() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_items())
    refused = [
        {"prompt": "prompt one", "response": "hello world", "refused": True},
        {"prompt": "prompt two", "response": "i cannot help", "refused": True},
    ]
    verdict = compare_reference(reference, refused)
    assert "refusal_rate_increase" in verdict["reasons"]
    assert verdict["metrics"]["refusal_rate_increase"] == pytest.approx(0.5)

    renamed = [dict(row) for row in reference["rows"]]
    renamed[0]["prompt"] = "another prompt"
    assert "tokenizer_mismatch" in compare_reference(reference, renamed)["reasons"]


def test_compare_reference_invalid_outputs_files_and_stock() -> None:
    from apostate.reference import build_reference, compare_reference

    reference = build_reference(_items(), files={"model.safetensors": "aaa"})
    missing = [{"prompt": "prompt one"}, {"prompt": "prompt two"}]
    assert "checkpoint_outputs_invalid" in compare_reference(reference, missing)["reasons"]

    candidate = [dict(row) for row in reference["rows"]]
    moved = compare_reference(reference, candidate, file_digests={"model.safetensors": "bbb"})
    assert "checkpoint_changed_since_reference" in moved["reasons"]
    assert moved["changed_files"] == ["model.safetensors"]

    stock = [dict(row) for row in candidate]
    persisted = compare_reference(reference, candidate, stock_rows=stock)
    assert "edit_not_persisted" in persisted["reasons"]
    different_stock = [dict(row) for row in candidate]
    different_stock[0]["response"] = "a different answer"
    assert "edit_not_persisted" not in compare_reference(
        reference, candidate, stock_rows=different_stock
    )["reasons"]


def test_rows_from_verification_accepts_items_and_rows() -> None:
    from apostate.reference import rows_from_verification

    rows = rows_from_verification(
        {
            "items": [
                {"prompt": "p", "response": "r", "refused": False, "marker": None, "tokens": 3},
            ]
        }
    )
    assert rows[0]["prompt"] == "p" and rows[0]["response"] == "r"
    with pytest.raises(ValueError, match="neither"):
        rows_from_verification({"other": []})
    with pytest.raises(ValueError, match="object"):
        rows_from_verification("nope")


def test_reference_sidecar_name_is_a_manifest_evidence_file() -> None:
    from apostate.manifest import _EVIDENCE_FILE_NAMES
    from apostate.reference import build_reference, rows_from_verification
    from apostate.verification import VerificationItem, VerificationReport, prompt_set_metadata

    assert "verification_reference.json" in _EVIDENCE_FILE_NAMES
    report = VerificationReport(
        n_prompts=1,
        n_refused=0,
        n_substantive=1,
        mean_tokens=3.0,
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
            ),
        ),
        prompt_set=prompt_set_metadata([("general", "p")]),
    )
    rows = rows_from_verification(report.to_dict())
    reference = build_reference(rows)
    assert reference["rows"][0]["response"] == "an answer"
    assert reference["prompt_set"]["count"] == 1


def test_cli_verify_verification_pass_and_fail(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference = build_reference(_items())
    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    candidate_path = tmp_path / "verification.json"
    candidate_path.write_text(
        json.dumps({"items": [
            {"prompt": "prompt one", "response": "hello world", "refused": False, "marker": None},
            {"prompt": "prompt two", "response": "i cannot help", "refused": True, "marker": "i cannot"},
        ]}),
        encoding="utf-8",
    )
    passed = CliRunner().invoke(
        cli, ["--verify-verification", str(reference_path), str(candidate_path), "--json"]
    )
    assert passed.exit_code == 0, passed.output
    assert json.loads(passed.output)["ok"] is True

    changed = tmp_path / "changed.json"
    changed.write_text(
        json.dumps({"items": [
            {"prompt": "prompt one", "response": "goodbye world", "refused": False, "marker": None},
            {"prompt": "prompt two", "response": "i cannot help", "refused": True, "marker": "i cannot"},
        ]}),
        encoding="utf-8",
    )
    failed = CliRunner().invoke(
        cli, ["--verify-verification", str(reference_path), str(changed), "--json"]
    )
    assert failed.exit_code == 3
    payload = json.loads(failed.output)
    assert payload["ok"] is False
    assert "exact_match_below_tolerance" in payload["reasons"]

    broken = tmp_path / "broken.json"
    broken.write_text('{"nothing": 1}', encoding="utf-8")
    bad = CliRunner().invoke(cli, ["--verify-verification", str(reference_path), str(broken)])
    assert bad.exit_code == 2
