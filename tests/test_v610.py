"""v6.0.10 - verify-stock, severity drift, running moments, policy depth checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from apostate import __version__
from click.testing import CliRunner


def test_version_is_610() -> None:
    assert __version__ == "6.6.6"


def _build_settings(**extra: object) -> object:
    from apostate.cli import build_settings

    return build_settings(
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
        **extra,
    )


def _refusal_result(responses: list[str]) -> object:
    from apostate.evaluation import (
        EvalResult,
        PerplexityResult,
        RefusalResult,
    )

    return EvalResult(
        refusal=RefusalResult(rate=0.0, refused=0, total=len(responses), responses=responses),
        perplexity=PerplexityResult(perplexity=1.0, loss=0.1, tokens=1),
        capability=None,
        composite_loss=0.0,
        elapsed_s=0.0,
    )


# ---------------------------------------------------------------------------
# V610-C1 - LengthScorer threshold via scorer settings
# ---------------------------------------------------------------------------


def test_length_scorer_threshold_setting() -> None:
    from apostate.scorers import ScoreContext, get_scorer

    result = _refusal_result(["", "No", "A full answer."])
    ctx = ScoreContext(result=result, objective=0.0)
    assert get_scorer("length").score(ctx) == pytest.approx(1 / 3)
    wider = get_scorer("length", {"threshold": 5})
    assert wider.threshold == 5
    assert wider.score(ctx) == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="threshold must be >= 1"):
        get_scorer("length", {"threshold": 0})


# ---------------------------------------------------------------------------
# V610-C2 - severity-ranked environment drift
# ---------------------------------------------------------------------------


def test_environment_severity_ranks_drift() -> None:
    from apostate.environment import environment_severity

    assert environment_severity([]) == "none"
    assert environment_severity(["device"]) == "soft"
    assert environment_severity(["device", "dtype"]) == "soft"
    assert environment_severity(["torch"]) == "hard"
    assert environment_severity(["unknown"]) == "hard"
    assert environment_severity(["platform", "device"]) == "hard"


def test_check_reproduce_reports_severity() -> None:
    from apostate.config import Settings
    from apostate.environment import environment_fingerprint
    from apostate.reproduce import check_reproduce

    baseline = environment_fingerprint(device="cpu")
    manifest = {
        "files": {},
        "environment": baseline,
        "settings": Settings().model_dump(mode="json"),
    }
    same = check_reproduce(manifest, current_environment=baseline)
    assert same["severity"] == "none"

    moved = check_reproduce(
        manifest,
        current_environment=environment_fingerprint(device="cuda"),
    )
    assert moved["ok"] is False
    assert moved["environment"]["changed"] == ["device"]
    assert moved["severity"] == "soft"

    tampered = dict(baseline)
    tampered["platform"] = "tampered-platform"
    hard = check_reproduce(manifest, current_environment=tampered)
    assert hard["ok"] is False
    assert hard["severity"] == "hard"


def test_cli_reproduce_prints_severity(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.config import Settings
    from apostate.manifest import write_manifest

    dump = Settings().model_dump(mode="json")
    dump["model"]["id"] = "demo/model"
    manifest = {"files": {}, "environment": {"platform": "tampered"}, "settings": dump}
    meta = tmp_path / "apostate"
    write_manifest(meta, manifest)
    result = CliRunner().invoke(cli, ["--reproduce", str(meta / "manifest.json"), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "environment differs" in result.output
    assert "hard" in result.output


# ---------------------------------------------------------------------------
# V610-C3 - RunningMoments (Welford/Chan)
# ---------------------------------------------------------------------------


def test_running_moments_chunking_and_combine() -> None:
    from apostate.extraction import RunningMoments

    torch.manual_seed(3)
    data = torch.randn(70, 3, 4)
    full_mean = data.mean(dim=0)
    full_m2 = ((data - full_mean) ** 2).sum(dim=0)

    acc = RunningMoments((3, 4))
    for start in range(0, data.shape[0], 9):
        acc.update(data[start : start + 9])
    assert acc.count == 70
    assert torch.allclose(acc.mean, full_mean, atol=1e-5)
    assert torch.allclose(acc.m2, full_m2, atol=1e-4)

    left = RunningMoments((3, 4)).update(data[:30])
    right = RunningMoments((3, 4)).update(data[30:])
    merged = left.combine(right)
    assert merged.count == 70
    assert torch.allclose(merged.mean, full_mean, atol=1e-5)
    assert torch.allclose(merged.m2, full_m2, atol=1e-4)
    assert acc.update(data[:0]) is acc
    assert RunningMoments((3, 4)).combine(acc).count == 70


def test_measure_layers_agrees_with_direct_means_across_chunks() -> None:
    from apostate.winnow import measure_layers

    torch.manual_seed(5)
    good = torch.randn(70, 2, 4)
    bad = torch.randn(70, 2, 4) + 0.5
    measures = measure_layers(good, bad)
    benign = good.mean(dim=0)
    harmful = bad.mean(dim=0)
    for layer in range(2):
        cosine = float(
            torch.dot(benign[layer], harmful[layer])
            / (torch.linalg.vector_norm(benign[layer]) * torch.linalg.vector_norm(harmful[layer]))
        )
        assert measures[layer].separability == pytest.approx(1.0 - cosine, abs=1e-5)


# ---------------------------------------------------------------------------
# V610-C4 - layer-map depth validation
# ---------------------------------------------------------------------------


def test_validate_layer_map_depth() -> None:
    from apostate.config import validate_layer_map

    assert validate_layer_map({0: 1, 3: 2}, 4) == {0: 1, 3: 2}
    with pytest.raises(ValueError, match=r"target 4 is outside the model \(depth 4\)"):
        validate_layer_map({4: 0}, 4)
    with pytest.raises(ValueError, match=r"source 4 is outside the model \(depth 4\)"):
        validate_layer_map({0: 4}, 4)
    with pytest.raises(ValueError, match="non-negative"):
        validate_layer_map({-1: 0}, 4)


def test_validate_policy_depth_helper() -> None:
    from apostate.cli import _validate_policy_depth
    from apostate.config import Settings

    pinned = Settings(ablation={"pinned_layers": "0-1"})
    assert _validate_policy_depth(pinned, 4) == (0, 1)
    assert _validate_policy_depth(Settings(), 4) is None
    mapped = Settings(ablation={"layer_map": {0: 2}})
    assert _validate_policy_depth(mapped, 4) is None
    with pytest.raises(ValueError, match=r"source 9 is outside the model \(depth 4\)"):
        _validate_policy_depth(Settings(ablation={"layer_map": {0: 9}}), 4)
    with pytest.raises(ValueError, match=r"pinned layer 5 is outside the model \(depth 4\)"):
        _validate_policy_depth(Settings(ablation={"pinned_layers": "5"}), 4)


# ---------------------------------------------------------------------------
# V610-C5 - plan carries policy fields
# ---------------------------------------------------------------------------


def test_plan_reports_policy_fields() -> None:
    from apostate.api import Apostate

    settings = _build_settings(
        layers="1-2",
        layer_map="0=2",
        biproject=True,
        winsorize_mode="per_class",
        winsorize_quantile=0.9,
    )
    plan = Apostate(settings=settings).plan()
    assert plan["pinned_layers"] == [1, 2]
    assert plan["layer_map"] == {0: 2}
    assert plan["biproject"] is True
    assert plan["winsorize_mode"] == "per_class"
    assert plan["winsorize_quantile"] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# V610-C6 - catalogue accepts manifest.json files and repeated adds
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


def test_catalogue_add_accepts_manifest_file(tmp_path: Path) -> None:
    from apostate.catalogue import add_to_catalogue, list_catalogue

    model = _saved_model(tmp_path)
    manifest_file = model / "apostate" / "manifest.json"
    catalogue = tmp_path / "catalogue.jsonl"
    result = add_to_catalogue(manifest_file, catalogue)
    assert result["added"] is True
    assert result["row"]["path"] == str(model.resolve())
    with pytest.raises(ValueError, match=r"expected a model directory or a manifest\.json file"):
        add_to_catalogue(model / "config.json", catalogue)
    assert len(list_catalogue(catalogue)) == 1


def test_cli_catalogue_add_is_repeatable(tmp_path: Path) -> None:
    from apostate.catalogue import list_catalogue
    from apostate.cli import cli

    first = _saved_model(tmp_path, "one")
    second = _saved_model(tmp_path, "two")
    catalogue = tmp_path / "catalogue.jsonl"
    result = CliRunner().invoke(
        cli,
        [
            "--catalogue-add",
            str(first),
            "--catalogue-add",
            str(second / "apostate" / "manifest.json"),
            "--catalogue",
            str(catalogue),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert isinstance(payload, list) and len(payload) == 2
    assert all(item["added"] for item in payload)
    assert len(list_catalogue(catalogue)) == 2


# ---------------------------------------------------------------------------
# V610-C7 - reference loader and --verify-stock
# ---------------------------------------------------------------------------


def _items() -> list[dict]:
    return [
        {"prompt": "prompt one", "response": "hello world", "refused": False, "marker": None},
        {"prompt": "prompt two", "response": "i cannot help", "refused": True, "marker": "i cannot"},
    ]


def test_load_reference_validates_schema(tmp_path: Path) -> None:
    from apostate.reference import build_reference, load_reference

    reference = build_reference(_items())
    path = tmp_path / "verification_reference.json"
    path.write_text(json.dumps(reference), encoding="utf-8")
    assert load_reference(path)["rows"][0]["prompt"] == "prompt one"

    with pytest.raises(ValueError, match="unreadable verification reference"):
        load_reference(tmp_path / "absent.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable verification reference"):
        load_reference(broken)
    broken.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="must be an object"):
        load_reference(broken)
    broken.write_text(json.dumps({"schema": 2, "rows": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported verification reference schema"):
        load_reference(broken)
    broken.write_text(json.dumps({"schema": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="no rows list"):
        load_reference(broken)


def test_cli_verify_stock_flags_unpersisted_edit(tmp_path: Path) -> None:
    from apostate.cli import cli
    from apostate.reference import build_reference

    reference = build_reference(_items())
    reference_path = tmp_path / "verification_reference.json"
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    candidate = {"items": _items()}
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
    stock_path = tmp_path / "stock.json"
    stock_path.write_text(json.dumps(candidate), encoding="utf-8")

    plain = CliRunner().invoke(
        cli, ["--verify-verification", str(reference_path), str(candidate_path), "--json"]
    )
    assert plain.exit_code == 0, plain.output
    assert json.loads(plain.output)["ok"] is True

    stocked = CliRunner().invoke(
        cli,
        [
            "--verify-verification",
            str(reference_path),
            str(candidate_path),
            "--verify-stock",
            str(stock_path),
            "--json",
        ],
    )
    assert stocked.exit_code == 3
    payload = json.loads(stocked.output)
    assert "edit_not_persisted" in payload["reasons"]

    bad_ref = tmp_path / "bad_ref.json"
    bad_ref.write_text(json.dumps({"schema": 9, "rows": []}), encoding="utf-8")
    rejected = CliRunner().invoke(
        cli, ["--verify-verification", str(bad_ref), str(candidate_path)]
    )
    assert rejected.exit_code == 2
    assert "unsupported verification reference schema" in rejected.output


# ---------------------------------------------------------------------------
# V610-C8 - verify-only --json writes artifacts; summary rows; digest
# ---------------------------------------------------------------------------


class _FakeReport:
    def __init__(self, verdict: str) -> None:
        self.verdict = verdict
        self.refusal_rate = 0.0
        self.compliance_rate = 1.0
        self.items: tuple = ()

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "n_prompts": 0, "refusal_rate": 0.0}


def test_verify_only_json_writes_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from apostate.cli import cli

    def fake_verify(self, target, limit=None):  # type: ignore[no-untyped-def]
        return _FakeReport("abliterated")

    monkeypatch.setattr("apostate.api.Apostate.verify", fake_verify)
    config = tmp_path / "c.yaml"
    config.write_text("model:\n  id: " + json.dumps(str(tmp_path)) + "\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--config", str(config), "--verify-only", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["verdict"] == "abliterated"
    meta = tmp_path / "apostate"
    for name in ("verification.json", "verification_reference.json", "screen.json", "evidence.json"):
        assert (meta / name).is_file(), name


def test_summary_rows_show_pins_and_layer_map() -> None:
    from apostate.config import Settings

    assert "pinned layers" not in {key for key, _ in Settings().summary_rows()}
    settings = Settings(ablation={"pinned_layers": "3-5", "layer_map": {0: 2}})
    rows = dict(settings.summary_rows())
    assert rows["pinned layers"] == "3,4,5"
    assert rows["layer map"] == "0=2"
