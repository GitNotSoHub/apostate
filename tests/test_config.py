"""Configuration: defaults, precedence, validation, serialisation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from apostate.config import (
    AblationConfig,
    ConfigurationError,
    DirectionMode,
    EvaluationConfig,
    ExtractionConfig,
    ModelConfig,
    QuantizationMethod,
    SearchConfig,
    Settings,
    deep_merge,
    env_overrides,
    load_settings,
)
from pydantic import ValidationError

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------


def test_defaults_match_the_documented_contract() -> None:
    settings = Settings()
    assert settings.model.id is None
    assert settings.model.device_map == "auto"
    assert settings.extraction.pca_components == 3
    assert settings.extraction.orthogonalize is True
    assert settings.extraction.pairs_limit >= 8, "the extraction floor is 8 pairs"
    assert settings.ablation.strength == pytest.approx(0.9)
    assert settings.search.strength_min == pytest.approx(0.1)
    assert settings.search.strength_max == pytest.approx(2.0)
    assert settings.search.max_iterations == 12
    assert settings.search.convergence_delta == pytest.approx(0.01)
    assert settings.search.refusal_weight == pytest.approx(0.7)
    assert settings.search.ppl_weight == pytest.approx(0.3)
    assert settings.runtime.quantize is QuantizationMethod.NONE


def test_default_yaml_file_loads_and_matches_the_model() -> None:
    """configs/default.yaml must stay loadable and consistent with the schema."""
    from_file = Settings.from_yaml(CONFIG_PATH)
    assert from_file.model_dump() == Settings().model_dump()


def test_yaml_roundtrip(tmp_path: Path) -> None:
    original = Settings()
    original.model.id = "org/model"
    original.ablation.layer_start = 2
    original.ablation.layer_end = 7
    original.runtime.quantize = QuantizationMethod.NF4

    path = original.to_yaml(tmp_path / "settings.yaml")
    reloaded = Settings.from_yaml(path)
    assert reloaded.model_dump() == original.model_dump()


def test_missing_yaml_file_is_a_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="not found"):
        Settings.from_yaml(tmp_path / "absent.yaml")


def test_non_mapping_yaml_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- one\n- two\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="mapping"):
        Settings.from_yaml(path)


# ---------------------------------------------------------------------------
# Precedence
# ---------------------------------------------------------------------------


def test_cli_overrides_beat_environment_which_beats_yaml(tmp_path: Path) -> None:
    path = tmp_path / "custom.yaml"
    path.write_text(
        yaml.safe_dump({"model": {"id": "from/yaml"}, "extraction": {"pca_components": 5}}),
        encoding="utf-8",
    )
    environ = {"APOSTATE_MODEL": "from/env", "APOSTATE_PCA_COMPONENTS": "7"}

    settings = load_settings(path, {"extraction": {"pca_components": 9}}, environ=environ)
    assert settings.model.id == "from/env"
    assert settings.extraction.pca_components == 9

    without_override = load_settings(path, environ=environ)
    assert without_override.extraction.pca_components == 7

    without_env = load_settings(path, environ={})
    assert without_env.model.id == "from/yaml"
    assert without_env.extraction.pca_components == 5


def test_environment_values_are_coerced_to_their_field_types() -> None:
    fragment = env_overrides(
        {
            "APOSTATE_MODEL": "org/model",
            "APOSTATE_PCA_COMPONENTS": "4",
            "APOSTATE_COEFF": "1.25",
            "APOSTATE_VERBOSE": "yes",
            "APOSTATE_QUANTIZE": "4bit-nf4",
            "APOSTATE_OUTPUT_DIR": "artifacts",
        }
    )
    assert fragment["model"]["id"] == "org/model"
    assert fragment["extraction"]["pca_components"] == 4
    assert fragment["ablation"]["strength"] == pytest.approx(1.25)
    assert fragment["runtime"]["verbose"] is True
    assert fragment["runtime"]["quantize"] is QuantizationMethod.NF4
    assert fragment["output"]["output_dir"] == Path("artifacts")


def test_empty_environment_values_are_ignored() -> None:
    assert env_overrides({"APOSTATE_MODEL": "", "APOSTATE_SEED": ""}) == {}


def test_deep_merge_skips_none_and_recurses() -> None:
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    merged = deep_merge(base, {"a": {"b": None, "c": 5}, "d": 6})
    assert merged == {"a": {"b": 1, "c": 5}, "d": 6}
    assert base == {"a": {"b": 1, "c": 2}, "d": 3}, "the base dict must not be mutated"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        (lambda: AblationConfig(layer_start=5, layer_end=5), "layer_start"),
        (lambda: AblationConfig(layer_start=9, layer_end=3), "layer_start"),
        (lambda: EvaluationConfig(ppl_max_length=64, ppl_stride=128), "ppl_stride"),
        (lambda: SearchConfig(strength_min=2.0, strength_max=1.0), "strength_min"),
        (lambda: SearchConfig(refusal_weight=0.0, ppl_weight=0.0), "objective weight"),
        (lambda: ExtractionConfig(pca_components=0), "pca_components"),
        (lambda: ExtractionConfig(pairs_limit=1), "pairs_limit"),
        (lambda: ModelConfig(id="x", unknown_field=1), "unknown_field"),
    ],
)
def test_invalid_sections_raise(factory: object, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        factory()  # type: ignore[operator]


def test_unknown_top_level_section_is_rejected() -> None:
    with pytest.raises(ValidationError, match="mystery"):
        Settings.model_validate({"mystery": {}})


def test_model_id_is_stripped_to_none() -> None:
    assert ModelConfig(id="   ").id is None
    assert ModelConfig(id="  org/model ").id == "org/model"


# ---------------------------------------------------------------------------
# Derived behaviour
# ---------------------------------------------------------------------------


def test_require_model_raises_without_an_id() -> None:
    with pytest.raises(ConfigurationError, match="no model specified"):
        Settings().require_model()


def test_resolved_layer_range_clamps_to_depth() -> None:
    settings = Settings()
    assert settings.resolved_layer_range(32) == (0, 32)

    settings.ablation.layer_start = 4
    settings.ablation.layer_end = 10
    assert settings.resolved_layer_range(32) == (4, 10)

    settings.ablation.layer_end = 40
    assert settings.resolved_layer_range(32) == (4, 32)

    beyond = Settings(ablation=AblationConfig(layer_start=40, layer_end=64))
    with pytest.raises(ConfigurationError, match="outside the model"):
        beyond.resolved_layer_range(32)


def test_fingerprint_tracks_the_inputs_that_change_weights() -> None:
    baseline = Settings()
    baseline.model.id = "org/model"
    first = baseline.fingerprint()

    same = Settings()
    same.model.id = "org/model"
    assert same.fingerprint() == first

    other_model = Settings()
    other_model.model.id = "org/other"
    assert other_model.fingerprint() != first

    assert baseline.fingerprint(extra="prompts-a") != baseline.fingerprint(extra="prompts-b")

    baseline.extraction.pca_components = 6
    assert baseline.fingerprint() != first


def test_fingerprint_is_stable_across_instances() -> None:
    """No ``hash()`` and no dict ordering: the value must be reproducible."""
    first = Settings()
    first.model.id = "org/model"
    second = Settings()
    second.model.id = "org/model"

    digest = first.fingerprint()
    assert len(digest) == 16
    assert all(character in "0123456789abcdef" for character in digest)
    assert digest == second.fingerprint()
    assert digest == first.fingerprint()


def test_summary_rows_report_the_pinned_strength_only_when_search_is_off() -> None:
    settings = Settings()
    keys = {key for key, _ in settings.summary_rows()}
    assert "auto-tune" in keys
    assert "strength" not in keys

    settings.search.enabled = False
    assert "strength" in {key for key, _ in settings.summary_rows()}


def test_direction_mode_enum_values_round_trip_through_yaml(tmp_path: Path) -> None:
    settings = Settings()
    settings.ablation.direction_mode = DirectionMode.GLOBAL
    path = settings.to_yaml(tmp_path / "s.yaml")
    assert Settings.from_yaml(path).ablation.direction_mode is DirectionMode.GLOBAL
