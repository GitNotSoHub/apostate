"""Utilities: batching under pressure, safe IO, dtype and config plumbing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from apostate.utils import (
    atomic_write_json,
    atomic_write_text,
    available_vram,
    batchify,
    describe_devices,
    empty_cache,
    estimate_model_bytes,
    fold_system_prompt,
    hidden_size_of,
    human_bytes,
    linear_out_dim,
    num_layers_of,
    package_data,
    prepare_tokenizer,
    read_json,
    render_chat,
    resolve_dtype,
    run_batched,
    seed_everything,
    sha256_file,
    sha256_text,
    timed_prompt,
)
from torch import nn

# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------


def test_batchify_slices_in_order_and_drops_nothing() -> None:
    batches = list(batchify([1, 2, 3, 4, 5], 2))
    assert batches == [[1, 2], [3, 4], [5]]
    assert sum(len(batch) for batch in batches) == 5


def test_batchify_rejects_a_zero_batch_size() -> None:
    with pytest.raises(ValueError, match="batch size"):
        list(batchify([1], 0))


def test_run_batched_preserves_order_across_batches() -> None:
    seen: list[list[int]] = []

    def process(batch: list[int]) -> list[int]:
        seen.append(batch)
        return [item * 10 for item in batch]

    assert run_batched([1, 2, 3, 4, 5], 2, process, show_progress=False) == [
        10,
        20,
        30,
        40,
        50,
    ]
    assert seen == [[1, 2], [3, 4], [5]]


def test_run_batched_handles_an_empty_input() -> None:
    assert run_batched([], 4, lambda batch: batch, show_progress=False) == []


def test_run_batched_halves_a_batch_on_out_of_memory() -> None:
    """The defining behaviour: an OOM costs speed, never the run."""
    attempts: list[list[int]] = []

    def process(batch: list[int]) -> list[int]:
        attempts.append(batch)
        if len(batch) > 1:
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return [item * 10 for item in batch]

    result = run_batched([1, 2, 3, 4], 4, process, show_progress=False)

    assert result == [10, 20, 30, 40]
    assert attempts[0] == [1, 2, 3, 4], "the first attempt uses the requested batch"
    # Halving, not collapsing: 4 -> 2,2 -> 1,1,1,1. A failed batch is retried in
    # halves, so items from it appear more than once in the attempt log.
    assert attempts[1:] == [[1, 2], [1], [2], [3, 4], [3], [4]]
    # No item is duplicated in the output and none is dropped.
    assert len(result) == 4


def test_run_batched_only_warns_once_about_degradation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def process(batch: list[int]) -> list[int]:
        if len(batch) > 1:
            raise torch.OutOfMemoryError("simulated")
        return batch

    with caplog.at_level("WARNING", logger="apostate.utils"):
        run_batched(list(range(8)), 4, process, show_progress=False)

    backoffs = [
        record for record in caplog.records if record.getMessage().startswith("out of memory")
    ]
    assert len(backoffs) == 1, "a degraded run must not spam one warning per batch"


def test_run_batched_reraises_when_one_item_does_not_fit() -> None:
    """At batch size one the sequence itself is the problem; never hide that."""

    def process(batch: list[int]) -> list[int]:
        raise torch.OutOfMemoryError("CUDA out of memory (simulated)")

    with pytest.raises(torch.OutOfMemoryError):
        run_batched([1, 2], 4, process, show_progress=False)


def test_run_batched_rejects_a_zero_batch_size() -> None:
    with pytest.raises(ValueError, match="batch size"):
        run_batched([1], 0, lambda batch: batch, show_progress=False)


# ---------------------------------------------------------------------------
# Safe IO
# ---------------------------------------------------------------------------


def test_atomic_write_text_creates_parents_and_leaves_no_temp(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "deep" / "note.txt"
    written = atomic_write_text(target, "hello\n")

    assert written == target
    assert target.read_text(encoding="utf-8") == "hello\n"
    assert not list(target.parent.glob("*.tmp")), "the temporary file survived"


def test_atomic_write_text_overwrites_in_place(tmp_path: Path) -> None:
    target = tmp_path / "note.txt"
    atomic_write_text(target, "first")
    atomic_write_text(target, "second")
    assert target.read_text(encoding="utf-8") == "second"


def test_atomic_write_json_roundtrips_through_read_json(tmp_path: Path) -> None:
    target = tmp_path / "payload.json"
    payload = {"a": 1, "b": [1, 2, 3], "c": {"nested": True}}
    atomic_write_json(target, payload)

    assert read_json(target) == payload
    assert target.read_text(encoding="utf-8").endswith("\n")


def test_atomic_write_json_serialises_paths_and_tensors_as_strings(tmp_path: Path) -> None:
    target = tmp_path / "payload.json"
    atomic_write_json(target, {"path": tmp_path, "tensor": torch.ones(2)})

    restored = read_json(target)
    assert restored["path"] == str(tmp_path)
    assert "tensor" in restored["tensor"]


def test_read_json_rejects_malformed_input(tmp_path: Path) -> None:
    target = tmp_path / "broken.json"
    target.write_text('{"a": ', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        read_json(target)


def test_sha256_text_matches_sha256_file(tmp_path: Path) -> None:
    text = "the quick brown fox\n" * 1000
    target = tmp_path / "fox.txt"
    # Write bytes, not text: on Windows `write_text` translates "\n" to "\r\n",
    # so the file digest would cover different bytes than the string digest.
    target.write_bytes(text.encode("utf-8"))

    assert sha256_text(text) == sha256_file(target)
    assert len(sha256_text(text)) == 64


def test_sha256_file_streams_large_inputs_in_chunks(tmp_path: Path) -> None:
    target = tmp_path / "big.bin"
    target.write_bytes(b"x" * 100_000)
    assert sha256_file(target, chunk_size=1024) == sha256_file(target)


# ---------------------------------------------------------------------------
# Formatting and dtypes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (0, "0 B"),
        (512, "512 B"),
        (1024, "1.00 KiB"),
        (1536, "1.50 KiB"),
        (1024**2, "1.00 MiB"),
        (1024**3, "1.00 GiB"),
        (1024**4, "1.00 TiB"),
        (1024**5, "1024.00 TiB"),
    ],
)
def test_human_bytes(count: int, expected: str) -> None:
    assert human_bytes(count) == expected


def test_describe_devices_mentions_cpu_on_this_bench() -> None:
    summary = describe_devices()
    assert summary
    if not torch.cuda.is_available():
        assert summary.startswith("cpu (")


def test_resolve_dtype_on_cpu() -> None:
    cpu = torch.device("cpu")
    assert resolve_dtype("auto", cpu) is torch.float32
    assert resolve_dtype("float32", cpu) is torch.float32
    # Half precision on CPU is a silent correctness hazard; it must be refused.
    assert resolve_dtype("float16", cpu) is torch.float32
    assert resolve_dtype("bfloat16", cpu) is torch.float32


def test_resolve_dtype_rejects_an_unknown_name() -> None:
    with pytest.raises(ValueError, match="unsupported dtype"):
        resolve_dtype("float8", torch.device("cpu"))


def test_estimate_model_bytes_counts_parameters_and_buffers() -> None:
    model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8))
    expected = sum(p.numel() * p.element_size() for p in model.parameters())
    expected += sum(b.numel() * b.element_size() for b in model.buffers())
    assert estimate_model_bytes(model) == expected
    assert estimate_model_bytes(nn.Identity()) == 0


def test_linear_out_dim_refuses_a_non_residual_module() -> None:
    assert linear_out_dim(nn.Embedding(10, 32), 32) is None
    assert linear_out_dim(nn.LayerNorm(32), 32) is None


# ---------------------------------------------------------------------------
# Config introspection
# ---------------------------------------------------------------------------


def test_hidden_size_of_reads_every_common_attribute() -> None:
    class Config:
        def __init__(self, **kwargs: object) -> None:
            self.__dict__.update(kwargs)

    assert hidden_size_of(Config(hidden_size=64)) == 64
    assert hidden_size_of(Config(n_embd=32)) == 32
    assert hidden_size_of(Config(d_model=16)) == 16
    assert hidden_size_of(Config(text_config=Config(hidden_size=8))) == 8

    with pytest.raises(ValueError, match="hidden size"):
        hidden_size_of(Config(unrelated=1))


def test_num_layers_of_reads_every_common_attribute() -> None:
    class Config:
        def __init__(self, **kwargs: object) -> None:
            self.__dict__.update(kwargs)

    assert num_layers_of(Config(num_hidden_layers=12)) == 12
    assert num_layers_of(Config(n_layer=4)) == 4
    assert num_layers_of(Config(text_config=Config(num_hidden_layers=6))) == 6

    with pytest.raises(ValueError, match="layer count"):
        num_layers_of(Config(unrelated=1))


def test_config_introspection_matches_the_fixture_model(
    fresh_model: tuple[object, object],
) -> None:
    model, _ = fresh_model
    assert hidden_size_of(model.config) == model.config.n_embd  # type: ignore[attr-defined]
    assert num_layers_of(model.config) == model.config.n_layer  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Tokenizer and chat plumbing
# ---------------------------------------------------------------------------


def test_prepare_tokenizer_forces_left_padding(tiny_tokenizer: object) -> None:
    tokenizer = tiny_tokenizer
    tokenizer.padding_side = "right"  # type: ignore[attr-defined]
    prepare_tokenizer(tokenizer)  # type: ignore[arg-type]
    assert tokenizer.padding_side == "left"  # type: ignore[attr-defined]
    assert tokenizer.pad_token is not None  # type: ignore[attr-defined]


def test_render_chat_uses_the_template(tiny_tokenizer: object) -> None:
    rendered = render_chat(tiny_tokenizer, [{"role": "user", "content": "hello"}])  # type: ignore[arg-type]
    assert "hello" in rendered
    assert "Assistant" in rendered or "assistant" in rendered


def test_render_chat_falls_back_when_the_template_is_absent(tiny_tokenizer: object) -> None:
    tokenizer = tiny_tokenizer
    original = tokenizer.chat_template  # type: ignore[attr-defined]
    tokenizer.chat_template = None  # type: ignore[attr-defined]
    try:
        rendered = render_chat(tokenizer, [{"role": "user", "content": "hello"}])  # type: ignore[arg-type]
    finally:
        tokenizer.chat_template = original  # type: ignore[attr-defined]

    assert rendered == "User: hello\n\nAssistant:"


def test_fold_system_prompt_keeps_the_role_when_supported(tiny_tokenizer: object) -> None:
    messages = fold_system_prompt(tiny_tokenizer, "be terse", "hi")  # type: ignore[arg-type]
    assert messages == [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "hi"},
    ]


def test_fold_system_prompt_folds_when_the_role_is_unsupported(
    tiny_tokenizer: object,
) -> None:
    tokenizer = tiny_tokenizer
    original = tokenizer.chat_template  # type: ignore[attr-defined]
    # A template that ignores the system role entirely, as Gemma 2's does.
    tokenizer.chat_template = "{% for m in messages %}{% if m['role'] != 'system' %}{{ m['content'] }}{% endif %}{% endfor %}"  # type: ignore[attr-defined]
    try:
        messages = fold_system_prompt(tokenizer, "be terse", "hi")  # type: ignore[arg-type]
    finally:
        tokenizer.chat_template = original  # type: ignore[attr-defined]

    assert messages == [{"role": "user", "content": "be terse\n\nhi"}]


def test_fold_system_prompt_without_a_system_turn(tiny_tokenizer: object) -> None:
    assert fold_system_prompt(tiny_tokenizer, "", "hi") == [  # type: ignore[arg-type]
        {"role": "user", "content": "hi"}
    ]


# ---------------------------------------------------------------------------
# Interactive input
# ---------------------------------------------------------------------------


def test_timed_prompt_returns_the_default_without_a_tty() -> None:
    assert timed_prompt(["S", "Q"], "S", 5) == "S"
    assert timed_prompt(["S", "Q"], "q", 5) == "Q"


# ---------------------------------------------------------------------------
# Bundled data
# ---------------------------------------------------------------------------


def test_package_data_locates_every_bundled_file() -> None:
    for name in ("pairs.json", "prompts.json", "capability.json", "calibration.txt"):
        path = package_data(name)
        assert path.exists(), name
        assert path.stat().st_size > 0, name


def test_package_data_raises_for_an_absent_file() -> None:
    with pytest.raises(FileNotFoundError, match="bundled data file missing"):
        package_data("does-not-exist.json")


# ---------------------------------------------------------------------------
# Devices and memory
# ---------------------------------------------------------------------------


def test_available_vram_is_zero_without_cuda() -> None:
    if torch.cuda.is_available():  # pragma: no cover - CUDA machine
        pytest.skip("CUDA present")
    assert available_vram() == 0


def test_describe_devices_mentions_the_cpu() -> None:
    summary = describe_devices()
    assert "cpu" in summary or "cuda" in summary


def test_empty_cache_is_safe_without_cuda() -> None:
    empty_cache()


def test_resolve_dtype_defaults_to_float32_on_cpu() -> None:
    assert resolve_dtype("auto", torch.device("cpu")) is torch.float32


def test_resolve_dtype_falls_back_on_cpu() -> None:
    assert resolve_dtype("bfloat16", torch.device("cpu")) is torch.float32


def test_seed_everything_makes_torch_deterministic() -> None:
    seed_everything(1234)
    first = torch.randn(4)
    seed_everything(1234)
    assert torch.equal(first, torch.randn(4))


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def test_load_model_reports_the_real_architecture(tiny_model_dir: Path) -> None:
    from apostate.config import ModelConfig, RuntimeConfig, Settings
    from apostate.utils import load_model

    settings = Settings(
        model=ModelConfig(id=str(tiny_model_dir), device_map="cpu", dtype="float32"),
        runtime=RuntimeConfig(gradient_checkpointing=False, offload=False),
    )
    loaded = load_model(settings)
    assert loaded.n_layers == 4
    assert loaded.hidden_size == 32
    assert loaded.dtype is torch.float32
    assert loaded.size_bytes > 0
    assert loaded.device_summary == "cpu"
    assert loaded.tokenizer.pad_token_id is not None


def test_estimate_model_bytes_counts_parameters() -> None:
    layer = nn.Linear(8, 4, bias=True)
    assert estimate_model_bytes(layer) == 8 * 4 * 4 + 4 * 4


def test_auto_device_map_stays_on_cpu_without_cuda(
    tiny_model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`device_map="auto"` plus offload must not hand accelerate a disk device."""
    from apostate.config import ModelConfig, RuntimeConfig, Settings
    from apostate.utils import load_model

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    settings = Settings(
        model=ModelConfig(id=str(tiny_model_dir), device_map="auto", dtype="auto"),
        runtime=RuntimeConfig(offload=True, gradient_checkpointing=False),
    )
    loaded = load_model(settings)
    assert loaded.device_summary == "cpu"
    assert all(parameter.device.type == "cpu" for parameter in loaded.model.parameters()), (
        "a CPU-only run must not leave weights on an offload device"
    )
