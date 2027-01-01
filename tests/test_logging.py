"""Logging: encoding safety, JSON records, and the trace table."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from apostate import logging as apostate_logging
from apostate.logging import (
    JsonFormatter,
    emit,
    get_console,
    log_trace_table,
    phase,
    progress,
    setup_logging,
    warn,
)

# ---------------------------------------------------------------------------
# Encoding safety
# ---------------------------------------------------------------------------


def _cp1252_stream(*, tty: bool) -> io.TextIOWrapper:
    """A text stream on a legacy Windows code page, as the console really is."""
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252", newline="")
    stream.isatty = lambda: tty  # type: ignore[method-assign]
    return stream


def test_a_redirected_stream_is_switched_to_utf8() -> None:
    """A log file must receive the real glyph, not a placeholder."""
    stream = _cp1252_stream(tty=False)
    apostate_logging._ensure_writable(stream)

    assert stream.encoding.lower().replace("-", "") == "utf8"
    stream.write("λ")
    stream.flush()
    assert stream.buffer.getvalue() == "λ".encode()


def test_a_tty_keeps_its_encoding_and_only_gains_replace() -> None:
    """Re-encoding a console to UTF-8 would render mojibake; replace instead."""
    stream = _cp1252_stream(tty=True)
    apostate_logging._ensure_writable(stream)

    assert stream.encoding.lower() == "cp1252"
    # The whole point: an unencodable glyph must not raise.
    stream.write("λ")
    stream.flush()
    assert stream.buffer.getvalue() == b"?"


def test_ensure_writable_tolerates_a_stream_without_reconfigure() -> None:
    class Bare:
        encoding = "cp1252"

        def isatty(self) -> bool:
            return False

    apostate_logging._ensure_writable(Bare())  # type: ignore[arg-type]


def test_emit_survives_a_legacy_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """The regression this guards: a λ in a phase banner killed a full run."""
    stream = _cp1252_stream(tty=False)
    monkeypatch.setattr(apostate_logging, "_console", None)
    monkeypatch.setattr("sys.stdout", stream)

    emit("λ=1.000")
    with phase("applying ablation", "λ=1.000"):
        pass
    warn("λ is fine")
    stream.flush()

    assert "λ=1.000".encode() in stream.buffer.getvalue()


# ---------------------------------------------------------------------------
# Structured records
# ---------------------------------------------------------------------------


def test_json_formatter_emits_one_object_per_record() -> None:
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="apostate.test",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="batch degraded",
        args=(),
        exc_info=None,
    )
    record.batch_size = 4
    record.event = "oom_backoff"

    payload = json.loads(formatter.format(record))

    assert payload["level"] == "warning"
    assert payload["logger"] == "apostate.test"
    assert payload["message"] == "batch degraded"
    assert payload["batch_size"] == 4
    assert payload["event"] == "oom_backoff"
    assert payload["ts"].endswith("+00:00")


def test_json_formatter_stringifies_unserialisable_extras() -> None:
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="apostate.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="m",
        args=(),
        exc_info=None,
    )
    record.path = Path("C:/tmp/thing")  # type: ignore[attr-defined]

    payload = json.loads(formatter.format(record))
    assert payload["path"] == str(Path("C:/tmp/thing"))


def test_json_formatter_includes_the_traceback() -> None:
    formatter = JsonFormatter()
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        import sys

        record = logging.LogRecord(
            name="apostate.test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="failed",
            args=(),
            exc_info=sys.exc_info(),
        )

    payload = json.loads(formatter.format(record))
    assert "RuntimeError: boom" in payload["exception"]


def test_setup_logging_writes_json_to_a_file(tmp_path: Path) -> None:
    log_file = tmp_path / "run.jsonl"
    logger = setup_logging(verbose=True, json_logs=True, log_file=log_file, force=True)
    logger.info("first")
    logger.debug("second", extra={"phase": "search"})

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    records = [json.loads(line) for line in lines]
    assert [record["message"] for record in records] == ["first", "second"]
    assert records[1]["phase"] == "search"

    setup_logging(force=True)  # leave the root logger clean for other tests


def test_get_logger_keeps_the_package_prefix() -> None:
    assert apostate_logging.get_logger("search").name == "apostate.search"
    assert apostate_logging.get_logger("apostate.search").name == "apostate.search"


# ---------------------------------------------------------------------------
# Presentation
# ---------------------------------------------------------------------------


def test_progress_bar_can_be_disabled() -> None:
    bar = progress([1, 2, 3], description="test", disable=True)
    assert bar.disable is True
    assert list(bar) == [1, 2, 3]


def test_log_trace_table_marks_the_best_row(capsys: pytest.CaptureFixture[str]) -> None:
    rows = [
        SimpleNamespace(
            phase="strength",
            strength=0.9,
            layer_start=2,
            layer_end=12,
            refusal_rate=0.2,
            ppl_delta=0.01,
            composite_loss=0.143,
        ),
        SimpleNamespace(
            phase="refine",
            strength=1.1,
            layer_start=2,
            layer_end=12,
            refusal_rate=0.0,
            ppl_delta=0.02,
            composite_loss=0.006,
        ),
    ]
    apostate_logging._console = None
    log_trace_table(rows)

    output = capsys.readouterr().out
    assert "strength" in output and "refine" in output
    assert "0.1430" in output and "0.0060" in output
    # Layer end is rendered inclusively: 2..11, not 2..12.
    assert "2-11" in output
    apostate_logging._console = None


def test_get_console_caches_per_stream() -> None:
    apostate_logging._console = None
    apostate_logging._error_console = None
    assert get_console() is get_console()
    assert get_console(stderr=True) is get_console(stderr=True)
    assert get_console() is not get_console(stderr=True)
    apostate_logging._console = None
    apostate_logging._error_console = None
