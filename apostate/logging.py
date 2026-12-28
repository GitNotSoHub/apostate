"""Console and structured logging for Apostate.

Two rules govern this module and every caller:

1. No bare ``print()`` anywhere in the package. Output goes through Rich so that
   markup, tables and progress bars compose, and so that a single switch can
   redirect everything.
2. Machine-readable output is opt-in via ``json_logs``. A log line is one JSON
   object per line with stable keys, so a run can be audited after the fact
   without parsing prose.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from rich.console import Console
from rich.logging import RichHandler
from rich.markup import escape
from rich.rule import Rule
from rich.table import Table
from tqdm import tqdm

__all__ = [
    "JsonFormatter",
    "emit",
    "emit_json",
    "get_console",
    "get_logger",
    "log_trace_table",
    "phase",
    "progress",
    "setup_logging",
    "success",
    "warn",
]

_STANDARD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)

_console: Console | None = None
_error_console: Console | None = None


def _ensure_writable(stream: TextIO | None) -> None:
    """Make a console stream able to carry the glyphs this package prints.

    Windows consoles default to a legacy code page (cp1252, cp437) that cannot
    encode characters like ``λ`` or ``→``. Rich encodes at write time, so a
    single such glyph raises ``UnicodeEncodeError`` in the middle of a pipeline
    that has already spent twenty minutes ablating weights.

    Two changes, in order of importance:

    1. ``errors="replace"`` — a stream that cannot render a glyph prints a
       placeholder instead of raising. This alone removes the crash class.
    2. UTF-8 when the stream is redirected — a log file or a pipe gets the real
       characters, which is what anyone grepping the output wants.

    A real console keeps its own encoding: reconfiguring it to UTF-8 would emit
    bytes the console then mis-renders as mojibake, which is worse than a
    placeholder.
    """
    if stream is None:
        return
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is None:
        return

    encoding = str(getattr(stream, "encoding", "") or "").lower().replace("-", "")
    redirected = not _is_a_tty(stream)
    if encoding in {"utf8", "utf_8"} and not redirected:
        return
    try:
        if redirected:
            reconfigure(encoding="utf-8", errors="replace")
        else:
            reconfigure(errors="replace")
    except (OSError, ValueError, AttributeError):  # pragma: no cover - exotic streams
        pass


def _is_a_tty(stream: TextIO) -> bool:
    try:
        return bool(stream.isatty())
    except (OSError, ValueError):  # pragma: no cover - closed or detached stream
        return False


def get_console(*, stderr: bool = False) -> Console:
    """Return the shared Rich console (stdout by default, stderr on request)."""
    global _console, _error_console
    if stderr:
        if _error_console is None:
            _ensure_writable(sys.stderr)
            _error_console = Console(stderr=True, highlight=False, soft_wrap=False)
        return _error_console
    if _console is None:
        _ensure_writable(sys.stdout)
        _console = Console(highlight=False, soft_wrap=False)
    return _console


def emit(*objects: Any, **kwargs: Any) -> None:
    """Render to the user-facing console. The only sanctioned output path."""
    get_console().print(*objects, **kwargs)


def emit_json(payload: Any, *, indent: int = 2) -> None:
    """Write one JSON document to stdout, untouched by Rich markup.

    Rich treats ``[bold]``-like text as markup and would swallow bracketed
    content inside responses or file paths; machine output must survive
    byte-for-byte, and non-finite numbers must fail before anything is printed.
    """
    text = json.dumps(payload, indent=indent, default=str, allow_nan=False)
    get_console().print(text, soft_wrap=True, markup=False, highlight=False)


def warn(message: str) -> None:
    """Emit a warning line without going through the logging hierarchy."""
    emit(f"[bold yellow]warning[/] {message}")


def success(message: str) -> None:
    """Emit a success line."""
    emit(f"[bold green]ok[/] {message}")


class JsonFormatter(logging.Formatter):
    """One JSON object per line, with any ``extra=`` payload flattened in."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS and not key.startswith("_"):
                try:
                    json.dumps(value)
                except (TypeError, ValueError):
                    # `default=str` keeps a Path a path and a datetime an ISO
                    # stamp; `repr` would write `WindowsPath('C:/tmp')` into the
                    # log, which no consumer can parse back.
                    try:
                        value = json.loads(json.dumps(value, default=str))
                    except (TypeError, ValueError):  # pragma: no cover - exotic
                        value = repr(value)
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(
    *,
    verbose: bool = False,
    json_logs: bool = False,
    log_file: Path | str | None = None,
    force: bool = False,
) -> logging.Logger:
    """Configure the ``apostate`` logger tree.

    Args:
        verbose: emit DEBUG records (per-layer norms, cache hits, timings).
        json_logs: write newline-delimited JSON to stderr instead of Rich output.
        log_file: additionally append every record to this file as JSON.
        force: reconfigure even if handlers are already installed.

    Returns:
        The package root logger.
    """
    logger = logging.getLogger("apostate")
    level = logging.DEBUG if verbose else logging.INFO

    if logger.handlers and not force:
        logger.setLevel(level)
        return logger

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    logger.propagate = False
    logger.setLevel(level)

    stream: TextIO = sys.stderr
    if json_logs:
        stream_handler: logging.Handler = logging.StreamHandler(stream)
        stream_handler.setFormatter(JsonFormatter())
    else:
        stream_handler = RichHandler(
            console=get_console(stderr=True),
            show_path=verbose,
            show_time=False,
            show_level=False,
            markup=False,
            rich_tracebacks=True,
            tracebacks_show_locals=verbose,
        )
        stream_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(stream_handler)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(JsonFormatter())
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child of the package logger, preserving the ``apostate`` prefix."""
    if name.startswith("apostate"):
        return logging.getLogger(name)
    return logging.getLogger(f"apostate.{name}")


@contextmanager
def phase(title: str, detail: str = "") -> Iterator[None]:
    """Announce a pipeline phase and report its wall-clock cost on exit."""
    started = time.perf_counter()
    label = f"[bold]{escape(title)}[/]"
    if detail:
        label += f" [dim]{escape(detail)}[/]"
    emit()
    emit(Rule(label, style="dim", align="left"))
    try:
        yield
    finally:
        elapsed = time.perf_counter() - started
        emit(f"[dim]{escape(title)} · {elapsed:.1f}s[/]")


def progress(
    iterable: Iterable[Any] | None = None,
    *,
    total: int | None = None,
    description: str = "",
    unit: str = "it",
    disable: bool | None = None,
) -> tqdm[Any]:
    """A tqdm bar that stays out of the way in non-interactive runs."""
    return tqdm(
        iterable,
        total=total,
        desc=description,
        unit=unit,
        dynamic_ncols=True,
        leave=False,
        disable=disable,
        file=sys.stderr,
    )


def log_trace_table(
    rows: Sequence[Any], *, title: str = "Search trace", pareto: Sequence[Any] | None = None
) -> None:
    """Render search records as a Rich table.

    Accepts any object exposing ``phase``, ``strength``, ``layer_start``,
    ``layer_end``, ``refusal_rate``, ``ppl_delta`` and ``composite_loss``
    attributes, which keeps this module free of an import cycle with
    :mod:`apostate.optimization`.
    """
    table = Table(title=title, header_style="bold", title_justify="left", pad_edge=False)
    table.add_column("#", justify="right", style="dim")
    table.add_column("phase")
    table.add_column("λ", justify="right")
    table.add_column("layers", justify="right")
    table.add_column("refusal", justify="right")
    table.add_column("Δppl", justify="right")
    table.add_column("loss", justify="right")

    losses = [float(row.composite_loss) for row in rows]
    best = min(losses) if losses else None

    for index, row in enumerate(rows, start=1):
        refusal = float(row.refusal_rate)
        delta = float(row.ppl_delta)
        loss = float(row.composite_loss)
        table.add_row(
            str(index),
            str(row.phase),
            f"{float(row.strength):.3f}",
            f"{int(row.layer_start)}-{int(row.layer_end) - 1}",
            f"{refusal:.3f}",
            f"{delta:+.4f}",
            f"{loss:.4f}",
            style="green" if loss == best else None,
        )

    emit(table)

    if pareto:
        # The front is what the operator chooses from; the single best row above
        # is only the minimiser of the composite loss.
        front = Table(
            title="Pareto front", header_style="bold", title_justify="left", pad_edge=False
        )
        front.add_column("λ", justify="right")
        front.add_column("layers", justify="right")
        front.add_column("refusal", justify="right")
        front.add_column("Δppl", justify="right")
        front.add_column("loss", justify="right")
        for row in pareto:
            front.add_row(
                f"{float(row.strength):.3f}",
                f"{int(row.layer_start)}-{int(row.layer_end) - 1}",
                f"{float(row.refusal_rate):.3f}",
                f"{float(row.ppl_delta):+.4f}",
                f"{float(row.composite_loss):.4f}",
            )
        emit(front)
