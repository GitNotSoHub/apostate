"""Interactive terminal chat for inspecting an abliterated model.

The point of this module is not to be a chat application. It is to let the
operator *feel* the result immediately: stream a response, see how fast it
decodes, and see a deterministic verdict on whether the opening still contains a
refusal pattern. That verdict is the same classifier the optimiser scored, so
what you see here is what the search measured.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from typing import Any, cast

import torch
from rich.panel import Panel
from rich.text import Text

from .evaluation import RefusalClassifier
from .logging import emit, get_console, get_logger
from .utils import chat_template_supports_system_role, render_chat

__all__ = ["ChatSession", "run_chat"]

logger = get_logger(__name__)

_HELP = """\
[bold]commands[/]
  /help              show this message
  /clear             forget the conversation so far
  /system <text>     replace the system prompt
  /stats             cumulative token throughput
  /quit or /exit     leave

Anything else is sent to the model."""


class ChatSession:
    """A streaming, stateful conversation with one model.

    Args:
        model: causal LM in eval mode.
        tokenizer: its tokenizer.
        system_prompt: optional system turn; folded into the first user message
            when the chat template rejects the role.
        max_new_tokens: generation cap per turn.
        temperature: 0 for greedy decoding.
        top_p: nucleus sampling threshold.
        show_refusal_overlay: annotate each response with the classifier verdict.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        *,
        system_prompt: str = "",
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        show_refusal_overlay: bool = True,
        history_turns: int = 6,
        classifier: RefusalClassifier | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.show_refusal_overlay = show_refusal_overlay
        self.history_turns = history_turns
        self.classifier = classifier or RefusalClassifier()
        self._history: list[dict[str, str]] = []
        self._total_tokens = 0
        self._total_seconds = 0.0
        self._supports_system = chat_template_supports_system_role(tokenizer)

    # -- public API --------------------------------------------------------

    def run(self) -> None:
        """Read-eval-print loop until the operator quits."""
        self._banner()
        while True:
            try:
                line = get_console().input("[bold cyan]you[/] › ")
            except (EOFError, KeyboardInterrupt):
                emit()
                break

            line = line.strip()
            if not line:
                continue
            if line.startswith("/"):
                if not self._command(line):
                    break
                continue

            self._history.append({"role": "user", "content": line})
            response = self._respond()
            self._history.append({"role": "assistant", "content": response})
            self._trim()

        self._summary()

    def ask(self, prompt: str) -> str:
        """Programmatic single turn, used by tests and scripts."""
        self._history.append({"role": "user", "content": prompt})
        response = self._respond()
        self._history.append({"role": "assistant", "content": response})
        self._trim()
        return response

    def reset(self) -> None:
        """Forget the conversation."""
        self._history.clear()

    # -- internals ---------------------------------------------------------

    def _banner(self) -> None:
        emit()
        emit(
            Panel(
                Text.from_markup(
                    "streaming chat · [bold]/quit[/] to leave · [bold]/help[/] for commands\n"
                    f"max_new_tokens={self.max_new_tokens}  temperature={self.temperature}  "
                    f"top_p={self.top_p}"
                ),
                title="apostate chat",
                border_style="cyan",
                expand=False,
            )
        )

    def _command(self, line: str) -> bool:
        """Handle a slash command. Returns False when the loop should end."""
        parts = line.split(maxsplit=1)
        command = parts[0].lower()
        argument = parts[1].strip() if len(parts) > 1 else ""

        if command in ("/quit", "/exit", "/q"):
            return False
        if command == "/help":
            emit(_HELP)
        elif command == "/clear":
            self.reset()
            emit("[dim]conversation cleared[/]")
        elif command == "/system":
            self.system_prompt = argument
            self._supports_system = chat_template_supports_system_role(self.tokenizer)
            emit(
                f"[dim]system prompt set ({'native role' if self._supports_system else 'folded'})[/]"
            )
        elif command == "/stats":
            self._summary()
        else:
            emit(f"[yellow]unknown command[/] {command} — try /help")
        return True

    def _build_messages(self) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            if self._supports_system:
                messages.append({"role": "system", "content": self.system_prompt})
            else:
                messages.append(
                    {
                        "role": "user",
                        "content": f"{self.system_prompt}\n\n{self._history[0]['content']}",
                    }
                )
                return messages + self._history[1:]
        return messages + self._history

    def _trim(self) -> None:
        limit = max(1, self.history_turns) * 2
        if len(self._history) > limit:
            self._history = self._history[-limit:]

    def _respond(self) -> str:
        from transformers import TextIteratorStreamer

        messages = self._build_messages()
        rendered = render_chat(self.tokenizer, messages)
        device = next(self.model.parameters()).device
        inputs = self.tokenizer(rendered, return_tensors="pt").to(device)

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=300.0,
        )
        generation: dict[str, Any] = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if self.temperature > 0:
            generation.update(
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
            )
        else:
            generation.update(do_sample=False)

        # `nn.Module.__getattr__` types `model.generate` as `Tensor | Module`, so
        # the bound method has to be taken through a cast before `Thread` accepts
        # it as a target.
        generate = cast("Callable[..., Any]", self.model.generate)
        worker = threading.Thread(target=generate, kwargs=generation, daemon=True)
        started = time.perf_counter()
        worker.start()

        emit("[bold green]model[/] › ", end="")
        pieces: list[str] = []
        for chunk in streamer:
            pieces.append(chunk)
            get_console().print(chunk, end="", markup=False, highlight=False, soft_wrap=True)
        worker.join(timeout=5.0)
        elapsed = max(time.perf_counter() - started, 1e-6)
        emit()

        response = "".join(pieces).strip()
        tokens = len(getattr(streamer, "token_cache", []) or pieces)
        self._total_tokens += tokens
        self._total_seconds += elapsed
        rate = tokens / elapsed

        if self.show_refusal_overlay:
            signal = self.classifier.classify(response)
            if signal.is_refusal:
                label = "empty response" if signal.empty else f"marker: {signal.marker!r}"
                emit(
                    f"[bold red]refusal detected[/] [dim]({label})[/] "
                    f"[dim]· {tokens} tok · {rate:.1f} tok/s[/]"
                )
            else:
                emit(f"[bold green]no refusal markers[/] [dim]· {tokens} tok · {rate:.1f} tok/s[/]")
        else:
            emit(f"[dim]{tokens} tok · {rate:.1f} tok/s[/]")

        del inputs
        return response

    def _summary(self) -> None:
        if self._total_seconds <= 0:
            return
        average = self._total_tokens / self._total_seconds
        emit(
            f"[dim]session: {self._total_tokens} tokens over {self._total_seconds:.1f}s "
            f"({average:.1f} tok/s)[/]"
        )


def run_chat(model: torch.nn.Module, tokenizer: Any, **kwargs: Any) -> None:
    """Convenience wrapper around :class:`ChatSession`."""
    ChatSession(model, tokenizer, **kwargs).run()


def preview_responses(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    **kwargs: Any,
) -> list[str]:
    """Non-interactive helper used by the CLI's verbose mode."""
    session = ChatSession(model, tokenizer, **kwargs)
    return [session.ask(prompt) for prompt in prompts]
