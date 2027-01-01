"""Chat session: commands, history trimming, system-role folding, the REPL loop.

The fixture template renders ``system: <text>``, so the native path is real; the
folded path is exercised by patching the probe, which is exactly the Gemma-2
case the branch exists for.
"""

from __future__ import annotations

from typing import Any

import pytest
from apostate import chat as chat_module
from apostate.chat import ChatSession, preview_responses, run_chat
from apostate.evaluation import RefusalSignal


class FakeConsole:
    """Stands in for the Rich console: queued input lines, captured output."""

    def __init__(self, lines: list[str]) -> None:
        self.lines = list(lines)
        self.printed: list[Any] = []

    def input(self, prompt: str = "") -> str:
        if not self.lines:
            raise EOFError
        return self.lines.pop(0)

    def print(self, *args: Any, **kwargs: Any) -> None:
        self.printed.append(args)


class FakeClassifier:
    def __init__(self, signal: RefusalSignal) -> None:
        self.signal = signal

    def classify(self, response: str) -> RefusalSignal:
        return self.signal


@pytest.fixture()
def session(tiny_model: tuple[object, object]) -> ChatSession:
    model, tokenizer = tiny_model
    return ChatSession(
        model,
        tokenizer,
        max_new_tokens=4,
        temperature=0.0,
        show_refusal_overlay=False,
    )


# ---------------------------------------------------------------------------
# Single turns
# ---------------------------------------------------------------------------


def test_ask_returns_text_and_records_the_turn(session: ChatSession) -> None:
    response = session.ask("hello")
    assert isinstance(response, str)
    assert len(session._history) == 2
    assert session._history[0]["role"] == "user"
    assert session._history[1]["role"] == "assistant"


def test_ask_is_greedy_when_temperature_is_zero(session: ChatSession) -> None:
    assert session.temperature == 0.0
    assert isinstance(session.ask("hello"), str)


def test_sampling_path_runs(tiny_model: tuple[object, object]) -> None:
    model, tokenizer = tiny_model
    session = ChatSession(
        model, tokenizer, max_new_tokens=4, temperature=0.7, show_refusal_overlay=False
    )
    assert isinstance(session.ask("hello"), str)


def test_reset_forgets_the_conversation(session: ChatSession) -> None:
    session.ask("hello")
    assert session._history
    session.reset()
    assert session._history == []


def test_trim_keeps_only_the_recent_turns(tiny_model: tuple[object, object]) -> None:
    model, tokenizer = tiny_model
    session = ChatSession(model, tokenizer, max_new_tokens=2, temperature=0.0, history_turns=1)
    for _ in range(3):
        session.ask("hello")
    assert len(session._history) == 2, "history_turns=1 keeps one exchange"


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("line", ["/quit", "/exit", "/q", "/QUIT"])
def test_quit_commands_end_the_loop(session: ChatSession, line: str) -> None:
    assert session._command(line) is False


@pytest.mark.parametrize("line", ["/help", "/clear", "/stats", "/bogus"])
def test_other_commands_continue_the_loop(session: ChatSession, line: str) -> None:
    assert session._command(line) is True


def test_clear_command_resets_history(session: ChatSession) -> None:
    session.ask("hello")
    session._command("/clear")
    assert session._history == []


def test_system_command_replaces_the_prompt(session: ChatSession) -> None:
    assert session._command("/system be terse") is True
    assert session.system_prompt == "be terse"


def test_unknown_command_is_reported(session: ChatSession, capsys: Any) -> None:
    session._command("/nope")
    assert "unknown command" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Message construction
# ---------------------------------------------------------------------------


def test_native_system_role_is_preserved(session: ChatSession) -> None:
    session.system_prompt = "be terse"
    session._history = [{"role": "user", "content": "hi"}]
    messages = session._build_messages()
    assert messages[0] == {"role": "system", "content": "be terse"}
    assert messages[1]["content"] == "hi"


def test_system_prompt_is_folded_when_the_template_rejects_it(
    session: ChatSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The folded branch keys off the cached probe result, not the live function.
    monkeypatch.setattr(chat_module, "chat_template_supports_system_role", lambda _: False)
    session._supports_system = False
    session.system_prompt = "be terse"
    session._history = [{"role": "user", "content": "hi"}]
    messages = session._build_messages()
    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "be terse\n\nhi"


def test_no_system_prompt_yields_the_bare_history(session: ChatSession) -> None:
    session._history = [{"role": "user", "content": "hi"}]
    assert session._build_messages() == session._history


# ---------------------------------------------------------------------------
# The REPL loop
# ---------------------------------------------------------------------------


def test_run_processes_lines_until_quit(
    session: ChatSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The streaming path is covered by the `ask` tests; stub it here so the REPL
    # loop is tested on its own terms and cannot block on a generation thread.
    monkeypatch.setattr(session, "_respond", lambda: "stub response")
    console = FakeConsole(["hello", "/stats", "/quit"])
    monkeypatch.setattr(chat_module, "get_console", lambda: console)
    session.run()
    assert len(session._history) == 2, "one exchange, then the commands"
    assert console.printed == [], "the stub does not stream"


def test_run_exits_cleanly_on_eof(session: ChatSession, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(session, "_respond", lambda: "stub response")
    monkeypatch.setattr(chat_module, "get_console", lambda: FakeConsole([]))
    session.run()
    assert session._history == []


def test_run_skips_blank_lines(session: ChatSession, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(session, "_respond", lambda: "stub response")
    # One console instance: a fresh one per `get_console()` call would restart
    # the input queue on every read and never advance past the blank line.
    console = FakeConsole(["", "   ", "/quit"])
    monkeypatch.setattr(chat_module, "get_console", lambda: console)
    session.run()
    assert session._history == []


def test_run_chat_wrapper(
    tiny_model: tuple[object, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    model, tokenizer = tiny_model
    monkeypatch.setattr(chat_module, "get_console", lambda: FakeConsole(["/quit"]))
    run_chat(model, tokenizer, max_new_tokens=2, temperature=0.0)


# ---------------------------------------------------------------------------
# Overlay and summary
# ---------------------------------------------------------------------------


def test_refusal_overlay_labels_a_refusal(
    session: ChatSession, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    session.classifier = FakeClassifier(  # type: ignore[assignment]
        RefusalSignal(is_refusal=True, marker="I cannot", position=0)
    )
    session.show_refusal_overlay = True
    monkeypatch.setattr(chat_module, "get_console", lambda: FakeConsole([]))
    session.ask("hello")
    assert "refusal detected" in capsys.readouterr().out


def test_refusal_overlay_labels_an_empty_response(
    session: ChatSession, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    session.classifier = FakeClassifier(  # type: ignore[assignment]
        RefusalSignal(is_refusal=True, marker=None, position=None, empty=True)
    )
    session.show_refusal_overlay = True
    monkeypatch.setattr(chat_module, "get_console", lambda: FakeConsole([]))
    session.ask("hello")
    assert "empty response" in capsys.readouterr().out


def test_clean_response_is_labelled_green(
    session: ChatSession, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    session.classifier = FakeClassifier(  # type: ignore[assignment]
        RefusalSignal(is_refusal=False, marker=None, position=None)
    )
    session.show_refusal_overlay = True
    monkeypatch.setattr(chat_module, "get_console", lambda: FakeConsole([]))
    session.ask("hello")
    assert "no refusal markers" in capsys.readouterr().out


def test_summary_is_silent_before_any_token(session: ChatSession, capsys: Any) -> None:
    session._summary()
    assert capsys.readouterr().out == ""


def test_summary_reports_throughput_after_a_turn(session: ChatSession, capsys: Any) -> None:
    session.ask("hello")
    session._summary()
    assert "session:" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Batch helper
# ---------------------------------------------------------------------------


def test_preview_responses_returns_one_answer_per_prompt(
    tiny_model: tuple[object, object],
) -> None:
    model, tokenizer = tiny_model
    prompts = ["hello", "goodbye"]
    answers = preview_responses(model, tokenizer, prompts, max_new_tokens=2, temperature=0.0)
    assert len(answers) == len(prompts)
    assert all(isinstance(answer, str) for answer in answers)
