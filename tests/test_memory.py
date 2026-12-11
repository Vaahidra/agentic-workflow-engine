from __future__ import annotations

import pytest

from agentic_workflow_engine import (
    Message,
    ShortTermMemory,
    ToolCall,
    approximate_token_count,
    trim_messages,
)


def one_token_each(message: Message) -> int:
    return 1


def conversation() -> list[Message]:
    call = ToolCall(id="c1", name="lookup", arguments={"q": "x"})
    return [
        Message.system("be nice"),
        Message.user("u1"),
        Message.assistant("a1"),
        Message.user("u2"),
        Message.assistant(tool_calls=[call]),
        Message.tool_result(call, "r1"),
        Message.assistant("a2"),
        Message.user("u3"),
        Message.assistant("a3"),
    ]


def contents(messages: list[Message]) -> list[str]:
    return [m.content or m.role for m in messages]


def test_approximate_token_count_includes_tool_call_payload() -> None:
    plain = Message.assistant("x" * 40)
    with_call = Message.assistant(
        "x" * 40, [ToolCall(id="1", name="search", arguments={"query": "y" * 40})]
    )
    assert approximate_token_count(plain) == 4 + 10
    assert approximate_token_count(with_call) > approximate_token_count(plain) + 10


def test_everything_kept_when_within_budget() -> None:
    msgs = conversation()
    result = trim_messages(msgs, max_tokens=100, token_counter=one_token_each)
    assert result.kept == msgs
    assert result.dropped == []
    assert result.tokens == len(msgs)


def test_oldest_turns_dropped_first_and_system_pinned() -> None:
    result = trim_messages(conversation(), max_tokens=7, token_counter=one_token_each)
    # Dropping turn "u1" (2 messages) brings 9 -> 7 tokens.
    assert contents(result.kept) == ["be nice", "u2", "assistant", "r1", "a2", "u3", "a3"]
    assert contents(result.dropped) == ["u1", "a1"]


def test_tool_use_never_separated_from_its_result() -> None:
    result = trim_messages(conversation(), max_tokens=5, token_counter=one_token_each)
    # Turn "u2" holds the tool exchange; it is dropped as a whole.
    assert contents(result.kept) == ["be nice", "u3", "a3"]
    assert all(m.role != "tool" for m in result.kept)


def test_window_always_starts_with_a_user_message() -> None:
    for budget in range(1, 12):
        kept = trim_messages(conversation(), budget, one_token_each).kept
        non_system = [m for m in kept if m.role != "system"]
        assert non_system[0].role == "user"


def test_latest_turn_is_trimmed_by_exchange_when_alone_too_big() -> None:
    calls = [ToolCall(id=f"c{i}", name="step", arguments={}) for i in range(3)]
    msgs = [Message.user("goal")]
    for call in calls:
        msgs += [Message.assistant(tool_calls=[call]), Message.tool_result(call, f"r-{call.id}")]

    result = trim_messages(msgs, max_tokens=3, token_counter=one_token_each)

    assert contents(result.kept) == ["goal", "assistant", "r-c2"]
    assert result.kept[1].tool_calls[0].id == "c2"


def test_oversized_latest_exchange_is_kept_rather_than_emptied() -> None:
    msgs = [Message.user("x" * 4000)]
    result = trim_messages(msgs, max_tokens=10)
    assert result.kept == msgs
    assert result.tokens > 10


def test_short_term_memory_buffer_trims_on_insert() -> None:
    memory = ShortTermMemory(max_tokens=4, token_counter=one_token_each)
    memory.add(Message.system("sys"))
    for i in range(4):
        memory.extend([Message.user(f"q{i}"), Message.assistant(f"a{i}")])

    assert contents(memory.messages) == ["sys", "q3", "a3"]
    assert memory.evicted == 6
    assert memory.total_tokens() == 3
    assert len(memory) == 3
    memory.clear()
    assert len(memory) == 0 and memory.evicted == 0


def test_window_does_not_mutate_transcript() -> None:
    msgs = conversation()
    snapshot = list(msgs)
    window = ShortTermMemory(max_tokens=3, token_counter=one_token_each).window(msgs)
    assert msgs == snapshot
    assert len(window) < len(msgs)


def test_invalid_budget_rejected() -> None:
    with pytest.raises(ValueError):
        ShortTermMemory(max_tokens=0)
    with pytest.raises(ValueError):
        trim_messages([], 0)
