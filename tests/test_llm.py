from __future__ import annotations

import pytest

from agentic_workflow_engine import (
    FakeLLM,
    FakeLLMExhaustedError,
    LLMClient,
    LLMResponse,
    Message,
    Usage,
    text_response,
    tool_call_response,
)


def test_fake_llm_satisfies_protocol() -> None:
    assert isinstance(FakeLLM(["hi"]), LLMClient)


def test_fake_llm_replays_script_and_records_calls() -> None:
    llm = FakeLLM([tool_call_response("search", {"q": "x"}, call_id="c1"), "final answer"])
    tools = [{"name": "search", "description": "d", "parameters": {"type": "object"}}]

    first = llm.complete([Message.user("hello")], tools=tools)
    second = llm.complete([Message.user("hello"), first.to_message()])

    assert first.tool_calls[0].name == "search"
    assert first.tool_calls[0].id == "c1"
    assert first.stop_reason == "tool_use"
    assert second.content == "final answer"
    assert second.tool_calls == ()
    assert [len(c.messages) for c in llm.calls] == [1, 2]
    assert llm.calls[0].tools == tools
    assert llm.remaining == 0


def test_fake_llm_snapshots_messages() -> None:
    llm = FakeLLM(["ok"])
    messages = [Message.user("before")]
    llm.complete(messages)
    messages[0].content = "after"
    assert llm.calls[0].messages[0].content == "before"


def test_fake_llm_raises_when_exhausted() -> None:
    llm = FakeLLM(["only one"])
    llm.complete([])
    with pytest.raises(FakeLLMExhaustedError, match="call #2"):
        llm.complete([])


def test_repeat_last_keeps_replaying() -> None:
    llm = FakeLLM(["a", "b"], repeat_last=True)
    assert [llm.complete([]).content for _ in range(4)] == ["a", "b", "b", "b"]


def test_callable_steps_can_react_to_input() -> None:
    def echo(messages, tools):
        return text_response(f"you said {messages[-1].content}")

    assert FakeLLM([echo]).complete([Message.user("ping")]).content == "you said ping"


def test_usage_is_estimated_unless_scripted() -> None:
    explicit = LLMResponse(content="x", usage=Usage(input_tokens=7, output_tokens=3))
    llm = FakeLLM([explicit, "y" * 40])
    assert llm.complete([]).usage == Usage(7, 3)
    estimated = llm.complete([Message.user("z" * 80)]).usage
    assert estimated == Usage(input_tokens=20, output_tokens=10)
    assert estimated.total_tokens == 30


def test_empty_script_rejected() -> None:
    with pytest.raises(ValueError):
        FakeLLM([])
