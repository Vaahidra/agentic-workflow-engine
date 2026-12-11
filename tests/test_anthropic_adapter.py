"""The Anthropic adapter is tested with stand-in objects only: no SDK, no network."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from agentic_workflow_engine import Message, ToolCall, ToolRegistry, Usage, tool
from agentic_workflow_engine.llm.anthropic import (
    AnthropicClient,
    from_anthropic_response,
    to_anthropic_messages,
    to_anthropic_tools,
)


@tool
def weather(city: str) -> str:
    """Current weather for a city."""
    return "sunny"


class RecordingMessages:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.requests: list[dict[str, Any]] = []

    def create(self, **request: Any) -> Any:
        self.requests.append(request)
        return self.response


def sdk_response(*blocks: Any, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        content=list(blocks),
        usage=SimpleNamespace(input_tokens=12, output_tokens=5),
        stop_reason=stop_reason,
    )


def test_messages_conversion_extracts_system_and_groups_tool_results() -> None:
    c1 = ToolCall("tu_1", "weather", {"city": "Paris"})
    c2 = ToolCall("tu_2", "weather", {"city": "Oslo"})
    system, wire = to_anthropic_messages(
        [
            Message.system("Be brief."),
            Message.user("Weather in Paris and Oslo?"),
            Message.assistant("Checking.", [c1, c2]),
            Message.tool_result(c1, "sunny"),
            Message.tool_result(c2, "boom", is_error=True),
            Message.assistant("Paris sunny, Oslo unknown."),
        ]
    )

    assert system == "Be brief."
    assert wire == [
        {"role": "user", "content": "Weather in Paris and Oslo?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "id": "tu_1", "name": "weather", "input": {"city": "Paris"}},
                {"type": "tool_use", "id": "tu_2", "name": "weather", "input": {"city": "Oslo"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "tu_1", "content": "sunny"},
                {"type": "tool_result", "tool_use_id": "tu_2", "content": "boom", "is_error": True},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "Paris sunny, Oslo unknown."}]},
    ]


def test_no_system_message_yields_none() -> None:
    assert to_anthropic_messages([Message.user("hi")])[0] is None


def test_tools_conversion_uses_input_schema() -> None:
    [converted] = to_anthropic_tools(ToolRegistry([weather]).schemas())
    assert converted == {
        "name": "weather",
        "description": "Current weather for a city.",
        "input_schema": weather.parameters,
    }


def test_response_parsing() -> None:
    response = sdk_response(
        SimpleNamespace(type="text", text="Let me check."),
        SimpleNamespace(type="tool_use", id="tu_9", name="weather", input={"city": "Rome"}),
        stop_reason="tool_use",
    )
    parsed = from_anthropic_response(response)
    assert parsed.content == "Let me check."
    assert parsed.tool_calls == (ToolCall("tu_9", "weather", {"city": "Rome"}),)
    assert parsed.usage == Usage(12, 5)
    assert parsed.stop_reason == "tool_use"


def test_complete_sends_request_through_injected_client() -> None:
    messages_api = RecordingMessages(sdk_response(SimpleNamespace(type="text", text="Hello!")))
    client = AnthropicClient(
        "test-model", max_tokens=256, temperature=0.2, client=SimpleNamespace(messages=messages_api)
    )

    response = client.complete(
        [Message.system("sys"), Message.user("hi")], tools=ToolRegistry([weather]).schemas()
    )

    assert response.content == "Hello!"
    [request] = messages_api.requests
    assert request["model"] == "test-model"
    assert request["max_tokens"] == 256
    assert request["temperature"] == 0.2
    assert request["system"] == "sys"
    assert request["messages"] == [{"role": "user", "content": "hi"}]
    assert request["tools"][0]["name"] == "weather"


def test_sdk_is_imported_lazily_with_helpful_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "anthropic", None)  # makes `import anthropic` fail
    client = AnthropicClient("test-model")  # construction must not import the SDK
    with pytest.raises(ImportError, match=r"agentic-workflow-engine\[anthropic\]"):
        client.complete([Message.user("hi")])


def test_lazy_client_creation_forwards_options(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[dict[str, Any]] = []
    messages_api = RecordingMessages(sdk_response(SimpleNamespace(type="text", text="ok")))

    def fake_anthropic(**options: Any) -> SimpleNamespace:
        created.append(options)
        return SimpleNamespace(messages=messages_api)

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=fake_anthropic))
    client = AnthropicClient("test-model", timeout=5.0)
    client.complete([Message.user("hi")])
    client.complete([Message.user("again")])

    assert created == [{"timeout": 5.0}]
    assert len(messages_api.requests) == 2
