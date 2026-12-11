"""Adapter for Anthropic's Messages API.

The ``anthropic`` SDK is an optional dependency, imported lazily the first
time a real client is needed. Install it with::

    uv add "agentic-workflow-engine[anthropic]"

The conversion helpers are pure functions so they can be unit tested without
the SDK or network access.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

from ..messages import Message, ToolCall, Usage
from .base import LLMResponse


def _load_sdk() -> Any:
    try:
        return importlib.import_module("anthropic")
    except ImportError as exc:
        raise ImportError(
            "AnthropicClient requires the optional 'anthropic' package: "
            'install it with `uv add "agentic-workflow-engine[anthropic]"`'
        ) from exc


def to_anthropic_tools(tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
        for t in tools
    ]


def to_anthropic_messages(messages: Sequence[Message]) -> tuple[str | None, list[dict[str, Any]]]:
    """Return ``(system, messages)`` in Messages API format.

    System messages are concatenated into the top-level ``system`` field and
    consecutive tool results are grouped into a single user turn, as the API
    requires every ``tool_result`` to follow its ``tool_use`` in the next message.
    """
    system_parts: list[str] = []
    out: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "system":
            system_parts.append(message.content)
            continue
        if message.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message.tool_call_id,
                "content": message.content,
            }
            if message.is_error:
                block["is_error"] = True
            if out and out[-1]["role"] == "user" and _is_tool_result_turn(out[-1]):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
            continue
        if message.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if message.content:
                blocks.append({"type": "text", "text": message.content})
            blocks += [
                {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                for c in message.tool_calls
            ]
            out.append({"role": "assistant", "content": blocks or message.content})
            continue
        out.append({"role": "user", "content": message.content})
    system = "\n\n".join(p for p in system_parts if p) or None
    return system, out


def _is_tool_result_turn(turn: Mapping[str, Any]) -> bool:
    content = turn["content"]
    return isinstance(content, list) and all(b.get("type") == "tool_result" for b in content)


def from_anthropic_response(response: Any) -> LLMResponse:
    """Convert an SDK ``Message`` object into an :class:`LLMResponse`."""
    texts: list[str] = []
    calls: list[ToolCall] = []
    for block in response.content:
        if block.type == "text":
            texts.append(block.text)
        elif block.type == "tool_use":
            calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))
    usage = getattr(response, "usage", None)
    return LLMResponse(
        content="".join(texts),
        tool_calls=tuple(calls),
        usage=Usage(
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
        ),
        stop_reason=getattr(response, "stop_reason", None),
    )


class AnthropicClient:
    """:class:`~agentic_workflow_engine.llm.base.LLMClient` backed by Claude models.

    Args:
        model: Model identifier, for example ``"claude-sonnet-4-5"``.
        max_tokens: Upper bound on generated tokens per call.
        temperature: Optional sampling temperature.
        client: Pre-built SDK client (or any object exposing ``messages.create``).
            When omitted, ``anthropic.Anthropic(**client_options)`` is created on
            first use; the SDK reads ``ANTHROPIC_API_KEY`` from the environment.
        client_options: Extra keyword arguments forwarded to ``anthropic.Anthropic``.
    """

    def __init__(
        self,
        model: str,
        *,
        max_tokens: int = 1024,
        temperature: float | None = None,
        client: Any | None = None,
        **client_options: Any,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = client
        self._client_options = client_options

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = _load_sdk().Anthropic(**self._client_options)
        return self._client

    def build_request(
        self, messages: Sequence[Message], tools: Sequence[Mapping[str, Any]] = ()
    ) -> dict[str, Any]:
        system, wire_messages = to_anthropic_messages(messages)
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": wire_messages,
        }
        if system:
            request["system"] = system
        if tools:
            request["tools"] = to_anthropic_tools(tools)
        if self.temperature is not None:
            request["temperature"] = self.temperature
        return request

    def complete(
        self, messages: Sequence[Message], *, tools: Sequence[Mapping[str, Any]] = ()
    ) -> LLMResponse:
        response = self.client.messages.create(**self.build_request(messages, tools))
        return from_anthropic_response(response)
