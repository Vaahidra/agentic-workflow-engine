"""A deterministic, scripted model for tests, demos and offline development."""

from __future__ import annotations

import copy
import itertools
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..errors import FakeLLMExhaustedError
from ..messages import Message, ToolCall, Usage
from .base import LLMResponse

ScriptStep = (
    LLMResponse | str | Callable[[Sequence[Message], Sequence[Mapping[str, Any]]], LLMResponse]
)

_ids = itertools.count(1)


def text_response(content: str) -> LLMResponse:
    """A final answer with no tool call."""
    return LLMResponse(content=content, stop_reason="end_turn")


def tool_call_response(
    name: str,
    arguments: Mapping[str, Any] | None = None,
    *,
    call_id: str | None = None,
    content: str = "",
) -> LLMResponse:
    """A response asking for a single tool call."""
    call = ToolCall(id=call_id or f"call_{next(_ids)}", name=name, arguments=dict(arguments or {}))
    return LLMResponse(content=content, tool_calls=(call,), stop_reason="tool_use")


@dataclass(frozen=True, slots=True)
class FakeCall:
    """Snapshot of what the fake model received on one call."""

    messages: list[Message]
    tools: list[dict[str, Any]]


class FakeLLM:
    """Replays a script of responses, one per :meth:`complete` call.

    Each script step is an :class:`LLMResponse`, a plain string (shorthand for a
    final text answer) or a callable ``(messages, tools) -> LLMResponse`` for
    responses that depend on the input. Every call is recorded in :attr:`calls`.

    Args:
        script: Responses to replay, in order.
        repeat_last: Keep replaying the last step once the script is exhausted
            instead of raising :class:`FakeLLMExhaustedError`.
    """

    def __init__(self, script: Iterable[ScriptStep], *, repeat_last: bool = False) -> None:
        self._script = list(script)
        if not self._script:
            raise ValueError("FakeLLM needs at least one scripted response")
        self.repeat_last = repeat_last
        self.calls: list[FakeCall] = []

    @property
    def remaining(self) -> int:
        return max(len(self._script) - len(self.calls), 0)

    def complete(
        self, messages: Sequence[Message], *, tools: Sequence[Mapping[str, Any]] = ()
    ) -> LLMResponse:
        index = len(self.calls)
        if index >= len(self._script):
            if not self.repeat_last:
                raise FakeLLMExhaustedError(
                    f"FakeLLM script has {len(self._script)} responses but call #{index + 1} "
                    "was made"
                )
            index = len(self._script) - 1
        self.calls.append(
            FakeCall(messages=copy.deepcopy(list(messages)), tools=[dict(t) for t in tools])
        )
        step = self._script[index]
        if callable(step):
            response = step(messages, tools)
        elif isinstance(step, str):
            response = text_response(step)
        else:
            response = step
        if response.usage == Usage():
            response = LLMResponse(
                content=response.content,
                tool_calls=response.tool_calls,
                usage=Usage(
                    input_tokens=sum(len(m.content) for m in messages) // 4,
                    output_tokens=len(response.content) // 4,
                ),
                stop_reason=response.stop_reason,
            )
        return response
