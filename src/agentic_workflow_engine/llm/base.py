"""The provider-neutral contract every model adapter implements."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..messages import Message, ToolCall, Usage


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """What a model returned for one call."""

    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: Usage = field(default_factory=Usage)
    stop_reason: str | None = None

    def to_message(self) -> Message:
        return Message.assistant(self.content, list(self.tool_calls))


@runtime_checkable
class LLMClient(Protocol):
    """Anything able to turn a transcript (and tool definitions) into a response.

    ``tools`` are provider-neutral definitions ``{"name", "description",
    "parameters"}`` as produced by :meth:`ToolRegistry.schemas`; adapters
    translate them to their wire format. System instructions travel as
    ``role="system"`` messages.
    """

    def complete(
        self, messages: Sequence[Message], *, tools: Sequence[Mapping[str, Any]] = ()
    ) -> LLMResponse: ...
