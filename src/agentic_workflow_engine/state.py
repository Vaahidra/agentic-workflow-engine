"""The default workflow state used by the prebuilt agent nodes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .messages import Message, Usage


@dataclass(frozen=True, slots=True)
class StepRecord:
    """One executed node and the destination chosen after it."""

    index: int
    node: str
    next: str


@dataclass(frozen=True, slots=True)
class ApprovalRecord:
    """Audit entry written every time a sensitive tool goes through the approval hook."""

    tool: str
    call_id: str
    approved: bool
    reason: str = ""


@dataclass
class State:
    """Mutable state threaded through every node of a run.

    * ``messages``: full conversation transcript (never trimmed, useful for audit).
    * ``data``: free-form scratchpad for workflow specific values.
    * ``trace``: nodes executed so far, filled in by the graph runtime.
    * ``approvals``: decisions taken by the human-in-the-loop hook.
    * ``usage``: cumulative token usage reported by the LLM.
    """

    messages: list[Message] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)
    trace: list[StepRecord] = field(default_factory=list)
    approvals: list[ApprovalRecord] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)

    @classmethod
    def from_prompt(cls, prompt: str, **data: Any) -> State:
        """Start a run from a single user message."""
        return cls(messages=[Message.user(prompt)], data=dict(data))

    @property
    def last_message(self) -> Message | None:
        return self.messages[-1] if self.messages else None

    @property
    def steps(self) -> int:
        return len(self.trace)

    def add_message(self, message: Message) -> None:
        self.messages.append(message)

    def update(self, values: Mapping[str, Any]) -> None:
        """Merge ``values`` into :attr:`data`."""
        self.data.update(values)
