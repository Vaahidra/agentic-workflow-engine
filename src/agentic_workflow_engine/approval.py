"""Human-in-the-loop approval for sensitive tools.

A tool registered with ``sensitive=True`` never runs unless an approval hook
explicitly allows it. Without a hook the call is denied (fail closed) and the
model receives the refusal as a tool error, so it can explain or adapt.

A hook is any callable ``(ApprovalRequest) -> ApprovalDecision | bool``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from .messages import ToolCall
from .state import State
from .tools import Tool


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    tool: Tool
    call: ToolCall
    state: State


@dataclass(frozen=True, slots=True)
class ApprovalDecision:
    """Outcome of a review. ``arguments`` lets the reviewer edit the call before it runs."""

    approved: bool
    reason: str = ""
    arguments: Mapping[str, Any] | None = None

    @classmethod
    def approve(
        cls, reason: str = "", *, arguments: Mapping[str, Any] | None = None
    ) -> ApprovalDecision:
        return cls(approved=True, reason=reason, arguments=arguments)

    @classmethod
    def deny(cls, reason: str = "") -> ApprovalDecision:
        return cls(approved=False, reason=reason)


class ApprovalHook(Protocol):
    def __call__(self, request: ApprovalRequest, /) -> ApprovalDecision | bool: ...


def normalize_decision(decision: ApprovalDecision | bool) -> ApprovalDecision:
    if isinstance(decision, ApprovalDecision):
        return decision
    if isinstance(decision, bool):
        return ApprovalDecision(approved=decision)
    raise TypeError(
        f"approval hook must return ApprovalDecision or bool, got {type(decision).__name__}"
    )


def auto_approve(request: ApprovalRequest) -> ApprovalDecision:
    """Approve everything. Only sensible in trusted, non-interactive environments."""
    return ApprovalDecision.approve("auto-approved")


def deny_all(request: ApprovalRequest) -> ApprovalDecision:
    return ApprovalDecision.deny("sensitive tools are disabled")


class ConsoleApproval:
    """Ask a human on the terminal. ``input_fn``/``output_fn`` are injectable for tests."""

    def __init__(
        self,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
    ) -> None:
        self._input = input_fn
        self._output = output_fn

    def __call__(self, request: ApprovalRequest) -> ApprovalDecision:
        args = json.dumps(request.call.arguments, indent=2, default=str)
        self._output(f"\nThe agent wants to run sensitive tool '{request.tool.name}' with:\n{args}")
        answer = self._input("Approve? [y/N] ").strip().lower()
        if answer in ("y", "yes"):
            return ApprovalDecision.approve("approved by operator")
        return ApprovalDecision.deny("rejected by operator")
