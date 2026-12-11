"""Prebuilt nodes and a ready-made tool-calling agent graph.

::

    agent ──(tool calls?)──► tools ──► agent
      │
      └──(final answer)──► END
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from .approval import ApprovalHook, ApprovalRequest, normalize_decision
from .errors import ToolArgumentError, ToolError
from .graph import END, CompiledGraph, Graph
from .llm.base import LLMClient
from .memory import ShortTermMemory
from .messages import Message, ToolCall
from .state import ApprovalRecord, State
from .tools import Tool, ToolRegistry, serialize_result

AGENT_NODE = "agent"
TOOLS_NODE = "tools"


class LLMNode:
    """Call the model with the (budgeted) transcript and append its reply.

    Args:
        llm: Any :class:`LLMClient`.
        tools: Tools advertised to the model.
        system_prompt: Prepended as a system message when the transcript has none.
        memory: Optional token budget applied to the transcript before each call.
    """

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry | None = None,
        *,
        system_prompt: str | None = None,
        memory: ShortTermMemory | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools or ToolRegistry()
        self.system_prompt = system_prompt
        self.memory = memory

    def __call__(self, state: State) -> None:
        messages = list(state.messages)
        if self.system_prompt and not any(m.role == "system" for m in messages):
            messages.insert(0, Message.system(self.system_prompt))
        if self.memory is not None:
            messages = self.memory.window(messages)
        response = self.llm.complete(messages, tools=self.tools.schemas())
        state.usage = state.usage + response.usage
        state.add_message(response.to_message())


class ToolNode:
    """Execute every tool call of the last assistant message.

    Failures (unknown tool, invalid arguments, exceptions, denied approval) are
    reported back to the model as tool results flagged ``is_error`` instead of
    aborting the run, so the model gets a chance to recover.
    """

    def __init__(self, tools: ToolRegistry, *, approval: ApprovalHook | None = None) -> None:
        self.tools = tools
        self.approval = approval

    def __call__(self, state: State) -> None:
        last = state.last_message
        if last is None or last.role != "assistant" or not last.tool_calls:
            return
        for call in last.tool_calls:
            state.add_message(self._run(call, state))

    def _run(self, call: ToolCall, state: State) -> Message:
        try:
            tool = self.tools.get(call.name)
        except ToolError as exc:
            return Message.tool_result(call, str(exc), is_error=True)

        arguments: dict[str, Any] = dict(call.arguments)
        if tool.sensitive:
            allowed, arguments, reason = self._review(tool, call, state)
            if not allowed:
                return Message.tool_result(
                    call, f"Tool call denied by human reviewer: {reason}", is_error=True
                )

        try:
            result = tool.invoke(arguments)
        except ToolArgumentError as exc:
            return Message.tool_result(call, f"Invalid arguments: {exc}", is_error=True)
        except Exception as exc:
            return Message.tool_result(call, f"{type(exc).__name__}: {exc}", is_error=True)
        return Message.tool_result(call, serialize_result(result))

    def _review(self, tool: Tool, call: ToolCall, state: State) -> tuple[bool, dict[str, Any], str]:
        if self.approval is None:
            decision = normalize_decision(False)
            reason = "no approval hook configured for sensitive tools"
        else:
            decision = normalize_decision(self.approval(ApprovalRequest(tool, call, state)))
            reason = decision.reason or ("approved" if decision.approved else "no reason given")
        state.approvals.append(
            ApprovalRecord(
                tool=tool.name, call_id=call.id, approved=decision.approved, reason=reason
            )
        )
        arguments = (
            dict(decision.arguments) if decision.arguments is not None else dict(call.arguments)
        )
        return decision.approved, arguments, reason


def route_tools(state: State) -> str:
    """Router: go to the tools node if the model asked for tools, else finish."""
    last = state.last_message
    if last is not None and last.role == "assistant" and last.tool_calls:
        return TOOLS_NODE
    return END


def create_tool_agent(
    llm: LLMClient,
    tools: ToolRegistry | Iterable[Tool | Callable[..., Any]] = (),
    *,
    system_prompt: str | None = None,
    approval: ApprovalHook | None = None,
    memory: ShortTermMemory | None = None,
    max_steps: int = 20,
    name: str = "tool-agent",
) -> CompiledGraph[State]:
    """Build the classic reason/act loop as a compiled graph.

    ``max_steps`` counts node executions; each model turn plus its tool round
    uses two steps.
    """
    registry = tools if isinstance(tools, ToolRegistry) else ToolRegistry(tools)
    graph: Graph[State] = Graph(name)
    graph.add_node(AGENT_NODE, LLMNode(llm, registry, system_prompt=system_prompt, memory=memory))
    graph.add_node(TOOLS_NODE, ToolNode(registry, approval=approval))
    graph.set_entry_point(AGENT_NODE)
    graph.add_conditional_edges(AGENT_NODE, route_tools, {TOOLS_NODE: TOOLS_NODE, END: END})
    graph.add_edge(TOOLS_NODE, AGENT_NODE)
    return graph.compile(max_steps=max_steps)
