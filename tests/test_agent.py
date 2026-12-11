from __future__ import annotations

import pytest

from agentic_workflow_engine import (
    END,
    ApprovalDecision,
    ApprovalRequest,
    ConsoleApproval,
    FakeLLM,
    Message,
    ShortTermMemory,
    State,
    StepLimitExceeded,
    ToolRegistry,
    Usage,
    auto_approve,
    create_tool_agent,
    deny_all,
    tool,
    tool_call_response,
)
from agentic_workflow_engine.llm import LLMResponse
from agentic_workflow_engine.messages import ToolCall


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
def explode() -> str:
    """Always fails."""
    raise RuntimeError("disk full")


SENT: list[str] = []


@tool(sensitive=True)
def send_email(to: str, body: str) -> str:
    """Send an email."""
    SENT.append(to)
    return f"sent to {to}"


@pytest.fixture(autouse=True)
def _reset_outbox() -> None:
    SENT.clear()


def tool_messages(state: State) -> list[Message]:
    return [m for m in state.messages if m.role == "tool"]


def test_agent_calls_tool_then_answers() -> None:
    llm = FakeLLM([tool_call_response("add", {"a": 2, "b": 3}, call_id="c1"), "2 + 3 = 5"])
    agent = create_tool_agent(llm, [add], system_prompt="You are a calculator.")

    final = agent.run(State.from_prompt("what is 2 + 3?"))

    assert final.last_message.content == "2 + 3 = 5"
    [result] = tool_messages(final)
    assert (result.content, result.tool_call_id, result.is_error) == ("5", "c1", False)
    assert [s.node for s in final.trace] == ["agent", "tools", "agent"]
    assert final.trace[-1].next == END
    # The system prompt is sent to the model but not written into the transcript.
    assert llm.calls[0].messages[0] == Message.system("You are a calculator.")
    assert all(m.role != "system" for m in final.messages)
    assert llm.calls[0].tools[0]["name"] == "add"
    # The model sees the tool result on its second call.
    assert llm.calls[1].messages[-1].content == "5"


def test_usage_accumulates_across_calls() -> None:
    llm = FakeLLM(
        [
            LLMResponse(tool_calls=(ToolCall("c1", "add", {"a": 1, "b": 1}),), usage=Usage(10, 2)),
            LLMResponse(content="2", usage=Usage(15, 1)),
        ]
    )
    final = create_tool_agent(llm, [add]).run(State.from_prompt("1+1"))
    assert final.usage == Usage(25, 3)


def test_tool_failures_are_reported_to_the_model() -> None:
    llm = FakeLLM(
        [
            LLMResponse(
                tool_calls=(
                    ToolCall("c1", "explode", {}),
                    ToolCall("c2", "add", {"a": "two", "b": 1}),
                    ToolCall("c3", "ghost", {}),
                )
            ),
            "sorry, tools failed",
        ]
    )
    final = create_tool_agent(llm, [add, explode]).run(State.from_prompt("go"))

    errors = tool_messages(final)
    assert [m.is_error for m in errors] == [True, True, True]
    assert errors[0].content == "RuntimeError: disk full"
    assert errors[1].content.startswith("Invalid arguments: add.a: expected integer")
    assert "unknown tool 'ghost'" in errors[2].content
    assert final.last_message.content == "sorry, tools failed"


def email_script() -> FakeLLM:
    return FakeLLM(
        [
            tool_call_response("send_email", {"to": "ceo@example.com", "body": "hi"}, call_id="e1"),
            "done",
        ]
    )


def test_sensitive_tool_denied_without_approval_hook() -> None:
    final = create_tool_agent(email_script(), [send_email]).run(State.from_prompt("mail"))

    assert SENT == []
    [result] = tool_messages(final)
    assert result.is_error
    assert "denied by human reviewer" in result.content
    assert final.approvals[0].approved is False
    assert final.approvals[0].reason == "no approval hook configured for sensitive tools"


def test_sensitive_tool_runs_when_approved() -> None:
    final = create_tool_agent(email_script(), [send_email], approval=auto_approve).run(
        State.from_prompt("mail")
    )
    assert SENT == ["ceo@example.com"]
    assert tool_messages(final)[0].content == "sent to ceo@example.com"
    assert final.approvals[0].approved is True


def test_hook_receives_request_and_can_edit_arguments() -> None:
    seen: list[ApprovalRequest] = []

    def redirect(request: ApprovalRequest) -> ApprovalDecision:
        seen.append(request)
        return ApprovalDecision.approve(
            "redirected", arguments={**request.call.arguments, "to": "review@example.com"}
        )

    final = create_tool_agent(email_script(), [send_email], approval=redirect).run(
        State.from_prompt("mail")
    )

    assert seen[0].tool.name == "send_email"
    assert seen[0].call.arguments["to"] == "ceo@example.com"
    assert SENT == ["review@example.com"]
    assert final.approvals[0].reason == "redirected"


def test_hook_may_return_plain_bool_and_non_sensitive_tools_skip_it() -> None:
    calls: list[str] = []

    def hook(request: ApprovalRequest) -> bool:
        calls.append(request.tool.name)
        return False

    llm = FakeLLM(
        [
            LLMResponse(
                tool_calls=(
                    ToolCall("c1", "add", {"a": 1, "b": 2}),
                    ToolCall("c2", "send_email", {"to": "x@example.com", "body": "b"}),
                )
            ),
            "ok",
        ]
    )
    final = create_tool_agent(llm, [add, send_email], approval=hook).run(State.from_prompt("x"))

    assert calls == ["send_email"]
    assert [m.is_error for m in tool_messages(final)] == [False, True]
    assert SENT == []


def test_deny_all_and_console_approval() -> None:
    request = ApprovalRequest(send_email, ToolCall("c", "send_email", {"to": "a"}), State())
    assert deny_all(request).approved is False

    printed: list[str] = []
    yes = ConsoleApproval(input_fn=lambda _: " Y ", output_fn=printed.append)
    no = ConsoleApproval(input_fn=lambda _: "", output_fn=printed.append)
    assert yes(request).approved is True
    assert no(request).approved is False
    assert "send_email" in printed[0]


def test_bad_hook_return_type_is_a_node_error() -> None:
    from agentic_workflow_engine import NodeExecutionError

    agent = create_tool_agent(email_script(), [send_email], approval=lambda r: "yes")
    with pytest.raises(NodeExecutionError, match="ApprovalDecision or bool"):
        agent.run(State.from_prompt("mail"))


def test_step_limit_stops_a_model_stuck_in_a_tool_loop() -> None:
    llm = FakeLLM([tool_call_response("add", {"a": 1, "b": 1})], repeat_last=True)
    agent = create_tool_agent(llm, [add], max_steps=6)

    with pytest.raises(StepLimitExceeded) as info:
        agent.run(State.from_prompt("loop forever"))

    assert info.value.path == ["agent", "tools"] * 3
    assert len(llm.calls) == 3


def test_memory_budget_limits_what_the_model_sees() -> None:
    llm = FakeLLM(["fresh answer"])
    agent = create_tool_agent(
        llm,
        ToolRegistry(),
        system_prompt="sys",
        memory=ShortTermMemory(max_tokens=3, token_counter=lambda m: 1),
    )
    history = [Message.user("old q"), Message.assistant("old a"), Message.user("new q")]

    final = agent.run(State(messages=history))

    assert [m.content for m in llm.calls[0].messages] == ["sys", "new q"]
    # The full transcript is preserved in the state.
    assert [m.content for m in final.messages] == ["old q", "old a", "new q", "fresh answer"]


def test_existing_system_message_is_not_duplicated() -> None:
    llm = FakeLLM(["hi"])
    agent = create_tool_agent(llm, system_prompt="default")
    agent.run(State(messages=[Message.system("custom"), Message.user("hello")]))
    assert [m.content for m in llm.calls[0].messages] == ["custom", "hello"]
