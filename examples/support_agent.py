"""A customer-support agent that searches a knowledge base, opens a ticket and
asks for approval before emailing the customer.

Runs fully offline with a scripted FakeLLM:

    uv run python examples/support_agent.py
    uv run python examples/support_agent.py --interactive   # approve on the terminal

With a real model (requires the optional extra and ANTHROPIC_API_KEY):

    uv run --extra anthropic python examples/support_agent.py --live
"""

from __future__ import annotations

import argparse
import os
from typing import Annotated, Literal

from agentic_workflow_engine import (
    ApprovalDecision,
    ApprovalRequest,
    ConsoleApproval,
    FakeLLM,
    LLMClient,
    Message,
    ShortTermMemory,
    State,
    ToolRegistry,
    create_tool_agent,
    tool_call_response,
)

KNOWLEDGE_BASE = {
    "refund": "Refunds are issued within 5 business days to the original payment method.",
    "shipping": "Standard shipping takes 2-4 days; express shipping is next day.",
    "password": "Users can reset their password from Settings > Security.",
}

registry = ToolRegistry()


@registry.tool
def search_kb(query: Annotated[str, "Keywords describing the customer issue"]) -> list[str]:
    """Search the internal knowledge base and return matching articles."""
    words = query.lower().split()
    return [text for key, text in KNOWLEDGE_BASE.items() if any(key in w for w in words)]


@registry.tool
def create_ticket(
    customer: str, summary: str, priority: Literal["low", "normal", "high"] = "normal"
) -> dict[str, str]:
    """Open a support ticket.

    Args:
        customer: Customer email address.
        summary: One-line description of the issue.
        priority: Triage priority.
    """
    return {"id": "TCK-1042", "customer": customer, "priority": priority, "summary": summary}


@registry.tool(sensitive=True)
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email to a customer. Requires human approval."""
    return f"Email '{subject}' queued for {to}."


def company_policy(request: ApprovalRequest) -> ApprovalDecision:
    """Non-interactive reviewer: only emails to the company's customer domain go out."""
    recipient = str(request.call.arguments.get("to", ""))
    if recipient.endswith("@example.com"):
        return ApprovalDecision.approve("recipient is a known customer domain")
    return ApprovalDecision.deny(f"external recipient {recipient!r} needs manual review")


def scripted_llm() -> FakeLLM:
    """The exact sequence of decisions a capable model would take for this request."""
    return FakeLLM(
        [
            tool_call_response("search_kb", {"query": "refund delay"}),
            tool_call_response(
                "create_ticket",
                {
                    "customer": "jane@example.com",
                    "summary": "Refund not received after 3 days",
                    "priority": "high",
                },
            ),
            tool_call_response(
                "send_email",
                {
                    "to": "jane@example.com",
                    "subject": "Your refund (TCK-1042)",
                    "body": "Refunds arrive within 5 business days. Ticket TCK-1042 tracks it.",
                },
            ),
            "I opened ticket TCK-1042 (high priority) and emailed Jane: refunds take up to "
            "5 business days, so hers is still on schedule.",
        ]
    )


def live_llm() -> LLMClient:
    from agentic_workflow_engine.llm.anthropic import AnthropicClient

    return AnthropicClient(model=os.environ.get("AWE_MODEL", "claude-sonnet-4-5"))


def latest_tool_results(state: State) -> list[Message]:
    results: list[Message] = []
    for message in reversed(state.messages):
        if message.role != "tool":
            break
        results.append(message)
    return results[::-1]


def main(argv: list[str] | None = None) -> State:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--interactive", action="store_true", help="approve on the terminal")
    parser.add_argument("--live", action="store_true", help="use Anthropic instead of FakeLLM")
    args = parser.parse_args(argv)

    agent = create_tool_agent(
        live_llm() if args.live else scripted_llm(),
        registry,
        system_prompt="You are a support agent. Use tools, then answer in two sentences.",
        approval=ConsoleApproval() if args.interactive else company_policy,
        memory=ShortTermMemory(max_tokens=2000),
        max_steps=12,
    )

    print(agent.to_mermaid(), end="\n\n")
    state = State.from_prompt(
        "Customer jane@example.com says her refund has not arrived after 3 days. Handle it."
    )
    for event in agent.stream(state):
        last = event.state.last_message
        if event.node == "agent" and last is not None:
            for call in last.tool_calls:
                print(f"[step {event.index}] model -> {call.name}({call.arguments})")
        elif event.node == "tools":
            for msg in latest_tool_results(event.state):
                flag = "ERROR " if msg.is_error else ""
                print(f"[step {event.index}] {msg.name} => {flag}{msg.content}")
        state = event.state

    print("\nApprovals:", [(a.tool, a.approved, a.reason) for a in state.approvals])
    print("Final answer:", state.last_message.content if state.last_message else "")
    print(f"Steps: {state.steps}, tokens: {state.usage.total_tokens}")
    return state


if __name__ == "__main__":
    main()
