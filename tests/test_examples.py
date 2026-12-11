"""The examples are part of the public surface: they must keep running offline."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"example_{name}", EXAMPLES / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def test_support_agent_example_runs_offline(capsys: pytest.CaptureFixture[str]) -> None:
    state = load("support_agent").main([])

    out = capsys.readouterr().out
    assert "flowchart TD" in out
    assert "send_email => Email 'Your refund (TCK-1042)' queued for jane@example.com." in out
    assert [a.approved for a in state.approvals] == [True]
    assert "TCK-1042" in state.last_message.content


def test_support_agent_policy_blocks_external_recipients() -> None:
    module = load("support_agent")
    from agentic_workflow_engine import ApprovalRequest, State, ToolCall

    call = ToolCall("c", "send_email", {"to": "someone@elsewhere.org", "subject": "s", "body": "b"})
    decision = module.company_policy(
        ApprovalRequest(module.registry.get("send_email"), call, State())
    )
    assert decision.approved is False


def test_document_pipeline_example_routes_and_retries(capsys: pytest.CaptureFixture[str]) -> None:
    docs = load("document_pipeline").main()

    assert [d.route for d in docs] == ["publish:en", "publish:fr", "publish:en", "manual"]
    assert docs[2].log == ["detect#1 -> unknown", "normalize", "detect#2 -> en", "summarize"]
    assert "guard demo: step limit of 2" in capsys.readouterr().out
