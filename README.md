# agentic-workflow-engine

[![CI](https://github.com/Vaahidra/agentic-workflow-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Vaahidra/agentic-workflow-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**A small, typed, graph-based orchestrator for tool-using LLM agents.**
Describe a workflow as nodes and conditional edges, expose plain Python
functions as tools, and run it with guard rails that matter in production:
schema-validated tool calls, a token-budgeted memory window, human approval
before sensitive actions and a hard step limit against runaway loops.

The core has **zero runtime dependencies**. Every test runs offline against a
scripted `FakeLLM`, and the Anthropic adapter is only imported when you use it.

## Features

- **Typed graph runtime**: `Graph[S]` works with the built-in `State` or any
  dataclass of your own. Static and conditional edges, validation at compile
  time (missing edges, unknown targets, unreachable nodes), `run()` or
  step-by-step `stream()`, Mermaid export.
- **Tools from type hints**: `@tool` turns an annotated function into a JSON
  schema (primitives, `list`, `dict`, `tuple`, `Literal`, `Enum`, `Optional`,
  `Annotated` descriptions, nested dataclasses, Google-style docstrings).
  Model arguments are validated and converted back to Python types.
- **Pluggable models**: a one-method `LLMClient` protocol, a scripted
  `FakeLLM` for tests and demos, and an `AnthropicClient` adapter with a lazy
  SDK import.
- **Short-term memory**: a token-budgeted window that pins system prompts,
  drops the oldest turns first and never separates a tool call from its result.
  The full transcript stays in the state for auditing.
- **Human in the loop**: tools marked `sensitive=True` only run after an
  approval hook says yes. The hook can edit the arguments; with no hook, the
  call is denied (fail closed) and the model is told why.
- **Checkpoint and resume**: pass a `Checkpointer` (`InMemoryCheckpointer` or the
  atomic `FileCheckpointer`) and a `run_id` to `run()` / `stream()`; the `State`
  is saved as JSON after every node, and `CompiledGraph.resume(run_id, ...)`
  continues a crashed or interrupted run without re-running finished nodes.
- **Step limit guard**: `StepLimitExceeded` stops a model stuck in a tool loop
  and records the path it took.

## Architecture

```mermaid
flowchart LR
    subgraph Runtime["Graph runtime"]
        G["Graph[S] builder"] -->|compile + validate| CG["CompiledGraph[S] run / stream"]
    end

    subgraph Agent["Prebuilt tool agent"]
        LN["LLMNode"] -->|route_tools| TN["ToolNode"]
        TN --> LN
    end

    CG -->|step limit guard| LN
    LN -->|budgeted window| MEM["ShortTermMemory"]
    LN -->|complete| LLM{{"LLMClient protocol"}}
    LLM --> FAKE["FakeLLM (tests, demos)"]
    LLM --> ANT["AnthropicClient (lazy SDK)"]
    TN -->|sensitive tools| HOOK["Approval hook"]
    TN -->|validate + invoke| REG["ToolRegistry: JSON schema from type hints"]
    CG <-->|messages, data, trace, approvals, usage| ST[("State")]
```

More detail in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart

```bash
git clone https://github.com/Vaahidra/agentic-workflow-engine.git
cd agentic-workflow-engine
uv sync
uv run python examples/support_agent.py      # tool agent with an approval gate
uv run python examples/document_pipeline.py  # plain graph, custom state, retry loop
uv run pytest -q
```

### A tool-calling agent in a few lines

```python
from agentic_workflow_engine import (
    FakeLLM, State, ToolRegistry, auto_approve, create_tool_agent, tool_call_response,
)

tools = ToolRegistry()

@tools.tool
def get_balance(account_id: str) -> float:
    """Return the balance of a bank account.

    Args:
        account_id: Internal account identifier.
    """
    return 1250.0

@tools.tool(sensitive=True)
def transfer(account_id: str, amount: float) -> str:
    """Move money out of an account."""
    return f"transferred {amount} from {account_id}"

llm = FakeLLM([
    tool_call_response("get_balance", {"account_id": "ACC-1"}),
    tool_call_response("transfer", {"account_id": "ACC-1", "amount": 100}),
    "Done: 100 transferred, the balance was 1250.",
])

agent = create_tool_agent(llm, tools, approval=auto_approve, max_steps=10)
final = agent.run(State.from_prompt("Move 100 out of ACC-1 if the balance allows it."))

print(final.last_message.content)
print(final.approvals)      # audit trail of human decisions
print(final.usage)          # cumulative token usage
```

Swap `FakeLLM` for a real model without touching the rest:

```python
from agentic_workflow_engine.llm.anthropic import AnthropicClient  # uv sync --extra anthropic

llm = AnthropicClient(model="claude-sonnet-5-5")  # reads ANTHROPIC_API_KEY from the environment
```

### Checkpoint and resume

```python
from agentic_workflow_engine import FileCheckpointer, State

store = FileCheckpointer(".checkpoints")
try:
    agent.run(State.from_prompt("Refund order 1234"), checkpointer=store, run_id="order-1234")
except Exception:
    ...  # process crashed or a node failed
# later, possibly in a new process (rebuild the same graph first):
final = agent.resume("order-1234", store)
```

`state.data` must be JSON serializable (checkpointing raises `CheckpointError`
otherwise). Starting a run whose `run_id` already has a checkpoint is refused
instead of overwriting it; call `store.delete(run_id)` to start over.

### A custom graph

```python
from dataclasses import dataclass
from agentic_workflow_engine import END, Graph

@dataclass
class Ticket:
    priority: int
    lane: str = ""

graph: Graph[Ticket] = Graph("triage")
graph.add_node("triage", lambda t: None)
graph.add_node("escalate", lambda t: setattr(t, "lane", "on-call"))
graph.add_node("queue", lambda t: setattr(t, "lane", "backlog"))
graph.set_entry_point("triage")
graph.add_conditional_edges(
    "triage", lambda t: t.priority >= 8, {True: "escalate", False: "queue"}
)
graph.add_edge("escalate", END).add_edge("queue", END)

triage = graph.compile(max_steps=5)
assert triage.run(Ticket(priority=9)).lane == "on-call"
print(triage.to_mermaid())
```

## Design choices

| Choice | Why |
|---|---|
| Dataclasses, no runtime dependencies | Easy to audit and embed; nothing to pin besides the optional model SDK. |
| One outgoing edge per node | Branching is explicit through a router; parallel fan-out is on the roadmap. |
| Tool errors go back to the model | Invalid arguments, exceptions and denials become `is_error` tool results so the model can recover instead of crashing the run. |
| Sensitive tools fail closed | Forgetting to configure an approval hook can never send an email or move money. |
| Memory is a window, not a mutation | The model sees a budgeted view; the state keeps the full transcript for audit and replay. |

## Project layout

```
src/agentic_workflow_engine/
  graph.py       Graph builder, CompiledGraph runtime, END, StepEvent
  checkpoint.py  Checkpoint, Checkpointer, InMemoryCheckpointer, FileCheckpointer
  state.py       State, StepRecord, ApprovalRecord
  messages.py    Message, ToolCall, Usage
  tools.py       @tool, Tool, ToolRegistry, JSON schema + validation
  memory.py      trim_messages, ShortTermMemory
  approval.py    ApprovalHook, ApprovalDecision, ConsoleApproval
  agent.py       LLMNode, ToolNode, route_tools, create_tool_agent
  llm/           LLMClient protocol, FakeLLM, Anthropic adapter
examples/        runnable offline demos
tests/           pytest suite (no network, no API key)
```

## Roadmap

OpenTelemetry tracing, streaming, MCP tools,
multi-agent handoff, parallel branches and long-term vector memory: see
[ROADMAP.md](ROADMAP.md).

## License

[MIT](LICENSE)
