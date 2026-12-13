# Architecture

`agentic-workflow-engine` is built in layers. Each layer depends only on the
layers below it, and the core has no runtime dependencies.

```mermaid
flowchart TB
    agent["agent.py<br/>LLMNode, ToolNode, create_tool_agent"]
    graph["graph.py<br/>Graph, CompiledGraph"]
    tools["tools.py<br/>@tool, ToolRegistry"]
    approval["approval.py<br/>approval hooks"]
    memory["memory.py<br/>trim_messages, ShortTermMemory"]
    llm["llm/<br/>LLMClient, FakeLLM, AnthropicClient"]
    base["messages.py, state.py, errors.py"]

    agent --> graph & tools & approval & memory & llm
    approval --> tools
    graph & tools & memory & llm & approval --> base
```

## 1. Graph runtime (`graph.py`)

`Graph[S]` is a mutable builder; `compile()` returns an immutable
`CompiledGraph[S]`. `S` is any state type: the built-in `State` or a
dataclass of your own.

**Nodes** are callables `S -> None | S | Mapping`:

| Return value | Effect |
|---|---|
| `None` or the same object | the state was changed in place |
| a new `S` | replaces the state (functional style) |
| a `Mapping` | merged into `state.data` (`State` only) |
| anything else | `NodeExecutionError` |

**Edges.** Each node has exactly one outgoing edge:

- `add_edge(a, b)`: always go from `a` to `b`.
- `add_conditional_edges(a, router, mapping)`: `router(state)` returns a key,
  and `mapping` turns it into a node name. Without a mapping, the router must
  return a node name or `END`.

Fan-out to parallel branches is on the roadmap. Until it lands, allowing a
single edge per node keeps the execution order deterministic.

**Compile-time validation** catches:

- a missing or unknown entry point;
- edges from or to unknown nodes;
- nodes without an outgoing edge;
- several outgoing edges on one node;
- nodes that cannot be reached from the entry point (checked only when every
  router has a mapping, so all targets are known).

**Execution.** `stream()` is a generator. For each step it runs the node,
resolves the next destination, appends a `StepRecord` to `state.trace` (for
`State`) and yields a `StepEvent`. `run()` consumes `stream()` and returns the
final state. Before each node runs, the runtime checks the step budget. When
`max_steps` node executions have happened without reaching `END`, it raises
`StepLimitExceeded`, which carries the path taken. Exceptions raised by nodes
or routers are wrapped in `NodeExecutionError`, with the original kept as
`__cause__`. Engine errors (`WorkflowError`) pass through unchanged.

A `CompiledGraph` keeps no per-run state, so one instance can serve many runs,
each with its own state object.

## 2. Tools (`tools.py`)

`Tool.from_function` (or the `@tool` decorator) reads
`typing.get_type_hints(include_extras=True)` and the signature:

- `schema_for(annotation)` maps Python types to a JSON-schema subset:
  primitives, `list`/`set`/`tuple`, `dict[str, T]`, `Literal`, `Enum`, unions
  (`anyOf`), `Annotated[T, "description"]` and dataclasses (nested
  `object` with `additionalProperties: false`).
- `parse_docstring` takes the summary and the parameter descriptions from a
  Google-style docstring.
- Parameters with defaults are optional and carry their `default`.
  `*args`, `**kwargs`, positional-only and unannotated parameters raise
  `ToolSchemaError` at registration time, not when the model calls the tool.

At call time, `Tool.invoke(arguments)` does two things:

1. `validate()` checks the raw JSON against the generated schema. It reports
   missing and unknown fields, wrong types and enum violations, and treats
   `bool` as distinct from `int`.
2. `convert()` rebuilds rich values: enums, dataclasses, tuples, sets, and
   floats from integers.

## 3. Models (`llm/`)

```python
class LLMClient(Protocol):
    def complete(self, messages, *, tools=()) -> LLMResponse: ...
```

Messages use the provider-neutral `Message` and `ToolCall` types, with system
instructions as `role="system"` messages. Tool definitions are the neutral
`{"name", "description", "parameters"}` dictionaries. Each adapter translates
these to and from its own wire format.

- `FakeLLM` replays a script made of responses, strings or callables. It
  records a deep copy of every request and raises `FakeLLMExhaustedError`
  when it runs past the end of the script (unless `repeat_last=True`).
- `AnthropicClient` imports the `anthropic` SDK on first use only. The
  conversions are pure functions that are tested without the SDK:
  - system messages go into the top-level `system` field;
  - tool calls become `tool_use` blocks;
  - consecutive tool results are grouped into one user turn of `tool_result`
    blocks (with `is_error` when needed).

## 4. Memory (`memory.py`)

The transcript in `State.messages` is never trimmed. `trim_messages` computes
the window sent to the model:

1. System messages are pinned.
2. Whole turns (a user message and everything up to the next one) are dropped,
   oldest first. The latest turn is always kept.
3. If the latest turn alone is too large, its oldest tool exchanges (an
   assistant `tool_use` with its results) are dropped. The opening user
   message and the newest exchange are always kept.

So the window always starts with a user message and never contains a tool
result without the call that produced it. Both are hard requirements of
provider APIs. Token counting is pluggable; the default is a
dependency-free estimate of about 4 characters per token.

`ShortTermMemory` wraps this logic in two forms: a policy (`window()`, used by
`LLMNode`) and a rolling buffer carried across runs (`add`/`extend`).

## 5. Human approval (`approval.py`)

When a tool is registered with `sensitive=True`, `ToolNode` builds an
`ApprovalRequest(tool, call, state)` and passes it to the hook. The hook
returns an `ApprovalDecision` or a `bool`:

- **approve**, optionally with edited `arguments`, which replace the model's
  arguments;
- **deny** with a reason. The tool does not run, and the model receives an
  `is_error` tool result explaining why.

With no hook configured, sensitive calls are **denied**. Every decision is
appended to `state.approvals` for auditing. The library ships `auto_approve`,
`deny_all` and `ConsoleApproval`, whose input and output are injectable for
tests.

## 6. Prebuilt agent (`agent.py`)

```mermaid
flowchart LR
    start([start]) --> agent
    agent -.->|tool calls| tools
    agent -.->|final answer| endnode([end])
    tools --> agent
```

- `LLMNode`:
  1. adds the system prompt if the transcript has none;
  2. applies the memory window;
  3. calls the model with the registry's schemas;
  4. appends the assistant reply and accumulates `state.usage`.
- `ToolNode` runs every tool call of the last assistant message in order.
  Unknown tools, invalid arguments, exceptions and denials become `is_error`
  results instead of stopping the run.
- `create_tool_agent` wires the two nodes with `route_tools` and compiles the
  graph with a step limit. One model turn plus its tool round uses two steps.

## 7. Checkpoint and resume (`checkpoint.py`)

`run()` and `stream()` accept `checkpointer=` and `run_id=`. After every node
(once its outgoing edge is resolved, before the `StepEvent` is yielded) the
runtime saves a `Checkpoint`: the state as plain JSON, the number of executed
steps and the next node (`END` when finished). Only the latest checkpoint of a
run is kept, so a crash inside node *N* leaves the checkpoint taken after node
*N-1*; `resume()` re-runs *N*, never the nodes before it.

- `Checkpointer` is a three-method protocol (`save`, `load`, `delete`).
  `InMemoryCheckpointer` stores the JSON text (so it detects the same
  serialization problems as the file backend). `FileCheckpointer` writes
  `<run_id>.json` through a temp file, `fsync` and `os.replace`: a crash while
  saving keeps the previous checkpoint intact.
- `run_id` is restricted to `[A-Za-z0-9._-]` (max 128, no `..`), so it cannot
  escape the checkpoint directory.
- Only the built-in `State` is supported; `state.data` must be JSON
  serializable, otherwise `CheckpointError` is raised when saving (not
  silently later). The graph itself (functions, tools, model client) is not
  serialized: resume with a graph built from the same code.
- `resume(run_id, checkpointer)` rebuilds the state, validates that the stored
  next node exists in the graph and continues. The step limit counts the whole
  run, including steps before the interruption. Resuming a finished run
  returns its final state without executing anything.
- Starting a fresh run on a `run_id` that already has a checkpoint raises
  `CheckpointError` instead of overwriting progress.
- Delivery is at-least-once for the node that was interrupted: a node with
  side effects must be idempotent, or record its own progress in `state.data`.

## Testing strategy

- Every test runs offline. Models are `FakeLLM` scripts, and the Anthropic
  adapter is exercised with stand-in objects and a patched `sys.modules`.
- The examples are imported and executed by `tests/test_examples.py`, and CI
  also runs them as scripts. A broken demo therefore fails the build.
- CI runs `ruff check`, `ruff format --check`, `pytest` and the examples on
  Python 3.11, 3.12 and 3.13.
