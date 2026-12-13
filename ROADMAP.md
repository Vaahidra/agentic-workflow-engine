# Roadmap

Each item is sized for one focused day of work. The tag is the priority inside
its phase (P1 = do first).

## Phase 1

Core engine: delivered in `v0.1.0`.

- [x] Typed graph builder with static and conditional edges, compile-time validation and a step-limit guard (P1)
- [x] Tool registry generating JSON schemas from type hints, with argument validation and conversion (P1)
- [x] `LLMClient` protocol, scripted `FakeLLM` and a lazily imported Anthropic adapter (P1)
- [x] Token-budgeted short-term memory that never splits a tool call from its result (P1)
- [x] Fail-closed human-in-the-loop approval hook for sensitive tools, with an audit trail in `State` (P1)
- [x] Prebuilt tool-calling agent, offline examples and CI on Python 3.11 to 3.13 (P2)

## Phase 2

Production hardening.

- [x] Checkpoint and resume: serialize `State` to JSON after each step through a `Checkpointer` protocol (file and in-memory backends) and resume a run from the last checkpoint (P1)
- [ ] Pause on approval: let a sensitive tool call interrupt the run and resume it after an asynchronous human decision, built on checkpoints (P1)
- [ ] Streaming: token-level streaming in `LLMClient` and the Anthropic adapter, surfaced as delta events from `CompiledGraph.stream` (P2)
- [ ] OpenTelemetry tracing: one span per node, model call and tool call, with token usage and approval outcome as attributes (P2)
- [ ] Async runtime: `CompiledGraph.arun` / `astream` with async nodes, tools and LLM clients (P2)
- [ ] Per-node retry policy with exponential backoff for transient model and tool errors (P3)

## Phase 3

Ecosystem and multi-agent.

- [ ] MCP client integration: load the tools of an MCP server (stdio transport) into a `ToolRegistry`, keeping their JSON schemas (P1)
- [ ] Multi-agent supervisor: route between specialist sub-graphs through an explicit handoff tool (P1)
- [ ] Parallel branches: fan out to several nodes and join with a reducer that merges their state updates (P2)
- [ ] Long-term vector memory: `VectorStore` protocol, in-memory cosine-similarity backend and a retrieval node (P2)
- [ ] OpenAI-compatible adapter that also covers local servers such as Ollama and vLLM (P3)
- [ ] Evaluation harness: replay recorded transcripts with `FakeLLM` and assert on tool-call trajectories (P3)
