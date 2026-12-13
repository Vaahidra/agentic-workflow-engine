from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_workflow_engine import (
    END,
    ApprovalRecord,
    Checkpoint,
    Checkpointer,
    CheckpointError,
    FakeLLM,
    FakeLLMExhaustedError,
    FileCheckpointer,
    Graph,
    InMemoryCheckpointer,
    Message,
    NodeExecutionError,
    State,
    StepLimitExceeded,
    ToolCall,
    ToolRegistry,
    Usage,
    create_tool_agent,
    text_response,
    tool,
    tool_call_response,
)
from agentic_workflow_engine.checkpoint import state_from_dict, state_to_dict


def rich_state() -> State:
    call = ToolCall(id="c1", name="add", arguments={"a": 1, "b": [2, 3]})
    state = State.from_prompt("hello", nested={"k": [1, 2.5, None, True]})
    state.add_message(Message.assistant("calling", [call]))
    state.add_message(Message.tool_result(call, "3", is_error=True))
    state.approvals.append(ApprovalRecord("add", "c1", False, "nope"))
    state.usage = Usage(10, 4)
    return state


def make_pipeline(log: list[str], *, fail_at: str | None = None):
    """a -> b -> c -> END, each node records itself in state.data['seen']."""

    def node(name: str):
        def run(state: State) -> None:
            if name == fail_at:
                raise RuntimeError("boom")
            log.append(name)
            state.data.setdefault("seen", []).append(name)

        return run

    graph: Graph[State] = Graph("pipe")
    for name in "abc":
        graph.add_node(name, node(name))
    graph.set_entry_point("a")
    graph.add_edge("a", "b").add_edge("b", "c").add_edge("c", END)
    return graph.compile()


@pytest.fixture(params=["memory", "file"])
def checkpointer(request: pytest.FixtureRequest, tmp_path: Path) -> Checkpointer:
    if request.param == "memory":
        return InMemoryCheckpointer()
    return FileCheckpointer(tmp_path / "ckpt")


# -- serialization ---------------------------------------------------------------------------


def test_state_round_trips_through_json() -> None:
    state = rich_state()
    restored = state_from_dict(json.loads(json.dumps(state_to_dict(state))))
    assert restored == state


def test_unserializable_data_is_rejected() -> None:
    state = State(data={"bad": object()})
    with pytest.raises(CheckpointError, match="not JSON serializable"):
        state_to_dict(state)
    with pytest.raises(CheckpointError):
        state_to_dict(State(data={"nan": float("nan")}))


def test_malformed_payload_is_rejected() -> None:
    with pytest.raises(CheckpointError, match="malformed"):
        state_from_dict({"messages": []})


def test_checkpoint_json_round_trip_and_version_check() -> None:
    cp = Checkpoint("run-1", 2, "c", state_to_dict(rich_state()))
    assert Checkpoint.from_json(cp.to_json()) == cp
    bad = json.loads(cp.to_json())
    bad["version"] = 99
    with pytest.raises(CheckpointError, match="unsupported checkpoint version"):
        Checkpoint.from_json(json.dumps(bad))
    with pytest.raises(CheckpointError, match="corrupt"):
        Checkpoint.from_json("{not json")
    with pytest.raises(CheckpointError, match="corrupt"):
        Checkpoint.from_json('{"version": 1}')


# -- backends --------------------------------------------------------------------------------


def test_backend_save_load_replace_delete(checkpointer: Checkpointer) -> None:
    assert checkpointer.load("r") is None
    first = Checkpoint("r", 1, "b", state_to_dict(State()))
    second = Checkpoint("r", 2, "c", state_to_dict(State.from_prompt("x")))
    checkpointer.save(first)
    checkpointer.save(second)
    assert checkpointer.load("r") == second
    checkpointer.delete("r")
    checkpointer.delete("r")  # idempotent
    assert checkpointer.load("r") is None


@pytest.mark.parametrize("run_id", ["", "../evil", "a/b", ".hidden", "a..b", "x" * 200, "a b"])
def test_run_ids_cannot_escape_the_store(checkpointer: Checkpointer, run_id: str) -> None:
    with pytest.raises(CheckpointError, match="invalid run_id"):
        checkpointer.load(run_id)


def test_file_backend_layout_and_no_temp_leftovers(tmp_path: Path) -> None:
    store = FileCheckpointer(tmp_path / "nested" / "dir")
    store.save(Checkpoint("run.1", 1, "b", state_to_dict(State())))
    store.save(Checkpoint("run.1", 2, "c", state_to_dict(State())))
    assert sorted(p.name for p in store.directory.iterdir()) == ["run.1.json"]
    assert store.run_ids() == ["run.1"]
    assert json.loads((store.directory / "run.1.json").read_text())["step"] == 2


def test_file_backend_failed_write_keeps_previous_checkpoint(tmp_path: Path) -> None:
    store = FileCheckpointer(tmp_path)
    good = Checkpoint("r", 1, "b", state_to_dict(State()))
    store.save(good)

    broken = Checkpoint("r", 2, "c", {"x": object()})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        store.save(broken)
    assert store.load("r") == good
    assert [p.name for p in tmp_path.iterdir()] == ["r.json"]


def test_file_backend_reports_corrupt_file(tmp_path: Path) -> None:
    (tmp_path / "r.json").write_text("{truncated", encoding="utf-8")
    with pytest.raises(CheckpointError, match="corrupt"):
        FileCheckpointer(tmp_path).load("r")


def test_protocol_is_runtime_checkable() -> None:
    assert isinstance(InMemoryCheckpointer(), Checkpointer)
    assert isinstance(FileCheckpointer("."), Checkpointer)


# -- graph integration -----------------------------------------------------------------------


def test_every_step_is_checkpointed(checkpointer: Checkpointer) -> None:
    graph = make_pipeline([])
    steps: list[tuple[int, str]] = []
    for event in graph.stream(State(), checkpointer=checkpointer, run_id="r"):
        saved = checkpointer.load("r")
        assert saved is not None
        steps.append((saved.step, saved.next_node))
        assert saved.state["data"]["seen"] == list("abc")[: event.index + 1]
    assert steps == [(1, "b"), (2, "c"), (3, END)]


def test_resume_after_crash_skips_completed_nodes(checkpointer: Checkpointer) -> None:
    log: list[str] = []
    with pytest.raises(NodeExecutionError, match="'c'"):
        make_pipeline(log, fail_at="c").run(State(), checkpointer=checkpointer, run_id="r")
    assert log == ["a", "b"]
    saved = checkpointer.load("r")
    assert saved is not None and (saved.step, saved.next_node) == (2, "c")

    log.clear()
    final = make_pipeline(log).resume("r", checkpointer)
    assert log == ["c"]
    assert final.data["seen"] == ["a", "b", "c"]
    assert [(t.index, t.node) for t in final.trace] == [(0, "a"), (1, "b"), (2, "c")]
    done = checkpointer.load("r")
    assert done is not None and done.next_node == END and done.step == 3


def test_resume_of_finished_run_executes_nothing(checkpointer: Checkpointer) -> None:
    log: list[str] = []
    graph = make_pipeline(log)
    expected = graph.run(State(), checkpointer=checkpointer, run_id="r")
    log.clear()
    assert graph.resume("r", checkpointer) == expected
    assert log == []


def test_resume_stream_yields_only_remaining_steps(checkpointer: Checkpointer) -> None:
    graph = make_pipeline([])
    stream = graph.stream(State(), checkpointer=checkpointer, run_id="r")
    next(stream)  # run "a" only, then abandon the run
    stream.close()
    events = list(graph.resume_stream("r", checkpointer))
    assert [(e.index, e.node) for e in events] == [(1, "b"), (2, "c")]


def test_resume_unknown_run_and_graph_mismatch(checkpointer: Checkpointer) -> None:
    graph = make_pipeline([])
    with pytest.raises(CheckpointError, match="no checkpoint found"):
        graph.resume("ghost", checkpointer)
    checkpointer.save(Checkpoint("r", 1, "zzz", state_to_dict(State())))
    with pytest.raises(CheckpointError, match="not in graph 'pipe'"):
        graph.resume("r", checkpointer)


def test_starting_over_an_existing_run_is_refused(checkpointer: Checkpointer) -> None:
    graph = make_pipeline([])
    graph.run(State(), checkpointer=checkpointer, run_id="r")
    with pytest.raises(CheckpointError, match="already has a checkpoint"):
        graph.run(State(), checkpointer=checkpointer, run_id="r")
    checkpointer.delete("r")
    graph.run(State(), checkpointer=checkpointer, run_id="r")


def test_checkpointer_argument_validation() -> None:
    graph = make_pipeline([])
    store = InMemoryCheckpointer()
    with pytest.raises(ValueError, match="run_id is required"):
        graph.run(State(), checkpointer=store)
    with pytest.raises(CheckpointError, match="invalid run_id"):
        graph.run(State(), checkpointer=store, run_id="../x")

    plain: Graph[dict[str, int]] = Graph()
    plain.add_node("n", lambda s: None).set_entry_point("n").add_edge("n", END)
    with pytest.raises(CheckpointError, match="only supported for State"):
        plain.compile().run({}, checkpointer=store, run_id="r")


def test_unserializable_state_data_fails_the_run_loudly() -> None:
    graph: Graph[State] = Graph()
    graph.add_node("n", lambda s: s.update({"handle": object()}))
    graph.set_entry_point("n").add_edge("n", END)
    with pytest.raises(CheckpointError, match="not JSON serializable"):
        graph.compile().run(State(), checkpointer=InMemoryCheckpointer(), run_id="r")


def test_step_limit_counts_steps_before_the_interruption() -> None:
    graph: Graph[State] = Graph()
    graph.add_node("loop", lambda s: s.update({"n": s.data.get("n", 0) + 1}))
    graph.set_entry_point("loop").add_edge("loop", "loop")
    compiled = graph.compile(max_steps=3)
    store = InMemoryCheckpointer()
    with pytest.raises(StepLimitExceeded):
        compiled.run(State(), checkpointer=store, run_id="r")
    saved = store.load("r")
    assert saved is not None and saved.step == 3
    with pytest.raises(StepLimitExceeded) as info:
        compiled.resume("r", store)
    assert info.value.path == ["loop", "loop", "loop"]
    # raising the limit lets the resumed run continue where it stopped
    with pytest.raises(StepLimitExceeded):
        compiled.resume("r", store, max_steps=5)
    assert store.load("r").step == 5  # type: ignore[union-attr]


def test_run_without_checkpointer_is_unchanged() -> None:
    log: list[str] = []
    state = make_pipeline(log).run(State())
    assert state.data["seen"] == ["a", "b", "c"]


# -- end to end with the prebuilt agent ------------------------------------------------------


def test_tool_agent_resumes_mid_conversation_without_repeating_tool_calls(tmp_path: Path) -> None:
    executed: list[int] = []

    @tool
    def add(a: int, b: int) -> int:
        """Add two integers."""
        executed.append(a + b)
        return a + b

    registry = ToolRegistry([add])
    script = [
        tool_call_response("add", {"a": 2, "b": 3}, call_id="c1"),
        text_response("the sum is 5"),
    ]
    store = FileCheckpointer(tmp_path)

    # first process: the model call after the tool result "crashes" (script exhausted)
    graph = create_tool_agent(FakeLLM(script[:1]), registry)
    with pytest.raises(FakeLLMExhaustedError):
        graph.run(State.from_prompt("2+3?"), checkpointer=store, run_id="agent")
    assert executed == [5]

    # second process: fresh objects, only the checkpoint directory survives
    graph = create_tool_agent(FakeLLM(script[1:]), ToolRegistry([add]))
    final = graph.resume("agent", FileCheckpointer(tmp_path))
    assert executed == [5]  # the tool was not executed again
    assert final.last_message is not None and final.last_message.content == "the sum is 5"
    assert [t.node for t in final.trace][:3] == ["agent", "tools", "agent"]
