from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from agentic_workflow_engine import (
    END,
    Graph,
    GraphValidationError,
    NodeExecutionError,
    RoutingError,
    State,
    StepLimitExceeded,
)


def counter_graph(limit: int = 3, *, max_steps: int = 25):
    """increment loops until data['n'] reaches ``limit``, then finish."""

    def increment(state: State) -> dict[str, int]:
        return {"n": state.data.get("n", 0) + 1}

    graph: Graph[State] = Graph("counter")
    graph.add_node("increment", increment)
    graph.add_node("finish", lambda s: s.update({"done": True}))
    graph.set_entry_point("increment")
    graph.add_conditional_edges(
        "increment",
        lambda s: "more" if s.data["n"] < limit else "stop",
        {"more": "increment", "stop": "finish"},
    )
    graph.add_edge("finish", END)
    return graph.compile(max_steps=max_steps)


def test_linear_graph_runs_nodes_in_order() -> None:
    visited: list[str] = []
    graph: Graph[State] = Graph()
    graph.add_node("a", lambda s: visited.append("a"))
    graph.add_node("b", lambda s: visited.append("b"))
    graph.set_entry_point("a").add_edge("a", "b").add_edge("b", END)

    final = graph.compile().run(State())

    assert visited == ["a", "b"]
    assert [step.node for step in final.trace] == ["a", "b"]
    assert final.trace[-1].next == END


def test_conditional_edges_loop_until_condition() -> None:
    final = counter_graph(limit=3).run(State())

    assert final.data == {"n": 3, "done": True}
    assert [s.node for s in final.trace] == ["increment"] * 3 + ["finish"]
    assert final.steps == 4


def test_router_without_mapping_returns_node_names() -> None:
    graph: Graph[State] = Graph()
    graph.add_node("triage", lambda s: None)
    graph.add_node("urgent", lambda s: s.update({"lane": "urgent"}))
    graph.add_node("normal", lambda s: s.update({"lane": "normal"}))
    graph.set_entry_point("triage")
    graph.add_conditional_edges("triage", lambda s: "urgent" if s.data["p"] > 5 else "normal")
    graph.add_edge("urgent", END).add_edge("normal", END)
    compiled = graph.compile()

    assert compiled.run(State(data={"p": 9})).data["lane"] == "urgent"
    assert compiled.run(State(data={"p": 1})).data["lane"] == "normal"


def test_router_returning_unmapped_key_raises_routing_error() -> None:
    graph: Graph[State] = Graph()
    graph.add_node("a", lambda s: None)
    graph.set_entry_point("a")
    graph.add_conditional_edges("a", lambda s: "nope", {"ok": END})
    with pytest.raises(RoutingError, match="nope"):
        graph.compile().run(State())


def test_dynamic_router_with_unknown_destination_raises() -> None:
    graph: Graph[State] = Graph()
    graph.add_node("a", lambda s: None)
    graph.set_entry_point("a")
    graph.add_conditional_edges("a", lambda s: "ghost")
    with pytest.raises(RoutingError, match="ghost"):
        graph.compile().run(State())


def test_step_limit_guard_stops_infinite_loops() -> None:
    graph: Graph[State] = Graph()
    graph.add_node("spin", lambda s: None)
    graph.set_entry_point("spin")
    graph.add_conditional_edges("spin", lambda s: "again", {"again": "spin", "done": END})

    with pytest.raises(StepLimitExceeded) as info:
        graph.compile(max_steps=5).run(State())

    assert info.value.limit == 5
    assert info.value.path == ["spin"] * 5


def test_run_level_max_steps_overrides_compiled_default() -> None:
    compiled = counter_graph(limit=10, max_steps=100)
    with pytest.raises(StepLimitExceeded):
        compiled.run(State(), max_steps=4)
    assert compiled.run(State()).data["n"] == 10


def test_exact_step_budget_is_allowed() -> None:
    # 3 increments + finish = 4 node executions.
    assert counter_graph(limit=3, max_steps=4).run(State()).data["done"] is True


def test_node_exceptions_are_wrapped_with_node_name() -> None:
    def boom(state: State) -> None:
        raise ValueError("kaput")

    graph: Graph[State] = Graph()
    graph.add_node("boom", boom).set_entry_point("boom").add_edge("boom", END)
    with pytest.raises(NodeExecutionError, match="boom") as info:
        graph.compile().run(State())
    assert isinstance(info.value.__cause__, ValueError)


def test_stream_yields_one_event_per_node() -> None:
    events = list(counter_graph(limit=2).stream(State()))
    assert [(e.index, e.node, e.next) for e in events] == [
        (0, "increment", "increment"),
        (1, "increment", "finish"),
        (2, "finish", END),
    ]


@dataclass
class Order:
    total: float
    status: str = "new"
    log: list[str] = field(default_factory=list)


def test_graph_is_generic_over_custom_state_types() -> None:
    def price_check(order: Order) -> Order:
        order.log.append("checked")
        return order

    def approve(order: Order) -> Order:
        return Order(total=order.total, status="approved", log=[*order.log, "approved"])

    graph: Graph[Order] = Graph("orders")
    graph.add_node("check", price_check)
    graph.add_node("approve", approve)
    graph.add_node("review", lambda o: setattr(o, "status", "manual-review"))
    graph.set_entry_point("check")
    graph.add_conditional_edges(
        "check", lambda o: o.total < 100, {True: "approve", False: "review"}
    )
    graph.add_edge("approve", END).add_edge("review", END)
    compiled = graph.compile()

    assert compiled.run(Order(total=20)).status == "approved"
    assert compiled.run(Order(total=500)).status == "manual-review"


def test_mapping_update_requires_state_type() -> None:
    graph: Graph[Order] = Graph()
    graph.add_node("a", lambda o: {"status": "x"}).set_entry_point("a").add_edge("a", END)
    with pytest.raises(NodeExecutionError, match="mapping updates"):
        graph.compile().run(Order(total=1))


def test_node_returning_wrong_type_is_rejected() -> None:
    graph: Graph[State] = Graph()
    graph.add_node("a", lambda s: 42).set_entry_point("a").add_edge("a", END)
    with pytest.raises(NodeExecutionError, match="expected State"):
        graph.compile().run(State())


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda g: g.add_node("a", lambda s: None).add_edge("a", END), "no entry point"),
        (lambda g: g.set_entry_point("ghost"), "entry point 'ghost'"),
        (
            lambda g: g.add_node("a", lambda s: None).set_entry_point("a").add_edge("a", "b"),
            "unknown node 'b'",
        ),
        (lambda g: g.add_node("a", lambda s: None).set_entry_point("a"), "without an outgoing"),
        (
            lambda g: (
                g.add_node("a", lambda s: None)
                .add_node("b", lambda s: None)
                .set_entry_point("a")
                .add_edge("a", "b")
                .add_edge("a", END)
                .add_edge("b", END)
            ),
            "2 outgoing edges",
        ),
        (
            lambda g: (
                g.add_node("a", lambda s: None)
                .add_node("orphan", lambda s: None)
                .set_entry_point("a")
                .add_edge("a", END)
                .add_edge("orphan", END)
            ),
            "unreachable",
        ),
        (
            lambda g: (
                g.add_node("a", lambda s: None)
                .set_entry_point("a")
                .add_conditional_edges("a", lambda s: "x", {"x": "missing"})
            ),
            "unknown node 'missing'",
        ),
        (
            lambda g: g.add_node("a", lambda s: None).set_entry_point("a").add_edge("z", END),
            "unknown node 'z'",
        ),
    ],
)
def test_compile_rejects_invalid_graphs(build, message: str) -> None:
    graph: Graph[State] = Graph()
    build(graph)
    with pytest.raises(GraphValidationError, match=message):
        graph.compile()


def test_add_node_rejects_duplicates_and_reserved_names() -> None:
    graph: Graph[State] = Graph()
    graph.add_node("a", lambda s: None)
    with pytest.raises(GraphValidationError, match="already defined"):
        graph.add_node("a", lambda s: None)
    with pytest.raises(GraphValidationError, match="reserved"):
        graph.add_node(END, lambda s: None)
    with pytest.raises(GraphValidationError, match="callable"):
        graph.add_node("b", "not callable")  # type: ignore[arg-type]


def test_to_mermaid_describes_nodes_and_edges() -> None:
    diagram = counter_graph().to_mermaid()
    assert diagram.startswith("flowchart TD")
    assert "__start__([start]) --> increment" in diagram
    assert "increment -.->|more| increment" in diagram
    assert "increment -.->|stop| finish" in diagram
    assert f"finish --> {END}" in diagram
