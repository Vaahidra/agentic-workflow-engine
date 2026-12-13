"""Graph builder and runtime.

A workflow is a directed graph of named nodes. Each node is a callable that
receives the current state and either mutates it in place (returning ``None``),
returns a replacement state of the same type, or, when the state is a
:class:`~agentic_workflow_engine.state.State`, returns a mapping merged into
``state.data``.

After a node runs, exactly one outgoing edge decides what runs next:

* a static edge (``add_edge``), or
* a conditional edge (``add_conditional_edges``) whose router inspects the state
  and returns a key, translated to a node name through an optional mapping.

The run stops when the special :data:`END` destination is reached. A step
limit guards against infinite loops (for example a model that keeps calling
tools forever).
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from .checkpoint import Checkpoint, Checkpointer, state_from_dict, state_to_dict, validate_run_id
from .errors import (
    CheckpointError,
    GraphValidationError,
    NodeExecutionError,
    RoutingError,
    StepLimitExceeded,
    WorkflowError,
)
from .state import State, StepRecord

END = "__end__"
"""Destination that terminates a run."""

S = TypeVar("S")

NodeFn = Callable[[S], Any]
Router = Callable[[S], Hashable]


@dataclass(frozen=True, slots=True)
class Edge:
    source: str
    target: str


@dataclass(frozen=True, slots=True)
class ConditionalEdge(Generic[S]):
    source: str
    router: Callable[[S], Hashable]
    mapping: Mapping[Hashable, str] | None = None

    def targets(self) -> set[str] | None:
        """Statically known destinations, or ``None`` if the router is free-form."""
        return None if self.mapping is None else set(self.mapping.values())


@dataclass(frozen=True, slots=True)
class StepEvent(Generic[S]):
    """Emitted by :meth:`CompiledGraph.stream` after every executed node."""

    index: int
    node: str
    next: str
    state: S


class Graph(Generic[S]):
    """Mutable builder. Call :meth:`compile` to obtain a runnable, validated graph."""

    def __init__(self, name: str = "workflow") -> None:
        self.name = name
        self._nodes: dict[str, NodeFn[S]] = {}
        self._edges: dict[str, list[Edge | ConditionalEdge[S]]] = {}
        self._entry: str | None = None

    # -- construction -------------------------------------------------------------------------

    def add_node(self, name: str, fn: NodeFn[S]) -> Graph[S]:
        if not name or not isinstance(name, str):
            raise GraphValidationError("node name must be a non-empty string")
        if name == END:
            raise GraphValidationError(f"{END!r} is reserved and cannot be used as a node name")
        if name in self._nodes:
            raise GraphValidationError(f"node {name!r} is already defined")
        if not callable(fn):
            raise GraphValidationError(f"node {name!r} must be callable")
        self._nodes[name] = fn
        return self

    def add_edge(self, source: str, target: str) -> Graph[S]:
        self._edges.setdefault(source, []).append(Edge(source, target))
        return self

    def add_conditional_edges(
        self,
        source: str,
        router: Callable[[S], Hashable],
        mapping: Mapping[Hashable, str] | None = None,
    ) -> Graph[S]:
        """Route from ``source`` according to ``router(state)``.

        When ``mapping`` is given, the router's return value is looked up in it;
        otherwise the router must return a node name (or :data:`END`) directly.
        """
        if not callable(router):
            raise GraphValidationError(f"router for {source!r} must be callable")
        frozen = dict(mapping) if mapping is not None else None
        self._edges.setdefault(source, []).append(ConditionalEdge(source, router, frozen))
        return self

    def set_entry_point(self, name: str) -> Graph[S]:
        self._entry = name
        return self

    # -- compilation --------------------------------------------------------------------------

    def compile(self, *, max_steps: int = 25) -> CompiledGraph[S]:
        if max_steps < 1:
            raise GraphValidationError("max_steps must be >= 1")
        if self._entry is None:
            raise GraphValidationError("no entry point: call set_entry_point()")
        if self._entry not in self._nodes:
            raise GraphValidationError(f"entry point {self._entry!r} is not a node")

        known = set(self._nodes) | {END}
        outgoing: dict[str, Edge | ConditionalEdge[S]] = {}
        for source, edges in self._edges.items():
            if source not in self._nodes:
                raise GraphValidationError(f"edge declared from unknown node {source!r}")
            if len(edges) > 1:
                raise GraphValidationError(
                    f"node {source!r} has {len(edges)} outgoing edges; use a single "
                    "conditional edge to branch"
                )
            edge = edges[0]
            targets = {edge.target} if isinstance(edge, Edge) else edge.targets()
            for target in targets or ():
                if target not in known:
                    raise GraphValidationError(
                        f"edge from {source!r} points to unknown node {target!r}"
                    )
            outgoing[source] = edge

        missing = sorted(set(self._nodes) - set(outgoing))
        if missing:
            raise GraphValidationError(
                f"nodes without an outgoing edge: {missing} (add an edge to END to stop)"
            )

        if all(
            not isinstance(e, ConditionalEdge) or e.mapping is not None for e in outgoing.values()
        ):
            unreachable = sorted(set(self._nodes) - _reachable(self._entry, outgoing))
            if unreachable:
                raise GraphValidationError(f"nodes unreachable from the entry point: {unreachable}")

        return CompiledGraph(self.name, dict(self._nodes), outgoing, self._entry, max_steps)


def _reachable(entry: str, outgoing: Mapping[str, Edge | ConditionalEdge[Any]]) -> set[str]:
    seen: set[str] = set()
    stack = [entry]
    while stack:
        node = stack.pop()
        if node in seen or node == END:
            continue
        seen.add(node)
        edge = outgoing[node]
        stack.extend([edge.target] if isinstance(edge, Edge) else (edge.targets() or ()))
    return seen


class CompiledGraph(Generic[S]):
    """Immutable, validated graph. Safe to run many times, sequentially or concurrently
    (as long as each run gets its own state object)."""

    def __init__(
        self,
        name: str,
        nodes: dict[str, NodeFn[S]],
        outgoing: dict[str, Edge | ConditionalEdge[S]],
        entry: str,
        max_steps: int,
    ) -> None:
        self.name = name
        self._nodes = nodes
        self._outgoing = outgoing
        self.entry = entry
        self.max_steps = max_steps

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(self._nodes)

    def run(
        self,
        state: S,
        *,
        max_steps: int | None = None,
        checkpointer: Checkpointer | None = None,
        run_id: str | None = None,
    ) -> S:
        """Execute the graph until :data:`END` and return the final state."""
        for event in self.stream(
            state, max_steps=max_steps, checkpointer=checkpointer, run_id=run_id
        ):
            state = event.state
        return state

    def stream(
        self,
        state: S,
        *,
        max_steps: int | None = None,
        checkpointer: Checkpointer | None = None,
        run_id: str | None = None,
    ) -> Iterator[StepEvent[S]]:
        """Execute the graph lazily, yielding a :class:`StepEvent` after every node.

        With a ``checkpointer`` (and a ``run_id`` naming the run) the state is
        saved after every node, before the event is yielded, so
        :meth:`resume` can continue from the last completed node. Checkpointing
        requires the built-in :class:`State` and a JSON-serializable ``state.data``.
        A run id that already has a checkpoint is refused rather than overwritten:
        resume it or delete it first.
        """
        limit = self._limit(max_steps)
        if checkpointer is not None:
            if run_id is None:
                raise ValueError("run_id is required when a checkpointer is given")
            validate_run_id(run_id)
            if not isinstance(state, State):
                raise CheckpointError("checkpointing is only supported for State")
            if checkpointer.load(run_id) is not None:
                raise CheckpointError(
                    f"run {run_id!r} already has a checkpoint: call resume() to continue it "
                    "or delete() it to start over"
                )
        return self._drive(state, self.entry, 0, [], limit, checkpointer, run_id)

    def resume(
        self,
        run_id: str,
        checkpointer: Checkpointer,
        *,
        max_steps: int | None = None,
    ) -> S:
        """Continue ``run_id`` from its last checkpoint and return the final state.

        A run that already reached :data:`END` returns its stored final state
        without executing anything. ``max_steps`` bounds the *total* number of
        nodes of the run, including those executed before the interruption.
        """
        state: S | None = None
        for event in self.resume_stream(run_id, checkpointer, max_steps=max_steps):
            state = event.state
        if state is None:
            checkpoint = self._load(run_id, checkpointer)
            return state_from_dict(checkpoint.state)  # type: ignore[return-value]
        return state

    def resume_stream(
        self,
        run_id: str,
        checkpointer: Checkpointer,
        *,
        max_steps: int | None = None,
    ) -> Iterator[StepEvent[S]]:
        """Like :meth:`resume`, but yields a :class:`StepEvent` per executed node."""
        limit = self._limit(max_steps)
        checkpoint = self._load(run_id, checkpointer)
        current = checkpoint.next_node
        if current != END and current not in self._nodes:
            raise CheckpointError(
                f"checkpoint of run {run_id!r} points to node {current!r}, "
                f"which is not in graph {self.name!r}"
            )
        state: S = state_from_dict(checkpoint.state)  # type: ignore[assignment]
        path = [record.node for record in state.trace]  # type: ignore[attr-defined]
        return self._drive(state, current, checkpoint.step, path, limit, checkpointer, run_id)

    @staticmethod
    def _load(run_id: str, checkpointer: Checkpointer) -> Checkpoint:
        checkpoint = checkpointer.load(run_id)
        if checkpoint is None:
            raise CheckpointError(f"no checkpoint found for run {run_id!r}")
        return checkpoint

    def _limit(self, max_steps: int | None) -> int:
        limit = self.max_steps if max_steps is None else max_steps
        if limit < 1:
            raise ValueError("max_steps must be >= 1")
        return limit

    def _drive(
        self,
        state: S,
        current: str,
        index: int,
        path: list[str],
        limit: int,
        checkpointer: Checkpointer | None,
        run_id: str | None,
    ) -> Iterator[StepEvent[S]]:
        while current != END:
            if index >= limit:
                raise StepLimitExceeded(limit, path)
            state = self._execute(current, state)
            nxt = self._resolve(current, state)
            path.append(current)
            if isinstance(state, State):
                state.trace.append(StepRecord(index=index, node=current, next=nxt))
                if checkpointer is not None and run_id is not None:
                    checkpointer.save(Checkpoint(run_id, index + 1, nxt, state_to_dict(state)))
            yield StepEvent(index=index, node=current, next=nxt, state=state)
            index += 1
            current = nxt

    def _execute(self, name: str, state: S) -> S:
        fn = self._nodes[name]
        try:
            result = fn(state)
        except WorkflowError:
            raise
        except Exception as exc:
            raise NodeExecutionError(name, exc) from exc
        if result is None or result is state:
            return state
        if isinstance(result, Mapping):
            if not isinstance(state, State):
                raise NodeExecutionError(
                    name, TypeError("mapping updates are only supported for State")
                )
            state.update(result)
            return state
        if not isinstance(result, type(state)):
            raise NodeExecutionError(
                name,
                TypeError(
                    f"node returned {type(result).__name__}, expected "
                    f"{type(state).__name__}, a mapping or None"
                ),
            )
        return result

    def _resolve(self, name: str, state: S) -> str:
        edge = self._outgoing[name]
        if isinstance(edge, Edge):
            return edge.target
        try:
            key = edge.router(state)
        except WorkflowError:
            raise
        except Exception as exc:
            raise NodeExecutionError(f"{name}:router", exc) from exc
        if edge.mapping is not None:
            if key not in edge.mapping:
                expected = sorted(map(str, edge.mapping))
                raise RoutingError(
                    f"router of {name!r} returned {key!r}; expected one of {expected}"
                )
            return edge.mapping[key]
        if not isinstance(key, str) or (key != END and key not in self._nodes):
            raise RoutingError(f"router of {name!r} returned unknown destination {key!r}")
        return key

    def to_mermaid(self) -> str:
        """Render the graph as a Mermaid flowchart (handy for docs and debugging)."""
        lines = ["flowchart TD", f"    __start__([start]) --> {self.entry}"]
        lines += [f"    {node}[{node}]" for node in self._nodes]
        for source, edge in self._outgoing.items():
            if isinstance(edge, Edge):
                lines.append(f"    {source} --> {edge.target}")
            elif edge.mapping is None:
                lines.append(f"    {source} -.->|dynamic| __dynamic__{{{{?}}}}")
            else:
                for key, target in edge.mapping.items():
                    label = "end" if key == END else key
                    lines.append(f"    {source} -.->|{label}| {target}")
        if any(
            (isinstance(e, Edge) and e.target == END)
            or (isinstance(e, ConditionalEdge) and END in (e.targets() or ()))
            for e in self._outgoing.values()
        ):
            lines.append(f"    {END}([end])")
        return "\n".join(lines)
