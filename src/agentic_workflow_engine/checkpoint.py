"""Durable checkpoints: persist :class:`State` after every node and resume a run later.

A :class:`Checkpoint` captures everything needed to continue a run: the state
serialized to plain JSON, the index of the next step and the node that must run
next (:data:`~agentic_workflow_engine.graph.END` once the run is finished).
Storage goes through the tiny :class:`Checkpointer` protocol; an in-memory
backend (tests, notebooks) and an atomic file backend (one JSON file per run)
are provided.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .errors import CheckpointError
from .messages import Message, ToolCall, Usage
from .state import ApprovalRecord, State, StepRecord

SCHEMA_VERSION = 1

_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def validate_run_id(run_id: str) -> str:
    """Reject ids that could escape the checkpoint directory or be ambiguous."""
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id) or ".." in run_id:
        raise CheckpointError(
            f"invalid run_id {run_id!r}: use 1-128 letters, digits, '.', '_' or '-', "
            "starting with a letter or digit"
        )
    return run_id


# -- State <-> JSON-compatible dict ---------------------------------------------------------


def state_to_dict(state: State) -> dict[str, Any]:
    """Convert ``state`` to plain JSON types. Raises :class:`CheckpointError` if
    ``state.data`` holds something JSON cannot represent."""
    payload = {
        "messages": [
            {
                "role": m.role,
                "content": m.content,
                "tool_calls": [
                    {"id": c.id, "name": c.name, "arguments": c.arguments} for c in m.tool_calls
                ],
                "tool_call_id": m.tool_call_id,
                "name": m.name,
                "is_error": m.is_error,
            }
            for m in state.messages
        ],
        "data": state.data,
        "trace": [{"index": t.index, "node": t.node, "next": t.next} for t in state.trace],
        "approvals": [
            {"tool": a.tool, "call_id": a.call_id, "approved": a.approved, "reason": a.reason}
            for a in state.approvals
        ],
        "usage": {
            "input_tokens": state.usage.input_tokens,
            "output_tokens": state.usage.output_tokens,
        },
    }
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise CheckpointError(f"state is not JSON serializable: {exc}") from exc
    return payload


def state_from_dict(payload: dict[str, Any]) -> State:
    """Inverse of :func:`state_to_dict`."""
    try:
        return State(
            messages=[
                Message(
                    role=m["role"],
                    content=m["content"],
                    tool_calls=[
                        ToolCall(id=c["id"], name=c["name"], arguments=dict(c["arguments"]))
                        for c in m["tool_calls"]
                    ],
                    tool_call_id=m["tool_call_id"],
                    name=m["name"],
                    is_error=m["is_error"],
                )
                for m in payload["messages"]
            ],
            data=dict(payload["data"]),
            trace=[StepRecord(t["index"], t["node"], t["next"]) for t in payload["trace"]],
            approvals=[
                ApprovalRecord(a["tool"], a["call_id"], a["approved"], a["reason"])
                for a in payload["approvals"]
            ],
            usage=Usage(payload["usage"]["input_tokens"], payload["usage"]["output_tokens"]),
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise CheckpointError(f"malformed state payload: {exc!r}") from exc


# -- Checkpoint ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """Snapshot taken after a node ran and its outgoing edge was resolved."""

    run_id: str
    step: int
    """Number of nodes executed so far (the index of the next step)."""
    next_node: str
    """Node to run next, or ``END`` when the run is complete."""
    state: dict[str, Any]
    """Output of :func:`state_to_dict`."""

    def to_json(self) -> str:
        return json.dumps(
            {
                "version": SCHEMA_VERSION,
                "run_id": self.run_id,
                "step": self.step,
                "next_node": self.next_node,
                "state": self.state,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )

    @classmethod
    def from_json(cls, text: str) -> Checkpoint:
        try:
            raw = json.loads(text)
            if raw["version"] != SCHEMA_VERSION:
                raise CheckpointError(
                    f"unsupported checkpoint version {raw['version']!r} "
                    f"(this release reads version {SCHEMA_VERSION})"
                )
            return cls(
                run_id=raw["run_id"],
                step=int(raw["step"]),
                next_node=raw["next_node"],
                state=raw["state"],
            )
        except CheckpointError:
            raise
        except (ValueError, KeyError, TypeError) as exc:
            raise CheckpointError(f"corrupt checkpoint: {exc!r}") from exc

    def restore_state(self) -> State:
        return state_from_dict(self.state)


# -- Backends ------------------------------------------------------------------------------


@runtime_checkable
class Checkpointer(Protocol):
    """Storage for the latest checkpoint of each run."""

    def save(self, checkpoint: Checkpoint) -> None:
        """Persist ``checkpoint``, replacing any earlier one for the same run."""

    def load(self, run_id: str) -> Checkpoint | None:
        """Return the latest checkpoint of ``run_id`` or ``None`` if there is none."""

    def delete(self, run_id: str) -> None:
        """Forget ``run_id``. Deleting an unknown run is not an error."""


class InMemoryCheckpointer:
    """Keeps the latest checkpoint of each run in a dict (JSON round trip included,
    so it catches serialization problems exactly like the file backend)."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    def save(self, checkpoint: Checkpoint) -> None:
        self._store[validate_run_id(checkpoint.run_id)] = checkpoint.to_json()

    def load(self, run_id: str) -> Checkpoint | None:
        text = self._store.get(validate_run_id(run_id))
        return None if text is None else Checkpoint.from_json(text)

    def delete(self, run_id: str) -> None:
        self._store.pop(validate_run_id(run_id), None)

    def run_ids(self) -> list[str]:
        return sorted(self._store)


class FileCheckpointer:
    """One ``<run_id>.json`` file per run inside ``directory``.

    Writes go to a temporary file in the same directory followed by an atomic
    ``os.replace``, so a crash mid-write never leaves a truncated checkpoint.
    """

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.directory = Path(directory)

    def _path(self, run_id: str) -> Path:
        return self.directory / f"{validate_run_id(run_id)}.json"

    def save(self, checkpoint: Checkpoint) -> None:
        path = self._path(checkpoint.run_id)
        self.directory.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.directory, prefix=".ckpt-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(checkpoint.to_json())
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def load(self, run_id: str) -> Checkpoint | None:
        path = self._path(run_id)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        return Checkpoint.from_json(text)

    def delete(self, run_id: str) -> None:
        self._path(run_id).unlink(missing_ok=True)

    def run_ids(self) -> list[str]:
        if not self.directory.is_dir():
            return []
        return sorted(p.stem for p in self.directory.glob("*.json"))
