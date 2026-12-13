"""Exception hierarchy. Every error raised by the engine derives from :class:`WorkflowError`."""

from __future__ import annotations


class WorkflowError(Exception):
    """Base class for all engine errors."""


class GraphValidationError(WorkflowError):
    """The graph definition is inconsistent and cannot be compiled."""


class RoutingError(WorkflowError):
    """A conditional edge produced a destination that does not exist."""


class StepLimitExceeded(WorkflowError):
    """The run executed ``limit`` nodes without reaching ``END``."""

    def __init__(self, limit: int, path: list[str]) -> None:
        self.limit = limit
        self.path = path
        tail = " -> ".join(path[-6:])
        super().__init__(f"step limit of {limit} reached without reaching END (last nodes: {tail})")


class NodeExecutionError(WorkflowError):
    """A node raised an unexpected exception. The original is available as ``__cause__``."""

    def __init__(self, node: str, error: BaseException) -> None:
        self.node = node
        super().__init__(f"node {node!r} failed: {type(error).__name__}: {error}")


class CheckpointError(WorkflowError):
    """A checkpoint cannot be written, read or resumed (bad run id, corrupt or
    unserializable content, unknown run, graph mismatch)."""


class ToolError(WorkflowError):
    """Base class for tool related errors."""


class ToolNotFoundError(ToolError):
    """No tool with the requested name is registered."""


class ToolSchemaError(ToolError):
    """A Python signature cannot be expressed as a JSON schema."""


class ToolArgumentError(ToolError):
    """Arguments supplied by the model do not match the tool schema."""


class LLMError(WorkflowError):
    """Base class for LLM client errors."""


class FakeLLMExhaustedError(LLMError):
    """A :class:`FakeLLM` was called more times than it had scripted responses."""
