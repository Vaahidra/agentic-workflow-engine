"""Short-term conversational memory with token-budget trimming.

The transcript stored in :class:`~agentic_workflow_engine.state.State` is never
modified; trimming produces the *window* actually sent to the model.

Trimming rules, applied until the window fits the budget:

1. ``system`` messages are pinned and always kept.
2. Whole *turns* (a user message and everything that follows it until the
   next user message) are dropped oldest first, always keeping the latest turn.
3. Inside the latest turn, completed tool exchanges (an assistant message with
   its tool results) are dropped oldest first, always keeping the opening user
   message and the most recent exchange.

An assistant ``tool_use`` is therefore never separated from its tool results,
and the window always starts with a user message, which keeps every provider
happy. If the latest exchange alone exceeds the budget it is kept anyway: the
budget is a target, not a hard truncation of content.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from .messages import Message

TokenCounter = Callable[[Message], int]

MESSAGE_OVERHEAD_TOKENS = 4


def approximate_token_count(message: Message) -> int:
    """Cheap, dependency-free estimate (~4 characters per token plus framing overhead).

    Swap in a real tokenizer through the ``token_counter`` argument when accuracy matters.
    """
    chars = len(message.content)
    for call in message.tool_calls:
        chars += len(call.name) + len(json.dumps(call.arguments, default=str))
    return MESSAGE_OVERHEAD_TOKENS + math.ceil(chars / 4)


@dataclass(frozen=True, slots=True)
class TrimResult:
    kept: list[Message]
    dropped: list[Message]
    tokens: int


def trim_messages(
    messages: Sequence[Message],
    max_tokens: int,
    token_counter: TokenCounter = approximate_token_count,
) -> TrimResult:
    """Return the most recent messages fitting in ``max_tokens`` (see module docstring)."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    cost = {id(m): token_counter(m) for m in messages}
    pinned = [m for m in messages if m.role == "system"]
    turns = _split_turns([m for m in messages if m.role != "system"])

    def total() -> int:
        return sum(cost[id(m)] for m in pinned) + sum(cost[id(m)] for turn in turns for m in turn)

    dropped: list[Message] = []
    while total() > max_tokens and len(turns) > 1:
        dropped += turns.pop(0)

    if turns and total() > max_tokens:
        head, exchanges = _split_exchanges(turns[0])
        while total() > max_tokens and len(exchanges) > 1:
            dropped += exchanges.pop(0)
            turns[0] = head + [m for exchange in exchanges for m in exchange]

    kept_ids = {id(m) for m in pinned} | {id(m) for turn in turns for m in turn}
    kept = [m for m in messages if id(m) in kept_ids]
    order = {id(m): i for i, m in enumerate(messages)}
    dropped.sort(key=lambda m: order[id(m)])
    return TrimResult(kept=kept, dropped=dropped, tokens=total())


def _split_turns(messages: list[Message]) -> list[list[Message]]:
    turns: list[list[Message]] = []
    for message in messages:
        if message.role == "user" or not turns:
            turns.append([message])
        else:
            turns[-1].append(message)
    return turns


def _split_exchanges(turn: list[Message]) -> tuple[list[Message], list[list[Message]]]:
    """Split a turn into its leading user message(s) and assistant/tool exchanges."""
    head: list[Message] = []
    exchanges: list[list[Message]] = []
    for message in turn:
        if message.role == "assistant":
            exchanges.append([message])
        elif exchanges:
            exchanges[-1].append(message)
        else:
            head.append(message)
    return head, exchanges


class ShortTermMemory:
    """A rolling conversation buffer bounded by a token budget.

    Use it two ways:

    * as a buffer carried across runs (``add`` / ``messages``), trimmed on insert;
    * as a policy applied to a transcript (``window``) by the prebuilt agent.

    Args:
        max_tokens: Token budget for the window.
        token_counter: Function estimating the tokens of one message.
    """

    def __init__(
        self, max_tokens: int = 4000, *, token_counter: TokenCounter = approximate_token_count
    ) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        self.max_tokens = max_tokens
        self.token_counter = token_counter
        self._buffer: list[Message] = []
        self.evicted: int = 0

    def add(self, message: Message) -> None:
        self.extend([message])

    def extend(self, messages: Iterable[Message]) -> None:
        self._buffer.extend(messages)
        result = trim_messages(self._buffer, self.max_tokens, self.token_counter)
        self.evicted += len(result.dropped)
        self._buffer = result.kept

    @property
    def messages(self) -> list[Message]:
        return list(self._buffer)

    def total_tokens(self) -> int:
        return sum(self.token_counter(m) for m in self._buffer)

    def window(self, messages: Sequence[Message]) -> list[Message]:
        """Budgeted view of ``messages``; the input sequence is not modified."""
        return trim_messages(messages, self.max_tokens, self.token_counter).kept

    def clear(self) -> None:
        self._buffer.clear()
        self.evicted = 0

    def __len__(self) -> int:
        return len(self._buffer)
