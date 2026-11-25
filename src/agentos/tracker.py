from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextvars import ContextVar
from copy import deepcopy

from .models import AddValue, JSONValue, Number, Operation, SetValue, Snapshot, State, copy_value


class StateTracker(Mapping[str, JSONValue]):
    """Record reads and stage writes against one isolated node snapshot."""

    def __init__(self, snapshot: Snapshot, *, owner: object) -> None:
        self._snapshot = snapshot
        self._owner = owner
        self._reads: dict[str, int | None] = {}
        self._writes: dict[str, Operation] = {}
        self._tool_results: State = {}
        self._observed_keyset = False
        self._closed = False

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("This tracker has already been submitted or closed")

    def __getitem__(self, key: str) -> JSONValue:
        self._ensure_open()
        self._reads[key] = self._snapshot.versions.get(key)
        return deepcopy(self._snapshot.state[key])

    def __iter__(self) -> Iterator[str]:
        self._ensure_open()
        self._observed_keyset = True
        return iter(self._snapshot.state)

    def __len__(self) -> int:
        self._ensure_open()
        self._observed_keyset = True
        return len(self._snapshot.state)

    @property
    def read_set(self) -> dict[str, int | None]:
        return dict(self._reads)

    @property
    def write_set(self) -> dict[str, Operation]:
        return deepcopy(self._writes)

    @property
    def tool_results(self) -> State:
        return deepcopy(self._tool_results)

    def remember_tool_result(self, call_id: str, result: JSONValue) -> None:
        """Keep a read-only tool result for this node's conflict handler."""
        self._ensure_open()
        if type(call_id) is not str:
            raise ValueError("Tool call IDs must be strings")
        self._tool_results[call_id] = copy_value(result)

    def set(self, key: str, value: JSONValue) -> None:
        """Propose an absolute replacement for one top-level field."""
        self._ensure_open()
        if type(key) is not str:
            raise ValueError("State keys must be strings")
        self._writes[key] = SetValue(copy_value(value))

    def add(self, key: str, delta: Number) -> None:
        """Propose a numeric delta for an existing numeric field."""
        self._ensure_open()
        if type(delta) not in (int, float):
            raise ValueError("A numeric delta must be an int or float")
        copy_value(delta)
        base = self._snapshot.state.get(key)
        if type(base) not in (int, float):
            raise ValueError(f"Cannot apply a numeric delta to {key!r}")
        copy_value(base + delta)
        self._writes[key] = AddValue(delta)

    def _seal(self, owner: object) -> None:
        if self._owner is not owner:
            raise ValueError("This tracker belongs to another coordinator")
        self._ensure_open()
        self._closed = True


_active_tracker: ContextVar[StateTracker | None] = ContextVar("agentos_tracker", default=None)


def current_tracker() -> StateTracker:
    tracker = _active_tracker.get()
    if tracker is None:
        raise RuntimeError("No tracker is active in this node")
    tracker._ensure_open()
    return tracker
