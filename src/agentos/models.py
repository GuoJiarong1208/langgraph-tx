from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, TypeAlias

JSONValue: TypeAlias = (
    bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"] | None
)
State: TypeAlias = dict[str, JSONValue]
Number: TypeAlias = int | float


def copy_value(value: JSONValue) -> JSONValue:
    """Validate and detach values so memory and SQLite use the same schema."""
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) is list:
        return [copy_value(item) for item in value]
    if type(value) is dict:
        return copy_state(value)
    raise ValueError("State values must be JSON values with finite numbers")


def copy_state(state: State) -> State:
    if any(type(key) is not str for key in state):
        raise ValueError("State keys must be strings")
    return {key: copy_value(value) for key, value in state.items()}


@dataclass(frozen=True)
class Snapshot:
    state: State
    versions: dict[str, int]
    keyset_version: int = 0

    @classmethod
    def initial(cls, state: State) -> Snapshot:
        detached = copy_state(state)
        return cls(detached, dict.fromkeys(detached, 0))


@dataclass(frozen=True)
class SetValue:
    value: JSONValue


@dataclass(frozen=True)
class AddValue:
    delta: Number


Operation: TypeAlias = SetValue | AddValue


@dataclass(frozen=True)
class FieldChange:
    key: str
    observed_version: int | None
    current_version: int | None
    before: JSONValue
    current: JSONValue


@dataclass(frozen=True)
class Conflict:
    kind: Literal["version", "constraint"]
    reason: str
    changes: tuple[FieldChange, ...]
    proposed: State
    keyset_changed: bool = False
    stale_reads: tuple[str, ...] = ()


@dataclass(frozen=True)
class MergeRequest:
    base: Snapshot
    current: Snapshot
    read_set: dict[str, int | None]
    writes: dict[str, Operation]
    proposed: State
    changes: tuple[FieldChange, ...]


@dataclass(frozen=True)
class CommitResult:
    status: Literal["committed", "merged", "conflict"]
    versions: dict[str, int] = field(default_factory=dict)
    conflict: Conflict | None = None
    duration_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status != "conflict"


@dataclass(frozen=True)
class CommitMetrics:
    """Outcome counts for one coordinator, including individual repair attempts."""

    committed: int = 0
    merged: int = 0
    version_conflicts: int = 0
    constraint_conflicts: int = 0

    @property
    def conflicts(self) -> int:
        return self.version_conflicts + self.constraint_conflicts

    @property
    def attempts(self) -> int:
        return self.committed + self.merged + self.conflicts
