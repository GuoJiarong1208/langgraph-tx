from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import replace
from time import perf_counter

from .models import (
    CommitMetrics,
    CommitResult,
    Conflict,
    FieldChange,
    MergeRequest,
    SetValue,
    Snapshot,
    State,
    copy_state,
)
from .store import StateStore
from .tracker import StateTracker

Constraint = Callable[[State], str | None]
Merger = Callable[[MergeRequest], State | None]


class CommitCoordinator:
    def __init__(
        self,
        store: StateStore,
        *,
        constraints: Iterable[Constraint] = (),
        merger: Merger | None = None,
    ) -> None:
        self._store = store
        self._constraints = tuple(constraints)
        self._merger = merger
        self._owner = object()
        self._outcomes: Counter[str] = Counter()

    async def snapshot(self) -> Snapshot:
        return await self._store.snapshot()

    async def begin(self) -> StateTracker:
        return StateTracker(await self.snapshot(), owner=self._owner)

    async def commit(self, tracker: StateTracker) -> CommitResult:
        started = perf_counter()
        tracker._seal(self._owner)
        result = await self._store.update(lambda current: self._apply(tracker, current))
        self._record_result(result)
        return replace(result, duration_ms=(perf_counter() - started) * 1000)

    def metrics(self) -> CommitMetrics:
        """Capture counts for the lifetime of this coordinator in the current process."""
        return CommitMetrics(
            committed=self._outcomes["committed"],
            merged=self._outcomes["merged"],
            version_conflicts=self._outcomes["version"],
            constraint_conflicts=self._outcomes["constraint"],
        )

    def _record_result(self, result: CommitResult | None) -> None:
        if result is not None:
            outcome = result.conflict.kind if result.conflict is not None else result.status
            self._outcomes[outcome] += 1

    def _apply(
        self, tracker: StateTracker, current: Snapshot
    ) -> tuple[Snapshot | None, CommitResult]:
        base = tracker._snapshot
        writes = tracker._writes
        proposed: State = {}
        for key, operation in writes.items():
            if isinstance(operation, SetValue):
                proposed[key] = operation.value
            else:
                proposed[key] = base.state[key] + operation.delta

        observed_versions = {key: base.versions.get(key) for key in writes} | tracker.read_set
        stale = {
            key for key, observed in observed_versions.items()
            if observed != current.versions.get(key)
        }
        keyset_changed = tracker._observed_keyset and base.keyset_version != current.keyset_version
        changed_keys = stale | (current.state.keys() - base.state.keys() if keyset_changed else set())
        changes = tuple(
            FieldChange(
                key=key,
                observed_version=base.versions.get(key),
                current_version=current.versions.get(key),
                before=deepcopy(base.state.get(key)),
                current=deepcopy(current.state.get(key)),
            )
            for key in sorted(changed_keys)
        )

        patch = proposed
        status = "committed"
        if stale or keyset_changed:
            stale_reads = tuple(sorted(stale - writes.keys()))
            if keyset_changed or stale_reads:
                reason = "The proposal depends on stale reads outside its write set"
                conflict = Conflict(
                    "version", reason, changes, deepcopy(proposed), keyset_changed, stale_reads,
                )
                return None, CommitResult("conflict", conflict=conflict)
            patch = self._merge(tracker, current, proposed, changes)
            if patch is None:
                reason = "Concurrent changes could not be merged with the proposal"
                conflict = Conflict("version", reason, changes, deepcopy(proposed))
                return None, CommitResult("conflict", conflict=conflict)
            status = "merged"

        candidate = current.state | patch
        for constraint in self._constraints:
            reason = constraint(deepcopy(candidate))
            if reason is not None:
                if not isinstance(reason, str) or not reason:
                    raise TypeError("A constraint must return None or a nonempty error string")
                conflict = Conflict("constraint", reason, changes, deepcopy(patch))
                return None, CommitResult("conflict", conflict=conflict)

        if not patch:
            return None, CommitResult(status)
        versions = {key: current.versions.get(key, 0) + 1 for key in patch}
        updated = Snapshot(
            state=candidate,
            versions=current.versions | versions,
            keyset_version=current.keyset_version + int(bool(patch.keys() - current.state.keys())),
        )
        return updated, CommitResult(status, versions=versions)

    def _merge(
        self,
        tracker: StateTracker,
        current: Snapshot,
        proposed: State,
        changes: tuple[FieldChange, ...],
    ) -> State | None:
        if self._merger is None:
            return None
        request = MergeRequest(
            deepcopy(tracker._snapshot), deepcopy(current), tracker.read_set,
            tracker.write_set, deepcopy(proposed), deepcopy(changes),
        )
        patch = self._merger(request)
        if patch is None:
            return None
        if patch.keys() != proposed.keys():
            raise ValueError("A merged patch must preserve the proposal's write set")
        return copy_state(patch)
