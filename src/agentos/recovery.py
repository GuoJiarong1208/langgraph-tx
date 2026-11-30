from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from time import perf_counter
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage, messages_from_dict, messages_to_dict

from .coordinator import CommitCoordinator
from .models import CommitResult, Conflict, FieldChange, JSONValue, Snapshot, State, copy_value
from .store import (
    LeaseUnavailable, OperationKey, PendingDelivery, Publication, RecordWrite, SQLiteStore,
    _effect_id, _json,
)
from .tracker import StateTracker, _active_tracker

Update = dict[str, Any]
Effect = RecordWrite | PendingDelivery
EffectBuilder = Callable[[Snapshot, Snapshot], Effect]


class ProposalRejected(ValueError):
    """A well-defined business or input error that a new proposal may resolve."""


@dataclass(frozen=True)
class Intent:
    operation_id: str
    goal: JSONValue


@dataclass(frozen=True)
class RepairRequest:
    goal: JSONValue
    messages: tuple[BaseMessage, ...]
    original_proposal: JSONValue
    conflict: Conflict
    current: State
    tool_results: State
    attempt: int
    failure: str | None


@dataclass(frozen=True)
class RepairAnswer:
    plan: JSONValue
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    failure: str | None = None
    retryable: bool = True


@dataclass(frozen=True)
class RecoveryPolicy:
    identify: Callable[[Update], Intent]
    repair: Callable[[RepairRequest], Awaitable[RepairAnswer]]
    apply: Callable[[Attempt, JSONValue], Awaitable[Update | None]]
    validate: Callable[[Snapshot], Awaitable[str | None]] | None = None
    repair_timeout: float = 15
    lease_seconds: float = 15
    project: Callable[[Update, Snapshot], Update] | None = None

    def __post_init__(self) -> None:
        if not (0 < self.repair_timeout < float("inf") and 0 < self.lease_seconds <= 15):
            raise ValueError("Recovery timeouts must be positive and the lease is at most 15 seconds")


@dataclass(frozen=True)
class CachedRead:
    value: JSONValue
    versions: dict[str, int | None] | None


class Attempt:
    def __init__(self, tracker: StateTracker, intent: Intent) -> None:
        self.tracker = tracker
        self._intent = intent
        self.messages: tuple[BaseMessage, ...] = ()
        self.proposal: JSONValue = None
        self.reads: dict[str, CachedRead] = {}
        self._read_versions: dict[str, dict[str, int | None] | None] = {}
        self.effects: dict[str, EffectBuilder] = {}

    @property
    def intent(self) -> Intent:
        return deepcopy(self._intent)

    def remember(self, messages: Sequence[BaseMessage], proposal: JSONValue) -> None:
        self.tracker._ensure_open()
        self.messages = tuple(deepcopy(messages))
        self.proposal = copy_value(proposal)

    def remember_read(self, call_id: str, name: str, read: CachedRead) -> None:
        self.tracker._ensure_open()
        self.reads[name] = read
        self._read_versions[call_id] = None if call_id in self._read_versions else read.versions

    def stage(self, call_id: str, build: EffectBuilder) -> None:
        self.tracker._ensure_open()
        if not call_id or call_id in self.effects:
            raise ProposalRejected("Write calls must have distinct nonempty IDs within an attempt")
        self.effects[call_id] = build


_attempt: ContextVar[Attempt | None] = ContextVar("agentos_attempt", default=None)


def current_attempt() -> Attempt:
    attempt = _attempt.get()
    if attempt is None:
        raise RuntimeError("No recoverable attempt is active in this node")
    attempt.tracker._ensure_open()
    return attempt


def _verified_prefix(messages: tuple[BaseMessage, ...], verified_calls: set[str]) -> tuple[BaseMessage, ...]:
    """Keep complete tool turns until the first one with unverified evidence."""
    end = 0
    pending: set[str] = set()
    for index, message in enumerate(messages):
        if pending:
            if (
                not isinstance(message, ToolMessage)
                or message.status != "success"
                or message.tool_call_id not in pending
            ):
                break
            pending.remove(message.tool_call_id)
        elif isinstance(message, ToolMessage):
            break
        elif isinstance(message, AIMessage) and message.tool_calls:
            calls = [call.get("id") for call in message.tool_calls]
            if len(set(calls)) != len(calls) or any(call_id not in verified_calls for call_id in calls):
                break
            pending = set(calls)
        if not pending:
            end = index + 1
    return messages[:end]


def merge_commit_records(left: list[Update], right: list[Update]) -> list[Update]:
    records = {(entry["node"], entry["operation_id"]): entry for entry in left}
    records.update({(entry["node"], entry["operation_id"]): entry for entry in right})
    return list(records.values())


def _encode_update(update: Update) -> Update:
    # Store application data in JSON. LangChain messages use their public wire format.
    if "messages" in update:
        messages = update["messages"]
        if not isinstance(messages, list) or not all(isinstance(m, BaseMessage) for m in messages):
            raise ValueError("Recoverable graph updates use a list of LangChain messages")
        update = {**update, "messages": messages_to_dict(messages)}
    return update


def _decode_update(update: Update) -> Update:
    if "messages" in update:
        return {**update, "messages": messages_from_dict(update["messages"])}
    return update


async def _finish_commit(awaitable: Awaitable[Any]) -> Any:
    task = asyncio.ensure_future(awaitable)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # SQLite may already be executing COMMIT on its worker thread.
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled():
            task.exception()
        raise


class IncrementalRepairer:
    def __init__(self, coordinator: CommitCoordinator, policy: RecoveryPolicy) -> None:
        if not isinstance(coordinator._store, SQLiteStore):
            raise TypeError("RecoveryPolicy requires a SQLiteStore")
        self.coordinator = coordinator
        self.store = coordinator._store
        self.policy = policy

    async def run(
        self,
        node: str,
        state: Update,
        execute: Callable[[], Awaitable[Update | None]],
        result_key: str,
    ) -> Update:
        policy = self.policy
        intent = policy.identify(state)
        if not isinstance(intent.operation_id, str) or not intent.operation_id.strip():
            raise ValueError("A recoverable node needs a stable nonempty operation ID")
        intent = Intent(intent.operation_id, copy_value(intent.goal))
        key = OperationKey(node, intent.operation_id, sha256(_json(intent.goal).encode()).hexdigest())
        cached = await self.store.receipt(key)
        if cached is not None:
            return _decode_update(cached)

        initial: CommitResult | None = None
        started: float | None = None
        attempts = 0
        fallback = False
        input_tokens = output_tokens = cached_tokens = 0

        def report(result: CommitResult, failure: str | None = None) -> Update:
            record = {"node": node, "operation_id": key.id, **asdict(result)}
            if initial is not None:
                record["initial_attempt"] = asdict(initial)
            record["recovery"] = {
                "attempts": attempts, "fallback": fallback, "failure": failure,
                "input_tokens": input_tokens, "output_tokens": output_tokens,
                "cached_tokens": cached_tokens,
                "duration_ms": (perf_counter() - started) * 1000 if started is not None else 0,
            }
            return {result_key: [record]}

        async def evaluate(
            attempt: Attempt, run: Callable[[], Awaitable[Update | None]]
        ) -> Update:
            tracker_token = _active_tracker.set(attempt.tracker)
            attempt_token = _attempt.set(attempt)
            try:
                output = await run()
                output = {} if output is None else output
                if not isinstance(output, dict) or result_key in output:
                    raise ValueError(f"Recoverable node must return a dict and reserve {result_key!r}")
                return output
            except BaseException:
                attempt.tracker._closed = True
                raise
            finally:
                _attempt.reset(attempt_token)
                _active_tracker.reset(tracker_token)

        async def commit(
            attempt: Attempt, update: Update, lease: str | None = None
        ) -> tuple[CommitResult | None, Update | None]:
            coordinator = self.coordinator
            tracker = attempt.tracker
            validated: tuple[Snapshot, Snapshot | None, CommitResult] | None = None
            tracker._seal(coordinator._owner)
            commit_started = perf_counter()
            validation_changed = False

            def transform(before: Snapshot) -> tuple[Snapshot | None, CommitResult]:
                nonlocal validation_changed
                if validated is None:
                    return coordinator._apply(tracker, before)
                approved, candidate, result = validated
                keyset_changed = approved.keyset_version != before.keyset_version
                if approved.versions == before.versions and not keyset_changed:
                    return candidate, result
                validation_changed = True
                changes = tuple(
                    FieldChange(
                        field, approved.versions.get(field), before.versions.get(field),
                        approved.state.get(field), before.state.get(field),
                    )
                    for field in sorted(approved.versions.keys() | before.versions.keys())
                    if approved.versions.get(field) != before.versions.get(field)
                )
                return None, CommitResult("conflict", conflict=Conflict(
                    "version", "Validation snapshot changed before commit", changes, {}, keyset_changed,
                ))

            def publish(before: Snapshot, after: Snapshot, result: CommitResult) -> Publication:
                effects = tuple(build(deepcopy(before), deepcopy(after)) for build in attempt.effects.values())
                records = tuple(effect for effect in effects if isinstance(effect, RecordWrite))
                deliveries = tuple(effect for effect in effects if isinstance(effect, PendingDelivery))
                if len(effects) != len(records) + len(deliveries):
                    raise TypeError("A staged tool must produce a supported effect")
                measured = replace(result, duration_ms=(perf_counter() - commit_started) * 1000)
                graph_update = update if policy.project is None else policy.project(update, deepcopy(after))
                if result_key in graph_update:
                    raise ValueError(f"Graph projections must reserve {result_key!r}")
                data = {**graph_update, **report(measured)}
                record = data[result_key][0]
                record["delivery"] = "pending" if deliveries else "complete"
                record["effect_ids"] = [_effect_id(key, index) for index in range(len(deliveries))]
                return Publication(_encode_update(data), records, deliveries)

            async def persist(last_validation_try: bool) -> tuple[CommitResult | None, Update | None]:
                outcome = await self.store.commit_operation(key, transform, publish, lease)
                # Count the settled attempt after SQLite commits, even if its caller was cancelled.
                # An internal validation retry does not count as another business attempt.
                if not validation_changed or last_validation_try:
                    coordinator._record_result(outcome[0])
                return outcome

            for validation_try in range(2):
                if policy.validate is not None:
                    approved = await coordinator.snapshot()
                    candidate, preview = coordinator._apply(tracker, approved)
                    if preview.ok:
                        reason = await policy.validate(deepcopy(candidate or approved))
                        if reason:
                            rejected = (candidate or approved).state
                            preview = CommitResult("conflict", conflict=Conflict(
                                "constraint", reason, (),
                                {field: rejected[field] for field in preview.versions},
                            ))
                    if not preview.ok:
                        coordinator._record_result(preview)
                        return preview, None
                    validated = (approved, candidate, preview)
                validation_changed = False
                outcome = await _finish_commit(persist(last_validation_try=validation_try == 1))
                if not validation_changed:
                    return outcome
            return outcome

        original = Attempt(await self.coordinator.begin(), intent)
        result, published = await commit(original, await evaluate(original, execute))
        if published is not None:
            return _decode_update(published)
        assert result is not None and result.conflict is not None
        initial = result
        started = perf_counter()
        failure = None
        relevant = set(original.tracker.read_set) | original.tracker.write_set.keys()

        for attempts in range(1, 3):
            tracker = await self.coordinator.begin()
            attempt = Attempt(tracker, intent)
            conflict = result.conflict
            assert conflict is not None
            relevant.update(change.key for change in conflict.changes)
            relevant.update(conflict.proposed.keys())
            current = {field: tracker[field] for field in sorted(relevant) if field in tracker}

            def still_current(versions: dict[str, int | None]) -> bool:
                for field in versions:
                    tracker.get(field)  # Track absent keys as well.
                observed = tracker.read_set
                return all(observed[field] == version for field, version in versions.items())

            tool_results = {}
            for name, read in original.reads.items():
                if read.versions is not None and still_current(read.versions):
                    tool_results[name] = deepcopy(read.value)
            verified_calls = {
                call_id for call_id, versions in original._read_versions.items()
                if versions is not None and still_current(versions)
            }
            messages = _verified_prefix(original.messages, verified_calls)
            request = RepairRequest(
                deepcopy(intent.goal), deepcopy(messages), deepcopy(original.proposal),
                deepcopy(conflict), current, tool_results, attempts, failure,
            )
            try:
                async with asyncio.timeout(policy.repair_timeout):
                    answer = await policy.repair(request)
                    input_tokens += answer.input_tokens
                    output_tokens += answer.output_tokens
                    cached_tokens += answer.cached_tokens
                    if answer.failure is not None:
                        if not answer.retryable:
                            attempt.tracker._closed = True
                            return report(result, answer.failure)
                        raise ProposalRejected(answer.failure)
                    if answer.plan is None:
                        return report(result, "no_valid_plan")
                    update = await evaluate(attempt, lambda: policy.apply(attempt, answer.plan))
            except (TimeoutError, ProposalRejected) as exc:
                attempt.tracker._closed = True
                failure = str(exc) or "repair_timeout"
                continue
            result, published = await commit(attempt, update)
            if published is not None:
                return _decode_update(published)
            assert result is not None
            failure = None

        if result.conflict is not None and result.conflict.kind == "version":
            fallback = True
            try:
                async with self.store.exclusive(policy.lease_seconds) as token:
                    async with asyncio.timeout(policy.lease_seconds):
                        existing = await self.store.receipt(key)
                        if existing is not None:
                            return _decode_update(existing)
                        attempt = Attempt(await self.coordinator.begin(), intent)
                        result, published = await commit(attempt, await evaluate(attempt, execute), token)
                        if published is not None:
                            return _decode_update(published)
                        assert result is not None
            except (LeaseUnavailable, TimeoutError):
                existing = await self.store.receipt(key)
                if existing is not None:
                    return _decode_update(existing)
                failure = "serial_fallback_timeout"
            except ProposalRejected as exc:
                failure = str(exc) or "serial_fallback_rejected"
        return report(result, failure or "conflict_unresolved")
