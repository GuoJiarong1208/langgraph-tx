from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import time
from typing import Any, Protocol
from uuid import uuid4
from weakref import WeakValueDictionary

import aiosqlite

from .models import CommitResult, Snapshot, State

Update = Callable[[Snapshot], tuple[Snapshot | None, CommitResult]]
_LEASE_INITIAL_BACKOFF = 0.002
_LEASE_MAX_BACKOFF = 0.025
_lease_released: WeakValueDictionary[tuple[asyncio.AbstractEventLoop, Path, str], asyncio.Event] = (
    WeakValueDictionary()
)


@dataclass(frozen=True)
class OperationKey:
    node: str
    id: str
    fingerprint: str


@dataclass(frozen=True)
class RecordWrite:
    collection: str
    key: str
    value: Any


@dataclass(frozen=True)
class PendingDelivery:
    kind: str
    target: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class Publication:
    update: dict[str, Any]
    records: tuple[RecordWrite, ...] = ()
    deliveries: tuple[PendingDelivery, ...] = ()


class LeaseUnavailable(TimeoutError):
    """The requested scope lease is busy or has expired."""


Publisher = Callable[[Snapshot, Snapshot, CommitResult], Publication]


class StateStore(Protocol):
    async def snapshot(self) -> Snapshot: ...

    async def update(self, transform: Update) -> CommitResult: ...


class MemoryStore:
    """One shared state scope within an asyncio event loop."""

    def __init__(self, initial_state: State) -> None:
        self._snapshot = Snapshot.initial(initial_state)
        self._lock = asyncio.Lock()

    async def snapshot(self) -> Snapshot:
        return deepcopy(self._snapshot)

    async def update(self, transform: Update) -> CommitResult:
        async with self._lock:
            updated, result = transform(self._snapshot)
            if updated is not None:
                self._snapshot = updated
            return result


def _encode(snapshot: Snapshot) -> str:
    return json.dumps(
        {
            "state": snapshot.state,
            "versions": snapshot.versions,
            "keyset_version": snapshot.keyset_version,
        },
        allow_nan=False,
    )


def _json(value: Any) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _effect_id(key: OperationKey, index: int) -> str:
    return _json([key.node, key.id, index])


async def _row(db: aiosqlite.Connection, sql: str, args: tuple[Any, ...]) -> Any:
    async with db.execute(sql, args) as cursor:
        return await cursor.fetchone()


_RECOVERY_SCHEMA = """
CREATE TABLE IF NOT EXISTS agentos_receipts (
    scope TEXT NOT NULL, node TEXT NOT NULL, operation_id TEXT NOT NULL,
    fingerprint TEXT NOT NULL, graph_update TEXT NOT NULL,
    PRIMARY KEY (scope, node, operation_id)
);
CREATE TABLE IF NOT EXISTS agentos_records (
    scope TEXT NOT NULL, collection TEXT NOT NULL, record_key TEXT NOT NULL,
    payload TEXT NOT NULL, PRIMARY KEY (scope, collection, record_key)
);
CREATE TABLE IF NOT EXISTS agentos_leases (
    scope TEXT PRIMARY KEY, token TEXT NOT NULL, expires REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS agentos_outbox (
    sequence INTEGER PRIMARY KEY, scope TEXT NOT NULL, effect_id TEXT NOT NULL,
    kind TEXT NOT NULL, target TEXT NOT NULL, payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending', available REAL NOT NULL,
    created REAL NOT NULL, claim TEXT, expires REAL, attempts INTEGER NOT NULL DEFAULT 0,
    detail TEXT, UNIQUE (scope, effect_id)
);
CREATE INDEX IF NOT EXISTS agentos_outbox_work
    ON agentos_outbox (scope, kind, target, sequence);
"""


class SQLiteStore:
    """Persist one named scope with state and versions in the same WAL transaction."""

    def __init__(self, path: Path, scope: str, timeout: float) -> None:
        self._path = path
        self._scope = scope
        self._timeout = timeout

    @classmethod
    async def open(
        cls, path: str | Path, scope: str, initial_state: State, *, timeout: float = 5.0
    ) -> SQLiteStore:
        if str(path) == ":memory:" or not scope:
            raise ValueError("SQLiteStore requires a file path and a nonempty scope")
        store = cls(Path(path).resolve(), scope, timeout)
        initial = _encode(Snapshot.initial(initial_state))
        async with store._connect() as db:
            async with db.execute("PRAGMA journal_mode=WAL") as cursor:
                row = await cursor.fetchone()
            if row is None or row[0].lower() != "wal":
                raise RuntimeError("Could not enable WAL on the shared state database")
            await db.execute(
                "CREATE TABLE IF NOT EXISTS agentos_state "
                "(scope TEXT PRIMARY KEY, payload TEXT NOT NULL)"
            )
            await db.executescript(_RECOVERY_SCHEMA)
            await db.execute(
                "INSERT OR IGNORE INTO agentos_state (scope, payload) VALUES (?, ?)",
                (scope, initial),
            )
        return store

    def _connect(self) -> aiosqlite.Connection:
        return aiosqlite.connect(self._path, timeout=self._timeout, isolation_level=None)

    async def _read(self, db: aiosqlite.Connection) -> Snapshot:
        async with db.execute(
            "SELECT payload FROM agentos_state WHERE scope = ?", (self._scope,)
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            raise RuntimeError("Shared state scope is missing")
        return Snapshot(**json.loads(row[0]))

    async def snapshot(self) -> Snapshot:
        async with self._connect() as db:
            return await self._read(db)

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        async with self._connect() as db:
            await db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                await db.commit()
            except BaseException:
                await db.rollback()
                raise

    async def _lease(self, db: aiosqlite.Connection) -> tuple[str, float] | None:
        row = await _row(
            db, "SELECT token, expires FROM agentos_leases WHERE scope = ? AND expires > ?",
            (self._scope, time()),
        )
        return (row[0], row[1]) if row else None

    async def _wait_for_lease(self, deadline: float) -> None:
        loop = asyncio.get_running_loop()
        key = (loop, self._path, self._scope)
        released = _lease_released.setdefault(key, asyncio.Event())
        delay = _LEASE_INITIAL_BACKOFF
        # A WAL read can observe the lease without reserving SQLite's writer slot.
        # Recheck after subscribing in case the lease changed before registration.
        async with self._connect() as db:
            while (active := await self._lease(db)) is not None:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise LeaseUnavailable("Timed out waiting for the scope lease")
                until_expiry = max(0.0, active[1] - time())
                try:
                    async with asyncio.timeout(min(delay, remaining, until_expiry)):
                        await released.wait()
                    return
                except TimeoutError:
                    delay = min(delay * 2, _LEASE_MAX_BACKOFF)

    @asynccontextmanager
    async def _write(
        self, lease: str | None = None, *, wait_seconds: float | None = None
    ) -> AsyncIterator[aiosqlite.Connection]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + (self._timeout + 15 if wait_seconds is None else wait_seconds)
        while True:
            async with self.transaction() as db:
                active = await self._lease(db)
                token = active[0] if active is not None else None
                if token == lease:
                    if lease is None and loop.time() >= deadline:
                        raise LeaseUnavailable("Timed out waiting for the scope lease")
                    yield db
                    return
                if lease is not None:
                    raise LeaseUnavailable("The scope lease expired or changed")
            await self._wait_for_lease(deadline)

    @asynccontextmanager
    async def exclusive(self, seconds: float = 15) -> AsyncIterator[str]:
        if not isfinite(seconds) or seconds <= 0:
            raise ValueError("The lease duration must be positive and finite")
        token = uuid4().hex
        claimed = False
        try:
            async with self._write(wait_seconds=seconds) as db:
                claimed = True
                await db.execute(
                    "INSERT OR REPLACE INTO agentos_leases VALUES (?, ?, ?)",
                    (self._scope, token, time() + seconds),
                )
            yield token
        finally:
            if claimed:
                async with self.transaction() as db:
                    await db.execute(
                        "DELETE FROM agentos_leases WHERE scope = ? AND token = ?",
                        (self._scope, token),
                    )
                key = (asyncio.get_running_loop(), self._path, self._scope)
                released = _lease_released.pop(key, None)
                if released is not None:
                    released.set()

    async def _save(self, db: aiosqlite.Connection, updated: Snapshot | None) -> None:
        if updated is not None:
            await db.execute(
                "UPDATE agentos_state SET payload = ? WHERE scope = ?",
                (_encode(updated), self._scope),
            )

    async def update(self, transform: Update) -> CommitResult:
        async with self._write() as db:
            updated, result = transform(await self._read(db))
            await self._save(db, updated)
            return result

    async def _receipt(
        self, db: aiosqlite.Connection, key: OperationKey
    ) -> dict[str, Any] | None:
        row = await _row(
            db, "SELECT fingerprint, graph_update FROM agentos_receipts "
            "WHERE scope = ? AND node = ? AND operation_id = ?",
            (self._scope, key.node, key.id),
        )
        if row is None:
            return None
        if row[0] != key.fingerprint:
            raise ValueError("Operation ID already belongs to a different business intent")
        return json.loads(row[1])

    async def receipt(self, key: OperationKey) -> dict[str, Any] | None:
        async with self._connect() as db:
            return await self._receipt(db, key)

    async def commit_operation(
        self, key: OperationKey, transform: Update, publish: Publisher, lease: str | None
    ) -> tuple[CommitResult | None, dict[str, Any] | None]:
        async with self._write(lease) as db:
            existing = await self._receipt(db, key)
            if existing is not None:
                return None, existing
            before = await self._read(db)
            updated, result = transform(before)
            if not result.ok:
                return result, None
            publication = publish(before, updated or before, result)
            await self._save(db, updated)
            for record in publication.records:
                await db.execute(
                    "INSERT INTO agentos_records VALUES (?, ?, ?, ?)",
                    (self._scope, record.collection, record.key, _json(record.value)),
                )
            for index, delivery in enumerate(publication.deliveries):
                effect_id = _effect_id(key, index)
                now = time()
                await db.execute(
                    "INSERT INTO agentos_outbox "
                    "(scope, effect_id, kind, target, payload, available, created) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (self._scope, effect_id, delivery.kind, delivery.target,
                     _json(delivery.payload), now, now),
                )
            receipt = _json(publication.update)
            await db.execute(
                "INSERT INTO agentos_receipts VALUES (?, ?, ?, ?, ?)",
                (self._scope, key.node, key.id, key.fingerprint, receipt),
            )
            if lease is not None:
                active = await self._lease(db)
                if active is None or active[0] != lease:
                    raise LeaseUnavailable("The scope lease expired before commit")
            return result, json.loads(receipt)

    async def record(self, collection: str, key: str) -> Any:
        async with self._connect() as db:
            row = await _row(
                db, "SELECT payload FROM agentos_records "
                "WHERE scope = ? AND collection = ? AND record_key = ?",
                (self._scope, collection, key),
            )
        return json.loads(row[0]) if row else None
