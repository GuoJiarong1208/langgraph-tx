from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Protocol

import aiosqlite

from .models import CommitResult, Snapshot, State

Update = Callable[[Snapshot], tuple[Snapshot | None, CommitResult]]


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

    async def update(self, transform: Update) -> CommitResult:
        async with self._connect() as db:
            # The write reservation precedes the read so other connections cannot
            # validate and publish against the same old versions.
            await db.execute("BEGIN IMMEDIATE")
            updated, result = transform(await self._read(db))
            if updated is not None:
                await db.execute(
                    "UPDATE agentos_state SET payload = ? WHERE scope = ?",
                    (_encode(updated), self._scope),
                )
                await db.commit()
            else:
                await db.rollback()
            return result
