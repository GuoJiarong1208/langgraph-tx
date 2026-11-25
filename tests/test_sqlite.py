import asyncio
import sqlite3
from contextlib import closing

import pytest

from agentos import CommitCoordinator, SQLiteStore


@pytest.mark.asyncio
async def test_sqlite_serializes_two_connections_and_persists_versions(tmp_path):
    path = tmp_path / "agents.sqlite3"
    first = CommitCoordinator(await SQLiteStore.open(path, "shared", {"budget": 100}))
    second = CommitCoordinator(await SQLiteStore.open(path, "shared", {"budget": 900}))
    separate = await SQLiteStore.open(path, "separate", {"budget": 500})
    one, two = await asyncio.gather(first.begin(), second.begin())
    assert one["budget"] == two["budget"] == 100
    one.add("budget", -70)
    two.add("budget", -60)

    results = await asyncio.gather(first.commit(one), second.commit(two))

    assert sorted(result.status for result in results) == ["committed", "conflict"]
    reopened = await SQLiteStore.open(path, "shared", {})
    snapshot = await reopened.snapshot()
    assert snapshot.state["budget"] in (30, 40)
    assert snapshot.versions == {"budget": 1}
    assert (await separate.snapshot()).state == {"budget": 500}
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)


@pytest.mark.asyncio
async def test_sqlite_failed_constraint_callback_releases_transaction(tmp_path):
    def broken_constraint(state):
        raise RuntimeError("unexpected failure")

    store = await SQLiteStore.open(tmp_path / "agents.sqlite3", "run", {"budget": 100})
    coordinator = CommitCoordinator(store, constraints=[broken_constraint])
    tracker = await coordinator.begin()
    tracker.set("budget", 10)
    with pytest.raises(RuntimeError, match="unexpected failure"):
        await coordinator.commit(tracker)
    assert (await store.snapshot()).state == {"budget": 100}
    assert (await store.snapshot()).versions == {"budget": 0}

    healthy = CommitCoordinator(store)
    retry = await healthy.begin()
    retry.set("budget", 50)
    assert (await healthy.commit(retry)).ok
