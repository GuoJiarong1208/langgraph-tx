import asyncio
import sqlite3
from contextlib import asynccontextmanager, closing

import pytest

from agentos import CommitCoordinator, SQLiteStore
from agentos.store import LeaseUnavailable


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
    assert coordinator.metrics().attempts == 0

    healthy = CommitCoordinator(store)
    retry = await healthy.begin()
    retry.set("budget", 50)
    assert (await healthy.commit(retry)).ok


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "acquire_lease, notify", [(True, True), (False, True), (False, False)],
)
async def test_lease_waiter_rechecks_without_reserving_writer_slot(
    tmp_path, monkeypatch, acquire_lease, notify,
):
    path = tmp_path / "lease.db"
    owner = await SQLiteStore.open(path, "shared", {"budget": 100})
    contender = await SQLiteStore.open(path, "shared", {})
    coordinator = CommitCoordinator(contender)
    read_probe = asyncio.Event()
    transactions = 0
    transaction = contender.transaction
    read_lease = contender._lease

    @asynccontextmanager
    async def count_transaction():
        nonlocal transactions
        transactions += 1
        async with transaction() as db:
            yield db

    async def observe(db):
        active = await read_lease(db)
        if active is not None and not db.in_transaction:
            read_probe.set()
        return active

    monkeypatch.setattr(contender, "transaction", count_transaction)
    monkeypatch.setattr(contender, "_lease", observe)
    if notify:
        # The contender must be woken by the release before its next poll.
        monkeypatch.setattr("agentos.store._LEASE_INITIAL_BACKOFF", 10)

    async def wait_for_access():
        if acquire_lease:
            async with contender.exclusive(5) as token:
                return token
        tracker = await coordinator.begin()
        tracker.add("budget", -10)
        return (await coordinator.commit(tracker)).ok

    async with asyncio.TaskGroup() as tasks:
        async with owner.exclusive(5) as original:
            waiting = tasks.create_task(wait_for_access())
            await asyncio.wait_for(read_probe.wait(), timeout=2)
            assert transactions == 1
            assert not waiting.done()
            if not notify:
                # Simulate a different process releasing the row with no local event.
                async with owner.transaction() as db:
                    await db.execute(
                        "DELETE FROM agentos_leases WHERE scope = ? AND token = ?",
                        ("shared", original),
                    )
                await asyncio.wait_for(waiting, timeout=2)
        result = await asyncio.wait_for(waiting, timeout=2)
    if acquire_lease:
        assert isinstance(result, str) and result != original
        assert transactions == 3  # First probe, acquisition, and release.
    else:
        assert result is True
        assert transactions == 2  # First probe and commit.
        assert (await owner.snapshot()).state == {"budget": 90}


@pytest.mark.asyncio
async def test_waiting_for_a_lease_obeys_acquisition_budget(tmp_path):
    path = tmp_path / "timeout.db"
    owner = await SQLiteStore.open(path, "shared", {})
    contender = await SQLiteStore.open(path, "shared", {})
    async with owner.exclusive(5) as original:
        with pytest.raises(LeaseUnavailable, match="Timed out"):
            async with contender.exclusive(0.03):
                pytest.fail("The owner still holds the lease")
        async with owner._write(original):
            pass
