import asyncio

import pytest

from agentos import AddValue, CommitCoordinator, CommitMetrics, MemoryStore


@pytest.mark.asyncio
async def test_disjoint_writes_commit_from_the_same_snapshot():
    coordinator = CommitCoordinator(MemoryStore({"a": 1, "b": 2}))
    first, second = await asyncio.gather(coordinator.begin(), coordinator.begin())
    first.set("a", first["a"] + 1)
    second.set("b", second["b"] + 1)

    results = await asyncio.gather(coordinator.commit(first), coordinator.commit(second))

    assert [result.status for result in results] == ["committed", "committed"]
    snapshot = await coordinator.snapshot()
    assert snapshot.state == {"a": 2, "b": 3}
    assert snapshot.versions == {"a": 1, "b": 1}


@pytest.mark.asyncio
async def test_blind_writes_to_the_same_field_still_conflict():
    coordinator = CommitCoordinator(MemoryStore({"value": 0}))
    first, second = await coordinator.begin(), await coordinator.begin()
    first.set("value", 1)
    second.set("value", 2)
    await coordinator.commit(first)
    result = await coordinator.commit(second)

    assert result.conflict.kind == "version"
    change, = result.conflict.changes
    assert (change.before, change.current) == (0, 1)
    assert (change.observed_version, change.current_version) == (0, 1)
    assert result.conflict.proposed == {"value": 2}
    assert result.conflict.stale_reads == ()
    assert coordinator.metrics() == CommitMetrics(committed=1, version_conflicts=1)
    assert (await coordinator.snapshot()).versions == {"value": 1}


@pytest.mark.asyncio
async def test_cross_field_stale_read_blocks_merge():
    def merger(request):
        pytest.fail("A stale dependency outside the write set must block the merger")

    coordinator = CommitCoordinator(MemoryStore({"price": 5, "cost": 0}), merger=merger)
    buying, pricing = await coordinator.begin(), await coordinator.begin()
    buying.set("cost", buying["price"] * 2)
    pricing.set("price", 7)
    await coordinator.commit(pricing)

    result = await coordinator.commit(buying)

    assert result.conflict.kind == "version"
    assert [change.key for change in result.conflict.changes] == ["price"]
    assert result.conflict.stale_reads == ("price",)
    assert (await coordinator.snapshot()).state == {"price": 7, "cost": 0}


@pytest.mark.asyncio
@pytest.mark.parametrize("observe_keys", [True, False])
async def test_field_creation_invalidates_absence_and_keyset_reads(observe_keys):
    coordinator = CommitCoordinator(MemoryStore({"status": "pending"}))
    reader, creator = await coordinator.begin(), await coordinator.begin()
    if observe_keys:
        assert set(reader) == {"status"}
    else:
        assert reader.get("budget") is None
        assert reader.read_set == {"budget": None}
    reader.set("status", "no budget")
    creator.set("budget", None)
    await coordinator.commit(creator)

    result = await coordinator.commit(reader)

    assert result.conflict.keyset_changed is observe_keys
    assert result.conflict.stale_reads == (() if observe_keys else ("budget",))
    change, = result.conflict.changes
    assert change.key == "budget"
    assert change.observed_version is None
    assert change.current_version == 1


@pytest.mark.asyncio
async def test_snapshot_and_staged_values_are_detached():
    source = {"config": {"items": [1]}}
    coordinator = CommitCoordinator(MemoryStore(source))
    source["config"]["items"].append(2)
    tracker = await coordinator.begin()
    config = tracker["config"]
    config["items"].append(3)
    assert tracker["config"] == {"items": [1]}
    tracker.set("config", config)
    config["items"].append(4)
    await coordinator.commit(tracker)
    snapshot = await coordinator.snapshot()
    snapshot.state["config"]["items"].append(5)

    assert (await coordinator.snapshot()).state == {"config": {"items": [1, 3]}}


def merge_budget(request):
    operation = request.writes["budget"]
    assert isinstance(operation, AddValue)
    assert request.base.state == {"budget": 100}
    return {"budget": request.current.state["budget"] + operation.delta}


@pytest.mark.asyncio
@pytest.mark.parametrize("second_delta, status, balance", [(-30, "merged", 30), (-70, "conflict", 60)])
async def test_merge_runs_constraints_against_current_state(second_delta, status, balance):
    def nonnegative(state):
        return "negative budget" if state["budget"] < 0 else None

    coordinator = CommitCoordinator(
        MemoryStore({"budget": 100}), constraints=[nonnegative], merger=merge_budget
    )
    first, second = await coordinator.begin(), await coordinator.begin()
    first.add("budget", -40)
    second.add("budget", second_delta)
    initial = coordinator.metrics()
    await coordinator.commit(first)

    result = await coordinator.commit(second)

    assert result.status == status
    snapshot = await coordinator.snapshot()
    assert snapshot.state["budget"] == balance
    if status == "conflict":
        assert result.conflict.kind == "constraint"
        assert result.conflict.proposed == {"budget": -10}
        assert snapshot.versions == {"budget": 1}
        assert coordinator.metrics() == CommitMetrics(committed=1, constraint_conflicts=1)
    else:
        assert snapshot.versions == {"budget": 2}
        assert coordinator.metrics() == CommitMetrics(committed=1, merged=1)
    assert initial.attempts == 0
    assert coordinator.metrics().attempts == 2


@pytest.mark.asyncio
async def test_fresh_constraint_violation_discards_entire_patch():
    def limit(state):
        return "limit exceeded" if state["count"] > 3 else None

    coordinator = CommitCoordinator(MemoryStore({"count": 0, "message": ""}), constraints=[limit])
    original = await coordinator.snapshot()
    tracker = await coordinator.begin()
    tracker.set("count", 4)
    tracker.set("message", "updated")

    result = await coordinator.commit(tracker)

    assert result.conflict.kind == "constraint"
    assert result.conflict.reason == "limit exceeded"
    assert await coordinator.snapshot() == original


@pytest.mark.asyncio
async def test_tracker_cannot_be_reused_or_committed_to_another_coordinator():
    store = MemoryStore({"count": 0})
    coordinator, other = CommitCoordinator(store), CommitCoordinator(store)
    tracker = await coordinator.begin()
    tracker.add("count", 1)
    with pytest.raises(ValueError, match="another coordinator"):
        await other.commit(tracker)
    await coordinator.commit(tracker)
    with pytest.raises(RuntimeError, match="already been submitted"):
        await coordinator.commit(tracker)
    assert (await coordinator.snapshot()).state == {"count": 1}


@pytest.mark.asyncio
async def test_read_only_commit_keeps_versions():
    coordinator = CommitCoordinator(MemoryStore({"value": 1}))
    tracker = await coordinator.begin()
    assert tracker["value"] == 1
    result = await coordinator.commit(tracker)
    assert result.ok and not result.versions
    assert (await coordinator.snapshot()).versions == {"value": 0}
