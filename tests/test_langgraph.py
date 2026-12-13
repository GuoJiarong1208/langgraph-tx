import asyncio

import pytest

from agentos import CommitCoordinator, MemoryStore, concurrent_node, current_tracker
from agentos.demo import run_budget_demo, run_incremental_demo


@pytest.mark.asyncio
async def test_graph_fan_out_commits_one_budget_proposal_and_joins():
    output = await asyncio.wait_for(run_budget_demo(), timeout=5)

    assert output["balance"] in (30, 40)
    assert output["version"] == 1
    assert {entry["node"] for entry in output["commits"]} == {"flights", "hotel"}
    assert sorted(entry["status"] for entry in output["commits"]) == ["committed", "conflict"]
    failed = next(entry for entry in output["commits"] if entry["status"] == "conflict")
    assert failed["conflict"]["changes"][0]["key"] == "budget"


@pytest.mark.asyncio
async def test_conflict_handler_can_retry_with_a_fresh_tracker():
    coordinator = CommitCoordinator(MemoryStore({"budget": 100}))

    async def repair(conflict, committing, graph_update, tool_results):
        assert conflict.proposed == {"budget": 30}
        assert tool_results == {"quote-call": {"price": 70}}
        with pytest.raises(RuntimeError, match="No tracker is active"):
            current_tracker()
        tracker = await committing.begin()
        tracker.add("budget", -30)
        graph_update["plan"] = 30
        return await committing.commit(tracker)

    @concurrent_node(coordinator, on_conflict=repair)
    async def node(state):
        original = current_tracker()
        original.add("budget", -70)
        quote = {"price": 70}
        original.remember_tool_result("quote-call", quote)
        quote["price"] = 110
        other = await coordinator.begin()
        other.add("budget", -50)
        await coordinator.commit(other)
        return {"plan": 70}

    output = await asyncio.wait_for(node({}), timeout=5)

    assert output["commits"][0]["status"] == "committed"
    assert output["commits"][0]["initial_attempt"]["status"] == "conflict"
    assert "tool_results" not in output["commits"][0]
    assert output["plan"] == 30
    assert (await coordinator.snapshot()).state == {"budget": 20}


@pytest.mark.asyncio
async def test_node_exception_abandons_writes_and_clears_context():
    coordinator = CommitCoordinator(MemoryStore({"budget": 100}))

    @concurrent_node(coordinator)
    async def node(state):
        current_tracker().add("budget", -50)
        raise RuntimeError("node failed")

    with pytest.raises(RuntimeError, match="node failed"):
        await node({})
    with pytest.raises(RuntimeError, match="No tracker is active"):
        current_tracker()
    assert (await coordinator.snapshot()).state == {"budget": 100}


@pytest.mark.asyncio
async def test_incremental_demo_repairs_hotel_without_replaying_quote():
    output = await asyncio.wait_for(run_incremental_demo(), timeout=5)

    assert output["balance"] == 0
    assert output["version"] == 2
    assert output["repair_calls"] == 1
    assert output["context_reused"] is True
    assert output["violations"] == 0
    assert output["reservations"] == [70, 30]
    hotel = next(item for item in output["commits"] if item["node"] == "hotel")
    assert hotel["status"] == "committed"
    assert hotel["initial_attempt"]["conflict"]["kind"] == "constraint"
    assert hotel["initial_attempt"]["conflict"]["proposed"] == {"budget": -30}
    assert hotel["recovery"]["attempts"] == 1
    assert hotel["recovery"]["fallback"] is False
