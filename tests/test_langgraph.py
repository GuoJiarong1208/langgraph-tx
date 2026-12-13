import asyncio
import json

import pytest

from agentos import CommitCoordinator, MemoryStore, RepairAnswer, concurrent_node, current_tracker
from agentos.demo import run_budget_demo, run_incremental_demo, run_retail_demo
from benchmarks import model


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


@pytest.mark.asyncio
async def test_retail_demo_explains_one_real_window_across_all_methods(monkeypatch):
    def request(messages, max_tokens, timeout):
        prompt = messages[0]["content"]
        quantity = int(prompt.split("Fulfill order quantity ", 1)[1].split(".", 1)[0])
        current = json.loads(prompt.split("Current inventory is ", 1)[1].split(". Return one JSON", 1)[0])
        primary = min(current["primary"], quantity)
        return RepairAnswer({"primary": primary, "backup": quantity - primary}), True

    monkeypatch.setattr(model, "live_model", request)
    output = await asyncio.wait_for(run_retail_demo(), timeout=15)
    rows = {row["method"]: row for row in output["methods"]}

    assert output["sample"]["initial_stock"] == {"primary": 4, "backup": 1}
    assert rows["langgraph_last_value"]["error_type"] == "InvalidUpdateError"
    assert rows["langgraph_last_value"]["violations"] is None

    assert rows["langgraph_reducer"]["status"] == "rejected"
    assert rows["langgraph_reducer"]["final_stock"] == {"primary": 4, "backup": 1}
    assert rows["langgraph_reducer"]["fulfilled"] == 0
    assert rows["langgraph_reducer"]["violations"] == 0
    assert rows["langgraph_reducer"]["constraint_rejections"] == 1

    assert rows["merge_only"]["final_stock"] in (
        {"primary": 3, "backup": 1}, {"primary": 0, "backup": 1},
    )
    assert rows["merge_only"]["fulfilled"] == 1
    assert rows["merge_only"]["violations"] == 0

    for method in ("two_pl", "full_rerun", "local_repair"):
        assert rows[method]["final_stock"] == {"primary": 0, "backup": 0}
        assert rows[method]["fulfilled"] == 2
        assert rows[method]["violations"] == 0
    assert rows["full_rerun"]["queries"] == 3
    assert rows["local_repair"]["queries"] == 2
    assert rows["local_repair"]["hard_conflicts"] == 1
    assert all(row["model_calls"] >= 2 for row in rows.values())
