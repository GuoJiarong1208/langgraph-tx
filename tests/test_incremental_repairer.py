import asyncio
from operator import add
from typing import Annotated, TypedDict

import pytest

from agentos import (
    CommitCoordinator,
    DictPathMerger,
    IncrementalRepairer,
    Intent,
    MergeRequest,
    PythonASTMerger,
    QuotaMerger,
    RecoveryPolicy,
    RepairAnswer,
    SetValue,
    Snapshot,
    SQLiteStore,
    concurrent_node,
    current_attempt,
)


class GraphState(TypedDict, total=False):
    operation_id: str
    commits: Annotated[list[dict], add]


def identify(state):
    return Intent(state["operation_id"], 1)


def graph_for(node):
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(GraphState)
    graph.add_node("work", node)
    graph.add_edge(START, "work")
    graph.add_edge("work", END)
    return graph.compile()


def merge_request(writes, base, current, proposed):
    return MergeRequest(
        Snapshot.initial(base),
        Snapshot.initial(current),
        {},
        writes,
        proposed,
        (),
    )


@pytest.mark.parametrize(
    "merger, case",
    [
        (QuotaMerger(), merge_request({}, {"n": 1}, {"n": 1}, {})),
        (
            DictPathMerger(),
            merge_request(
                {"missing": SetValue({})}, {}, {}, {"missing": {}},
            ),
        ),
        (
            DictPathMerger(),
            merge_request(
                {"doc": SetValue({"x": 1})}, {"doc": []}, {"doc": {}}, {"doc": {"x": 1}},
            ),
        ),
        (
            PythonASTMerger(),
            merge_request(
                {"source": SetValue("x = 1")}, {"source": None}, {"source": "x = 1"},
                {"source": "x = 1"},
            ),
        ),
    ],
)
def test_builtin_mergers_reject_empty_missing_or_wrongly_typed_inputs(merger, case):
    assert merger(case) is None


@pytest.mark.parametrize("answer, failure", [
    (RepairAnswer(None), "no_valid_plan"),
    (RepairAnswer(None, failure="business rejected", retryable=False), "business rejected"),
])
@pytest.mark.asyncio
async def test_terminal_repair_answer_does_not_rerun_or_take_fallback(tmp_path, answer, failure):
    store = await SQLiteStore.open(tmp_path / "terminal.db", "terminal", {"stock": 5})
    coordinator = CommitCoordinator(store)
    executions = repairs = 0

    async def repair(request):
        nonlocal repairs
        repairs += 1
        return answer

    async def apply(attempt, plan):
        pytest.fail("A terminal answer has no plan to apply")

    @concurrent_node(coordinator, recovery=RecoveryPolicy(identify, repair, apply))
    async def reserve(state):
        nonlocal executions
        executions += 1
        current_attempt().tracker.add("stock", -1)
        other = await coordinator.begin()
        other.add("stock", -1)
        assert (await coordinator.commit(other)).ok

    output = await graph_for(reserve).ainvoke({"operation_id": "terminal"})
    recovery = output["commits"][0]["recovery"]
    assert output["commits"][0]["status"] == "conflict"
    assert recovery == {
        "attempts": 1, "fallback": False, "failure": failure,
        "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0,
        "duration_ms": recovery["duration_ms"],
    }
    assert (executions, repairs) == (1, 1)
    assert (await store.snapshot()).state == {"stock": 4}


@pytest.mark.parametrize("timeout", [False, True])
@pytest.mark.asyncio
async def test_two_failed_repairs_then_exactly_one_serial_fallback(tmp_path, timeout):
    store = await SQLiteStore.open(tmp_path / "bounded.db", "bounded", {"stock": 5})
    coordinator = CommitCoordinator(store)
    executions = repairs = 0

    async def repair(request):
        nonlocal repairs
        repairs += 1
        assert request.attempt == repairs
        if timeout:
            await asyncio.sleep(1)
        return RepairAnswer(None, failure=f"retry {repairs}")

    async def apply(attempt, plan):
        pytest.fail("A rejected repair answer must not be applied")

    @concurrent_node(
        coordinator,
        recovery=RecoveryPolicy(identify, repair, apply, repair_timeout=0.01 if timeout else 15),
    )
    async def reserve(state):
        nonlocal executions
        executions += 1
        current_attempt().tracker.add("stock", -1)
        if executions == 1:
            other = await coordinator.begin()
            other.add("stock", -1)
            assert (await coordinator.commit(other)).ok

    output = await graph_for(reserve).ainvoke({"operation_id": "bounded"})
    record = output["commits"][0]
    assert record["status"] == "committed"
    assert record["recovery"]["attempts"] == 2
    assert record["recovery"]["fallback"] is True
    assert record["recovery"]["failure"] is None
    assert (executions, repairs) == (2, 2)
    assert (await store.snapshot()).state == {"stock": 3}


@pytest.mark.asyncio
@pytest.mark.parametrize("operation_id", ["", "   ", 7])
async def test_repairer_rejects_unstable_operation_ids_before_execution(tmp_path, operation_id):
    store = await SQLiteStore.open(tmp_path / "identity.db", "identity", {})
    repairer = IncrementalRepairer(
        CommitCoordinator(store),
        RecoveryPolicy(lambda state: Intent(operation_id, {}), None, None),
    )

    async def execute():
        pytest.fail("Invalid operation IDs must fail before running the node")

    with pytest.raises(ValueError, match="stable nonempty operation ID"):
        await repairer.run("node", {}, execute, "commits")


@pytest.mark.parametrize("field, value", [
    ("repair_timeout", 0),
    ("repair_timeout", -1),
    ("repair_timeout", float("nan")),
    ("repair_timeout", float("inf")),
    ("lease_seconds", 0),
    ("lease_seconds", -1),
    ("lease_seconds", float("nan")),
    ("lease_seconds", float("inf")),
    ("lease_seconds", 16),
])
def test_recovery_policy_rejects_unbounded_or_invalid_budgets(field, value):
    with pytest.raises(ValueError, match="Recovery timeouts"):
        RecoveryPolicy(identify, None, None, **{field: value})
