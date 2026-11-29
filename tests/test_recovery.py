import asyncio
import sqlite3
import sys
from operator import add
from typing import Annotated, TypedDict

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from agentos import (
    CommitCoordinator, CommitMetrics, DeliveryWorker, Intent, PythonASTMerger, QuotaMerger,
    ReadTool, RecordWrite,
    RecoveryPolicy, RepairAnswer, SQLiteStore, ToolStagingProxy, WriteTool, apply_json_changes,
    concurrent_node, current_attempt, file_export, merge_commit_records, merge_json,
    merge_python, nonnegative, python_validator,
)
from agentos.store import LeaseUnavailable


class GraphState(TypedDict, total=False):
    operation_id: str
    quantity: int
    commits: Annotated[list[dict], merge_commit_records]
    plans: Annotated[list[dict], add]


async def unavailable(request):
    return RepairAnswer(None)


def identify(state):
    return Intent(state["operation_id"], state.get("quantity"))


def graph_for(node):
    graph = StateGraph(GraphState)
    graph.add_node("work", node)
    graph.add_edge(START, "work")
    graph.add_edge("work", END)
    return graph.compile()


@pytest.mark.asyncio
async def test_graph_reuses_tool_context_and_publishes_only_accepted_order(tmp_path):
    store = await SQLiteStore.open(tmp_path / "orders.db", "orders", {"a": 5, "b": 4})
    coordinator = CommitCoordinator(store, constraints=[
        lambda state: "not enough inventory" if min(state.values()) < 0 else None,
    ])
    both_read = asyncio.Barrier(2)
    first_committed = asyncio.Event()
    queries = 0

    @tool
    async def catalog(sku: str) -> str:
        """Return the warehouses that can fulfill the SKU."""
        nonlocal queries
        queries += 1
        return "sku can ship from a or b"

    @tool
    async def create_order(order: str, a: int, b: int) -> str:
        """Register an order for the quantities assigned to each warehouse."""
        raise AssertionError("The original write tool must never run")

    def stage_order(args):
        def build(before, approved):
            actual = {key: before.state[key] - approved.state[key] for key in ("a", "b")}
            assert actual == {key: args[key] for key in actual}
            return RecordWrite("orders", args["order"], actual)
        return build

    tools = ToolNode([catalog, create_order], awrap_tool_call=ToolStagingProxy({
        "catalog": ReadTool(()), "create_order": WriteTool(stage_order),
    }))

    async def apply(attempt, allocation):
        assert sum(allocation.values()) == 4
        for key, quantity in allocation.items():
            if quantity:
                attempt.tracker.add(key, -quantity)
        order = attempt.intent.operation_id
        messages = await tools.ainvoke([{
            "name": "create_order", "args": {"order": order, **allocation},
            "id": "order", "type": "tool_call",
        }])
        assert '"staged"' in messages["messages"][0].content
        return {"plans": [allocation]}

    async def repair(request):
        assert request.current == {"a": 1}
        assert request.messages == (HumanMessage(content="Ship 4 units"),)
        assert request.original_proposal == {"a": 4, "b": 0}
        assert list(request.tool_results.values()) == ["sku can ship from a or b"]
        assert await store.record("orders", "B") is None
        return RepairAnswer({"a": 1, "b": 3}, input_tokens=9)

    @concurrent_node(coordinator, recovery=RecoveryPolicy(lambda state: Intent("A", 4), unavailable, apply))
    async def first(state):
        attempt = current_attempt()
        assert attempt.tracker["a"] == 5
        await both_read.wait()
        return await apply(attempt, {"a": 4, "b": 0})

    @concurrent_node(coordinator, recovery=RecoveryPolicy(lambda state: Intent("B", 4), repair, apply))
    async def second(state):
        attempt = current_attempt()
        assert attempt.tracker["a"] == 5
        await tools.ainvoke([{
            "name": "catalog", "args": {"sku": "widget"}, "id": "catalog", "type": "tool_call",
        }])
        attempt.remember([HumanMessage(content="Ship 4 units")], {"a": 4, "b": 0})
        await both_read.wait()
        await first_committed.wait()
        return await apply(attempt, {"a": 4, "b": 0})

    async def run_first(state):
        update = await first(state)
        first_committed.set()
        return update

    builder = StateGraph(GraphState)
    builder.add_node("first", run_first)
    builder.add_node("second", second)
    for name in ("first", "second"):
        builder.add_edge(START, name)
        builder.add_edge(name, END)
    graph = builder.compile()
    outcome = await asyncio.wait_for(graph.ainvoke({}), timeout=5)
    assert (await coordinator.snapshot()).state == {"a": 0, "b": 1}
    assert await store.record("orders", "A") == {"a": 4, "b": 0}
    assert await store.record("orders", "B") == {"a": 1, "b": 3}
    assert queries == 1
    second_result = next(result for result in outcome["commits"] if result["node"] == "second")
    assert second_result["initial_attempt"]["status"] == "conflict"
    assert second_result["recovery"]["input_tokens"] == 9
    expected_metrics = CommitMetrics(committed=2, version_conflicts=1)
    assert coordinator.metrics() == expected_metrics
    assert await graph.ainvoke({}) == outcome
    assert queries == 1
    assert coordinator.metrics() == expected_metrics


@pytest.mark.asyncio
async def test_multifield_quota_merge_stages_exact_order_without_repair_or_replay(tmp_path):
    store = await SQLiteStore.open(tmp_path / "quota.db", "quota", {"primary": 10, "backup": 8})
    coordinator = CommitCoordinator(
        store, merger=QuotaMerger(), constraints=[nonnegative("primary", "backup")],
    )
    calls = 0

    async def no_repair(*args):
        pytest.fail("Compatible fixed deductions must merge without repair or rerun")

    @concurrent_node(coordinator, recovery=RecoveryPolicy(identify, no_repair, no_repair))
    async def order(state):
        nonlocal calls
        calls += 1
        assert calls == 1
        attempt = current_attempt()
        assert (attempt.tracker["primary"], attempt.tracker["backup"]) == (10, 8)
        allocation = {"primary": 3, "backup": 2}
        for field, amount in allocation.items():
            attempt.tracker.add(field, -amount)

        def finalized(before, approved):
            actual = {field: before.state[field] - approved.state[field] for field in allocation}
            assert actual == allocation
            return RecordWrite("orders", attempt.intent.operation_id, actual)

        attempt.stage("order", finalized)
        competitor = await coordinator.begin()
        competitor.add("primary", -2)
        competitor.add("backup", -1)
        assert (await coordinator.commit(competitor)).ok
        return {"plans": [allocation]}

    graph = graph_for(order)
    state = {"operation_id": "split-order", "quantity": 5}
    result = await graph.ainvoke(state)
    assert result["commits"][0]["status"] == "merged"
    assert result["plans"] == [{"primary": 3, "backup": 2}]
    snapshot = await store.snapshot()
    assert snapshot.state == {"primary": 5, "backup": 5}
    assert snapshot.versions == {"primary": 2, "backup": 2}
    assert await store.record("orders", "split-order") == {"primary": 3, "backup": 2}
    assert await graph.ainvoke(state) == result
    assert calls == 1
    assert await store.snapshot() == snapshot


@pytest.mark.asyncio
async def test_replay_after_graph_failure_and_atomic_rollback(tmp_path):
    store = await SQLiteStore.open(tmp_path / "replay.db", "replay", {"stock": 5})
    coordinator = CommitCoordinator(store)
    visits = 0

    @concurrent_node(coordinator, recovery=RecoveryPolicy(identify, unavailable, unavailable))
    async def reserve(state):
        nonlocal visits
        visits += 1
        attempt = current_attempt()
        attempt.tracker.add("stock", -state["quantity"])
        attempt.stage("order", lambda before, after: RecordWrite("orders", "order", after.state))

    async def interrupt(state):
        result = await reserve(state)
        if visits == 1 and not getattr(interrupt, "failed", False):
            interrupt.failed = True
            raise RuntimeError("crashed after SQLite commit")
        return result

    builder = StateGraph(GraphState)
    builder.add_node("work", interrupt)
    builder.add_edge(START, "work")
    builder.add_edge("work", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "first"}}
    original = {"operation_id": "order-1", "quantity": 2}
    with pytest.raises(RuntimeError, match="after SQLite commit"):
        await graph.ainvoke(original, config)
    assert (await graph.ainvoke(None, config))["commits"][0]["status"] == "committed"
    assert visits == 1
    assert await store.record("orders", "order") == {"stock": 3}

    with pytest.raises(sqlite3.IntegrityError):
        await reserve({"operation_id": "order-2", "quantity": 1})
    assert (await store.snapshot()).state == {"stock": 3}
    assert (await store.snapshot()).versions == {"stock": 1}
    assert coordinator.metrics() == CommitMetrics(committed=1)
    with pytest.raises(ValueError, match="different business intent"):
        await reserve({"operation_id": "order-1", "quantity": 1})


@pytest.mark.asyncio
async def test_exhaustion_runs_once_under_a_fenced_lease(tmp_path):
    path = tmp_path / "lease.db"
    store = await SQLiteStore.open(path, "lease", {"stock": 20})
    coordinator = CommitCoordinator(store)
    external = CommitCoordinator(await SQLiteStore.open(path, "lease", {}))
    visits = 0

    async def interfere():
        tracker = await external.begin()
        tracker.add("stock", -1)
        assert (await external.commit(tracker)).ok

    async def apply(attempt, plan):
        attempt.tracker.add("stock", -plan)

    async def repair(request):
        await interfere()
        return RepairAnswer(2)

    @concurrent_node(coordinator, recovery=RecoveryPolicy(identify, repair, apply))
    async def reserve(state):
        nonlocal visits
        visits += 1
        attempt = current_attempt()
        attempt.tracker.add("stock", -state["quantity"])
        if visits == 1:
            await interfere()

    outcome = await graph_for(reserve).ainvoke({"operation_id": "one", "quantity": 2})
    assert visits == 2
    assert outcome["commits"][0]["recovery"]["attempts"] == 2
    assert outcome["commits"][0]["recovery"]["fallback"]
    assert (await store.snapshot()).state == {"stock": 15}

    async with store.exclusive(0.1) as token:
        tracker = await external.begin()
        tracker.add("stock", -1)
        waiting = asyncio.create_task(external.commit(tracker))
        await asyncio.sleep(0.02)
        assert not waiting.done()
        await asyncio.wait_for(waiting, timeout=2)
        with pytest.raises(LeaseUnavailable):
            async with store._write(token):
                pytest.fail("An expired token must stay fenced")


@pytest.mark.asyncio
async def test_cancellation_waits_for_commit_then_replay_recovers_receipt(tmp_path, monkeypatch):
    store = await SQLiteStore.open(tmp_path / "cancel.db", "cancel", {"stock": 4})
    coordinator = CommitCoordinator(store)
    saving = asyncio.Event()
    finish = asyncio.Event()
    real_save = store._save

    async def pause(db, snapshot):
        saving.set()
        await finish.wait()
        await real_save(db, snapshot)

    monkeypatch.setattr(store, "_save", pause)

    @concurrent_node(coordinator, recovery=RecoveryPolicy(identify, unavailable, unavailable))
    async def reserve(state):
        current_attempt().tracker.add("stock", -1)

    state = {"operation_id": "cancel-me", "quantity": 1}
    task = asyncio.create_task(reserve(state))
    await asyncio.wait_for(saving.wait(), timeout=2)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (await reserve(state))["commits"][0]["status"] == "committed"
    assert (await store.snapshot()).state == {"stock": 3}
    assert coordinator.metrics() == CommitMetrics(committed=1)


def test_three_way_merges_preserve_disjoint_edits_and_detect_overlap():
    base = {"a": {"x": 1, "y": 1}}
    live = apply_json_changes(base, [{"op": "set", "path": ["a", "x"], "value": 2}])
    proposal = apply_json_changes(base, [{"op": "remove", "path": ["a", "y"]}])
    assert merge_json(base, live, proposal) == {"a": {"x": 2}}
    assert merge_json(base, live, {"a": {"x": 3, "y": 1}}) is None
    assert merge_json({"x": 1}, {"x": 2}, {"x": True}) is None
    original = "def a():\n    return 1\n\ndef b():\n    return 1\n"
    left = original.replace("return 1", "return 2", 1)
    right = original.replace("def b():\n    return 1", "def b():\n    return 3")
    assert merge_python(original, left, right) == left.replace("def b():\n    return 1", "def b():\n    return 3")
    assert merge_python(original, left, original.replace("return 1", "return 3", 1)) is None
    assert merge_python("x = 1\n", "x = 1\n", "return\n") is None


@pytest.mark.asyncio
async def test_python_tests_bind_revision_and_publish_only_current_version(tmp_path):
    store = await SQLiteStore.open(tmp_path / "code.db", "code", {"module": "VALUE = 1\n"})
    coordinator = CommitCoordinator(store)
    validate = python_validator(
        {"module": "example.py"},
        command=(sys.executable, "-c", "import example; assert example.VALUE > 0"),
    )

    @concurrent_node(coordinator, recovery=RecoveryPolicy(identify, unavailable, unavailable, validate))
    async def change(state):
        attempt = current_attempt()
        attempt.tracker.set("module", f'VALUE = {state["quantity"]}\n')
        attempt.stage("file", file_export("module", "example.py"))

    async def run(revision):
        return await graph_for(change).ainvoke({
            "operation_id": f"code-{revision}", "quantity": revision
        })

    rejected = await run(-1)
    assert rejected["commits"][0]["conflict"]["kind"] == "constraint"
    worker = DeliveryWorker(store, export_root=tmp_path / "exports")
    assert await worker.deliveries() == []
    assert (await run(2))["commits"][0]["delivery"] == "pending"
    assert await worker.drain_once()
    first = await worker.resolve_file("module", "example.py")
    assert first is not None
    assert first.read_text() == "VALUE = 2\n"
    await run(3)
    assert await worker.resolve_file("module", "example.py") is None
    assert await worker.drain_once()
    latest = await worker.resolve_file("module", "example.py")
    assert latest is not None
    assert latest.read_text() == "VALUE = 3\n"
    assert first.read_text() == "VALUE = 2\n"
    latest.unlink()
    assert await worker.resolve_file("module", "example.py") == latest


@pytest.mark.asyncio
async def test_python_revalidates_a_changed_snapshot_before_publishing(tmp_path):
    store = await SQLiteStore.open(tmp_path / "validation.db", "validation", {"code": "X = 1", "dep": 1})
    coordinator = CommitCoordinator(store)
    validations = []

    async def validate(candidate):
        validations.append(candidate.state["dep"])
        if len(validations) == 1:
            other = await coordinator.begin()
            other.set("dep", 2)
            assert (await coordinator.commit(other)).ok

    async def must_not_repair(request):
        pytest.fail("Revalidation of an unrelated snapshot change needs no model call")

    @concurrent_node(coordinator, recovery=RecoveryPolicy(
        identify, must_not_repair, unavailable, validate,
    ))
    async def change(state):
        current_attempt().tracker.set("code", "X = 2")

    output = await graph_for(change).ainvoke({"operation_id": "code"})
    assert output["commits"][0]["status"] == "committed"
    assert validations == [1, 2]
    assert coordinator.metrics() == CommitMetrics(committed=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("compatible", [True, False])
@pytest.mark.parametrize("strategy", ["text", "ast"])
async def test_parallel_python_edits_publish_only_the_candidate_that_passed_tests(tmp_path, compatible, strategy):
    base = "def value():\n    return 1\n\ndef check():\n    return value() > 0\n"
    left = base.replace("return 1", "return 2")
    comparison = ">= 1" if compatible else "== 1"
    right = base.replace("> 0", comparison)
    store = await SQLiteStore.open(tmp_path / "parallel.db", "parallel", {"source": base})
    merge_calls = 0

    def merge(request):
        nonlocal merge_calls
        merge_calls += 1
        if strategy == "ast":
            patch = PythonASTMerger()(request)
            assert patch is not None
            return patch
        merged = merge_python(request.base.state["source"], request.current.state["source"],
                              request.proposed["source"])
        assert merged is not None
        return {"source": merged}

    coordinator = CommitCoordinator(store, merger=merge)
    validate = python_validator(
        {"source": "example.py"},
        command=(sys.executable, "-c", "import example; assert example.check()"),
    )
    both_started = asyncio.Barrier(2)
    left_committed = asyncio.Event()

    def branch(name, source):
        policy = RecoveryPolicy(lambda state: Intent(name, source), unavailable, unavailable, validate)

        async def edit(state):
            attempt = current_attempt()
            assert attempt.tracker["source"] == base
            attempt.tracker.set("source", source)
            attempt.stage("export", file_export("source", "example.py"))
            await both_started.wait()
            if name == "right":
                await left_committed.wait()

        edit.__name__ = name
        wrapped = concurrent_node(coordinator, recovery=policy)(edit)

        async def run(state):
            result = await wrapped(state)
            if name == "left":
                left_committed.set()
            return result

        return run

    graph = StateGraph(GraphState)
    for name, source in (("left", left), ("right", right)):
        graph.add_node(name, branch(name, source))
        graph.add_edge(START, name)
        graph.add_edge(name, END)
    outcome = await asyncio.wait_for(graph.compile().ainvoke({}), timeout=10)
    right_result = next(item for item in outcome["commits"] if item["node"] == "right")
    assert merge_calls == 1
    worker = DeliveryWorker(store, export_root=tmp_path / "exports")
    if compatible:
        assert right_result["status"] == "merged"
        assert coordinator.metrics() == CommitMetrics(committed=1, merged=1)
        expected = left.replace("> 0", comparison)
        assert len(await worker.deliveries()) == 2
    else:
        assert right_result["conflict"]["kind"] == "constraint"
        assert coordinator.metrics() == CommitMetrics(committed=1, constraint_conflicts=1)
        expected = left
        assert len(await worker.deliveries()) == 1
    while await worker.drain_once():
        pass
    published = await worker.resolve_file("source", "example.py")
    assert published is not None
    assert published.read_text() == expected
    assert (await store.snapshot()).state["source"] == expected


@pytest.mark.asyncio
async def test_repair_keeps_complete_current_tool_turns_and_discards_stale_evidence(tmp_path):
    store = await SQLiteStore.open(tmp_path / "evidence.db", "evidence", {"value": 1})
    coordinator = CommitCoordinator(store)
    goal = HumanMessage(content="Update the observed value")
    prefix = [goal]

    @tool
    async def read_policy() -> str:
        """Return the stable test policy."""
        return "increment by one"

    @tool
    async def read_value() -> int:
        """Read the value in this attempt's snapshot."""
        return current_attempt().tracker["value"]

    tools = ToolNode([read_policy, read_value], awrap_tool_call=ToolStagingProxy({
        "read_policy": ReadTool(()), "read_value": ReadTool(("value",)),
    }))

    async def turn(name):
        call = AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": name}])
        response = await tools.ainvoke({"messages": [call]})
        return [call, *response["messages"]]

    async def repair(request):
        assert list(request.messages) == prefix
        assert list(request.tool_results.values()) == ["increment by one"]
        assert request.current == {"value": 2}
        return RepairAnswer(3)

    async def apply(attempt, proposal):
        attempt.tracker.set("value", proposal)

    @concurrent_node(coordinator, recovery=RecoveryPolicy(identify, repair, apply))
    async def edit(state):
        attempt = current_attempt()
        prefix.extend(await turn("read_policy"))
        stale_turn = await turn("read_value")
        attempt.remember([*prefix, *stale_turn, AIMessage(content="value was 1")], 2)
        attempt.tracker.set("value", 2)
        other = await coordinator.begin()
        other.set("value", 2)
        assert (await coordinator.commit(other)).ok

    outcome = await graph_for(edit).ainvoke({"operation_id": "evidence"})
    assert outcome["commits"][0]["status"] == "committed"
    assert (await store.snapshot()).state == {"value": 3}


@pytest.mark.asyncio
async def test_json_merges_disjoint_paths_and_publishes_the_approved_value(tmp_path):
    store = await SQLiteStore.open(tmp_path / "json.db", "json", {"doc": {"x": 1, "y": 1}})

    def merge(request):
        value = merge_json(
            request.base.state["doc"], request.current.state["doc"], request.proposed["doc"],
        )
        return None if value is None else {"doc": value}

    coordinator = CommitCoordinator(store, merger=merge)
    policy = RecoveryPolicy(
        identify, unavailable, unavailable,
        project=lambda update, approved: {"plans": [approved.state["doc"]]},
    )

    @concurrent_node(coordinator, recovery=policy)
    async def patch(state):
        attempt = current_attempt()
        attempt.tracker.set("doc", apply_json_changes(attempt.tracker["doc"], [
            {"op": "set", "path": ["y"], "value": 2},
        ]))
        other = await coordinator.begin()
        other.set("doc", {"x": 2, "y": 1})
        assert (await coordinator.commit(other)).ok

    output = await graph_for(patch).ainvoke({"operation_id": "path"})
    assert output["commits"][0]["status"] == "merged"
    assert output["plans"] == [{"x": 2, "y": 2}]


@pytest.mark.asyncio
async def test_operation_receipt_deduplicates_two_processes(tmp_path):
    path = tmp_path / "process.db"
    store = await SQLiteStore.open(path, "process", {"stock": 8})
    script = """
import asyncio
import sys
from agentos import CommitCoordinator, Intent, RecoveryPolicy, SQLiteStore, concurrent_node, current_attempt

async def main():
    store = await SQLiteStore.open(sys.argv[1], 'process', {})

    async def stop(request):
        raise AssertionError('No repair is needed for a replay')

    @concurrent_node(CommitCoordinator(store), recovery=RecoveryPolicy(
        lambda state: Intent('one-order', 3), stop, stop,
    ))
    async def reserve(state):
        current_attempt().tracker.add('stock', -3)
        await asyncio.sleep(0.1)

    assert (await reserve({}))['commits'][0]['status'] == 'committed'

asyncio.run(main())
"""
    processes = [await asyncio.create_subprocess_exec(sys.executable, "-c", script, str(path)) for _ in range(2)]
    exits = await asyncio.wait_for(asyncio.gather(*(process.wait() for process in processes)), timeout=15)
    assert exits == [0, 0]
    assert (await store.snapshot()).state == {"stock": 5}
    assert (await store.snapshot()).versions == {"stock": 1}
