"""Paired LangGraph recovery benchmark using UCI Online Retail II."""

import argparse
import asyncio
import hashlib
import io
import json
import os
import statistics
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from importlib.metadata import version
from operator import add
from pathlib import Path
from typing import Annotated, TypedDict
from xml.etree.ElementTree import iterparse
from zipfile import ZipFile

import langgraph.graph as graph_module
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.errors import InvalidUpdateError
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from agentos import (
    CommitCoordinator, Intent, ProposalRejected, QuotaMerger, ReadTool, RecordWrite, RecoveryPolicy,
    RepairAnswer, SQLiteStore, ToolStagingProxy, concurrent_node, current_attempt,
    merge_commit_records,
)
from benchmarks.model import ModelBudget

_XML = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_SOURCE = "https://archive.ics.uci.edu/dataset/502/online+retail+ii"
_MODEL_ARMS = ("local_repair", "full_rerun", "rule_first")
_MODEL_SECONDS = 30
_NATIVE_ARMS = ("langgraph_last_value", "langgraph_reducer")
_BASELINE_ARMS = ("native", *_NATIVE_ARMS, "two_pl", "full_rerun", "merge_only", "local_repair")


@dataclass
class Window:
    day: int
    sku: str
    orders: dict[str, int]


class GraphState(TypedDict):
    commits: Annotated[list[dict], merge_commit_records]


class LastValueInventoryState(TypedDict):
    primary: int
    backup: int
    plans: Annotated[list[dict], add]


class ReducerInventoryState(TypedDict):
    primary: Annotated[int, add]
    backup: Annotated[int, add]
    plans: Annotated[list[dict], add]


def windows(path: Path, rows: int) -> list[Window]:
    groups = defaultdict(lambda: defaultdict(int))
    with ZipFile(path) as archive:
        workbook = io.BytesIO(archive.read("online_retail_II.xlsx"))
    with ZipFile(workbook) as book:
        with book.open("xl/sharedStrings.xml") as stream:
            strings = [
                "".join(text.text or "" for text in item.iter(f"{_XML}t"))
                for _, item in iterparse(stream, events=("end",)) if item.tag == f"{_XML}si"
            ]
        with book.open("xl/worksheets/sheet1.xml") as stream:
            for _, row in iterparse(stream, events=("end",)):
                if row.tag != f"{_XML}row":
                    continue
                position = int(row.attrib["r"])
                if position > rows + 1:
                    break
                values = {}
                for cell in row:
                    column = cell.attrib["r"][0]
                    raw = cell.findtext(f"{_XML}v")
                    if column in "ABDE" and raw is not None:
                        values[column] = strings[int(raw)] if cell.get("t") == "s" else raw
                row.clear()
                if position == 1 or set(values) != set("ABDE"):
                    continue
                order, sku = values["A"], values["B"]
                try:
                    quantity, day = int(values["D"]), int(float(values["E"]))
                except ValueError:
                    continue
                if quantity > 0 and order.isdigit():
                    groups[(day, sku)][order] += quantity
    return [Window(day, sku, dict(orders)) for (day, sku), orders in sorted(groups.items()) if len(orders) > 1]


def allocate(quantity: int, primary: int, backup: int) -> dict | None:
    if primary + backup < quantity:
        return None
    from_primary = min(primary, quantity)
    return {"primary": from_primary, "backup": quantity - from_primary}


def check_inventory(stock: dict, orders: list, fulfilled_orders: list) -> int:
    fulfilled = sum(quantity for order, quantity in orders if order in fulfilled_orders)
    return int(min(stock.values()) < 0 or sum(stock.values()) + fulfilled != sum(q for _, q in orders))


async def run_native_window(window, size, delay):
    """Baseline: unprotected read-modify-write, last writer wins (no versions)."""
    orders = list(window.orders.items())[:size]
    primary = max(qty for _, qty in orders)
    stock = {"primary": primary, "backup": sum(qty for _, qty in orders) - primary}
    records = {}
    queries = 0
    simultaneous = asyncio.Barrier(size)
    first_written = asyncio.Event()
    graph = StateGraph(GraphState)

    def branch(index, order, quantity):
        async def body(state):
            nonlocal queries
            queries += 1
            snapshot = dict(stock)
            await asyncio.sleep(delay)
            plan = allocate(quantity, snapshot["primary"], snapshot["backup"])
            if plan is None:
                raise ValueError("Replay workload must have enough inventory for every invoice")
            await simultaneous.wait()
            if index:
                await first_written.wait()
            for key, amount in plan.items():
                stock[key] = snapshot[key] - amount  # overwrite from a stale snapshot
            records[order] = plan
            if index == 0:
                first_written.set()

        name = f"order_{index:02}"
        body.__name__ = name
        graph.add_node(name, body)
        graph.add_edge(START, name)
        graph.add_edge(name, END)

    for index, (order, quantity) in enumerate(orders):
        branch(index, order, quantity)
    start = time.perf_counter()
    await asyncio.wait_for(graph.compile().ainvoke({"commits": []}), timeout=90)
    elapsed = (time.perf_counter() - start) * 1000
    fulfilled_orders = [order for order, plan in records.items() if sum(plan.values()) == window.orders[order]]
    return {
        "window": f"{window.day}/{window.sku}", "arm": "native", "agents": size,
        "invoices": [order for order, _ in orders], "fulfilled": len(fulfilled_orders),
        "fulfilled_orders": fulfilled_orders,
        "violations": check_inventory(stock, orders, fulfilled_orders),
        "elapsed_ms": elapsed, "queries": queries, "hard_conflicts": 0, "merged": 0,
        "recovery_ms": [], "tokens": 0, "cached_tokens": 0,
    }


async def run_langgraph_window(window, size, arm, delay):
    """Run one workload with unmodified LangGraph channels and no AgentOS state runtime."""
    orders = list(window.orders.items())[:size]
    total = sum(qty for _, qty in orders)
    primary = max(qty for _, qty in orders)
    initial = {"primary": primary, "backup": total - primary}
    simultaneous = asyncio.Barrier(size)
    queries = 0
    schema = LastValueInventoryState if arm == "langgraph_last_value" else ReducerInventoryState
    graph = StateGraph(schema)

    def branch(order, quantity):
        async def body(state):
            nonlocal queries
            queries += 1
            snapshot = {"primary": state["primary"], "backup": state["backup"]}
            await asyncio.sleep(delay)
            plan = allocate(quantity, snapshot["primary"], snapshot["backup"])
            if plan is None:
                raise ValueError("Replay workload must have enough inventory for every invoice")
            await simultaneous.wait()
            record = {"order": order, **plan}
            if arm == "langgraph_reducer":
                return {
                    "primary": -plan["primary"], "backup": -plan["backup"], "plans": [record],
                }
            return {
                "primary": snapshot["primary"] - plan["primary"],
                "backup": snapshot["backup"] - plan["backup"],
                "plans": [record],
            }

        name = f"order_{order}"
        body.__name__ = name
        graph.add_node(name, body)
        graph.add_edge(START, name)
        graph.add_edge(name, END)

    for order, quantity in orders:
        branch(order, quantity)
    compiled = graph.compile()
    start = time.perf_counter()
    try:
        result = await asyncio.wait_for(
            compiled.ainvoke({**initial, "plans": []}), timeout=90,
        )
    except InvalidUpdateError as exc:
        elapsed = (time.perf_counter() - start) * 1000
        stock = None
        fulfilled_orders = []
        error_type = type(exc).__name__
        error = str(exc)
        status = "error"
        graph_errors = 1
    else:
        elapsed = (time.perf_counter() - start) * 1000
        stock = {"primary": result["primary"], "backup": result["backup"]}
        fulfilled_orders = [
            plan["order"] for plan in result["plans"]
            if plan["primary"] + plan["backup"] == window.orders[plan["order"]]
        ]
        error_type = error = None
        status = "completed"
        graph_errors = 0
    return {
        "window": f"{window.day}/{window.sku}", "arm": arm, "agents": size,
        "invoices": [order for order, _ in orders], "fulfilled": len(fulfilled_orders),
        "fulfilled_orders": fulfilled_orders,
        "violations": None if stock is None else check_inventory(stock, orders, fulfilled_orders),
        "initial_stock": initial, "final_stock": stock,
        "status": status, "graph_errors": graph_errors,
        "error_type": error_type, "error": error,
        "elapsed_ms": elapsed, "queries": queries, "hard_conflicts": 0, "merged": 0,
        "recovery_ms": [], "tokens": 0, "cached_tokens": 0,
        "model_calls": 0, "model_usage_unknown": 0, "truncations": 0,
        "recovery_failures": {},
    }


async def run_window(path, window, size, arm, delay, use_model):
    if arm == "native":
        return await run_native_window(window, size, delay)
    if arm in _NATIVE_ARMS:
        return await run_langgraph_window(window, size, arm, delay)
    orders = list(window.orders.items())[:size]
    total = sum(qty for _, qty in orders)
    primary = max(qty for _, qty in orders)
    scope = f"{window.day}/{window.sku}/{arm}/{size}"
    store = await SQLiteStore.open(path, scope, {"primary": primary, "backup": total - primary})
    coordinator = CommitCoordinator(
        store,
        constraints=[
            lambda candidate: "inventory is insufficient" if min(candidate.values()) < 0 else None,
        ],
        merger=QuotaMerger() if use_model or arm in ("merge_only", "local_repair") else None,
    )
    first_committed = asyncio.Event()
    simultaneous = asyncio.Barrier(size)
    serial = asyncio.Lock()
    queries = 0
    merge_results = []
    budgets = {}

    @tool
    async def catalog(sku: str) -> str:
        """Load the recorded SKU's shipping and substitution rules."""
        nonlocal queries
        queries += 1
        await asyncio.sleep(delay)
        return f"{sku} can ship from either location. Prefer the primary warehouse and fulfill the exact quantity."

    tool_node = ToolNode([catalog], awrap_tool_call=ToolStagingProxy({"catalog": ReadTool(())}))
    graph = StateGraph(GraphState)

    def branch(index, order, quantity):
        count = 0
        budget = budgets[order] = ModelBudget(_MODEL_SECONDS)

        def task_text(reference):
            return (
                f"{reference} Fulfill {quantity}. "
                'Return one JSON object with integer keys "primary" and "backup" as allocations.'
            )

        async def apply(attempt, plan):
            if (
                not isinstance(plan, dict) or set(plan) != {"primary", "backup"}
                or any(type(value) is not int or value < 0 for value in plan.values())
                or sum(plan.values()) != quantity
            ):
                raise ProposalRejected("Allocation must preserve the invoice quantity")
            for key, amount in plan.items():
                if amount:
                    attempt.tracker.add(key, -amount)

            def finalized(before, after):
                actual = {key: before.state[key] - after.state[key] for key in plan}
                if actual != plan:
                    raise ValueError("The approved deductions disagree with the order")
                return RecordWrite("orders", order, actual)

            attempt.stage("order", finalized)

        async def repair(request):
            current = request.current
            if not use_model or arm == "rule_first":
                if arm == "full_rerun":
                    await catalog.ainvoke({"sku": window.sku})
                return RepairAnswer(allocate(quantity, current["primary"], current["backup"]))

            budget.start()
            reference = None
            if arm == "local_repair":
                reference = next(
                    (message.content for message in request.messages if isinstance(message, ToolMessage)), None,
                )
            if reference is None:
                reference = await catalog.ainvoke({"sku": window.sku})
            prompt = f"{task_text(reference)} Current inventory is {json.dumps(current)}."
            if arm == "local_repair":
                prompt += (
                    f" Revise the prior allocation {json.dumps(request.original_proposal)}."
                    f" Conflict: {request.conflict.reason}. Preserve allocations that still work."
                )
            known_before = budget.usage
            while True:
                answer = await budget.request(prompt, 120)
                if answer.failure is None or not answer.retryable or answer.failure == "model_output_truncated":
                    break
                if not budget.requests_left:
                    break
            tokens = (after - before for after, before in zip(budget.usage, known_before))
            return RepairAnswer(answer.plan, *tokens, failure=answer.failure, retryable=False)

        async def body(state):
            nonlocal count
            count += 1
            if use_model and count > 1:
                raise ProposalRejected("paired_recovery_exhausted")
            attempt = current_attempt()
            first, second = attempt.tracker["primary"], attempt.tracker["backup"]
            call = {
                "name": "catalog", "args": {"sku": window.sku}, "id": "catalog", "type": "tool_call",
            }
            response = await tool_node.ainvoke([call])
            plan = allocate(quantity, first, second)
            if plan is None:
                raise ValueError("Replay workload must have enough inventory for every invoice")
            attempt.remember([
                HumanMessage(content=f"Fulfill {quantity} items of {window.sku}."),
                AIMessage(content="", tool_calls=[call]),
                *response["messages"],
            ], plan)
            if arm != "two_pl" and count == 1:
                await simultaneous.wait()
                if index:
                    await first_committed.wait()
            return await apply(attempt, plan)

        async def merge_body(state):
            tracker = await coordinator.begin()
            first, second = tracker["primary"], tracker["backup"]
            await catalog.ainvoke({"sku": window.sku})
            plan = allocate(quantity, first, second)
            if plan is None:
                raise ValueError("Replay workload must have enough inventory for every invoice")
            for key, amount in plan.items():
                if amount:
                    tracker.add(key, -amount)
            await simultaneous.wait()
            if index:
                await first_committed.wait()
            result = await coordinator.commit(tracker)
            merge_results.append({"order": order, "status": result.status})
            if index == 0:
                first_committed.set()

        name = f"order_{index:02}"
        if arm == "merge_only":
            merge_body.__name__ = name
            graph.add_node(name, merge_body)
        else:
            body.__name__ = name
            policy = RecoveryPolicy(
                lambda state: Intent(order, {"quantity": quantity, "sku": window.sku}),
                repair, apply, repair_timeout=_MODEL_SECONDS,
            )
            decorated = concurrent_node(coordinator, recovery=policy)(body)

            async def execute(state):
                if arm == "two_pl":
                    async with serial:
                        update = await decorated(state)
                else:
                    update = await decorated(state)
                if index == 0:
                    first_committed.set()
                return update

            graph.add_node(name, execute)
        graph.add_edge(START, name)
        graph.add_edge(name, END)

    for index, (order, quantity) in enumerate(orders):
        branch(index, order, quantity)
    compiled = graph.compile()
    start = time.perf_counter()
    result = await asyncio.wait_for(compiled.ainvoke({"commits": []}), timeout=180)
    elapsed = (time.perf_counter() - start) * 1000
    stock = (await store.snapshot()).state
    if arm == "merge_only":
        fulfilled_orders = [entry["order"] for entry in merge_results if entry["status"] in {"committed", "merged"}]
    else:
        fulfilled_orders = []
        for order, quantity in orders:
            record = await store.record("orders", order)
            if record is not None and sum(record.values()) == quantity:
                fulfilled_orders.append(order)
    recoveries = [entry["recovery"] for entry in result["commits"] if "initial_attempt" in entry]
    merged = sum(1 for entry in result["commits"] if entry["status"] == "merged")
    merged += sum(1 for entry in merge_results if entry["status"] == "merged")
    conflicts = len(recoveries) if arm != "merge_only" else sum(
        1 for entry in merge_results if entry["status"] == "conflict"
    )
    model_reports = [budget.report() for budget in budgets.values()]
    return {
        "window": f"{window.day}/{window.sku}", "arm": arm, "agents": size,
        "invoices": [order for order, _ in orders], "fulfilled": len(fulfilled_orders),
        "fulfilled_orders": fulfilled_orders,
        "violations": check_inventory(stock, orders, fulfilled_orders),
        "elapsed_ms": elapsed, "queries": queries, "hard_conflicts": conflicts, "merged": merged,
        "recovery_ms": [run["duration_ms"] for run in recoveries],
        **{key: sum(report[key] for report in model_reports) for key in ModelBudget(_MODEL_SECONDS).report()},
        "recovery_failures": {
            entry["operation_id"]: entry["recovery"]["failure"]
            for entry in result["commits"] if entry["recovery"]["failure"] is not None
        },
    }


def summary(results):
    groups = defaultdict(list)
    for row in results:
        groups[(row["arm"], row["agents"])].append(row)
    report = {}
    for (arm, size), rows in sorted(groups.items()):
        times = sorted(row["elapsed_ms"] for row in rows)
        recovery = [value for row in rows for value in row["recovery_ms"]]
        completed = sum(row["fulfilled"] for row in rows)
        report[f"{arm}/{size}"] = {
            "windows": len(rows), "orders": completed, "offered": len(rows) * size,
            "violations": sum(row["violations"] or 0 for row in rows),
            "violation_checks": sum(row["violations"] is not None for row in rows),
            "graph_errors": sum(row.get("graph_errors", 0) for row in rows),
            "hard_conflicts": sum(row["hard_conflicts"] for row in rows),
            "merged": sum(row["merged"] for row in rows),
            "orders_per_second": completed * 1000 / sum(times),
            "p95_ms": times[-1 - (len(times) // 20)],
            "median_recovery_ms": statistics.median(recovery) if recovery else None,
            "queries": sum(row["queries"] for row in rows), "tokens": sum(row["tokens"] for row in rows),
            "cached_tokens": sum(row["cached_tokens"] for row in rows),
            "model_calls": sum(row.get("model_calls", 0) for row in rows),
            "model_usage_unknown": sum(row.get("model_usage_unknown", 0) for row in rows),
            "truncations": sum(row.get("truncations", 0) for row in rows),
        }
    return report


async def main(args):
    workload = windows(args.dataset, args.rows)
    results = []
    with tempfile.TemporaryDirectory(prefix="agentos-retail-") as directory:
        path = Path(directory) / "replay.db"
        for size in ([2] if args.model else [2, 4, 8, 16]):
            candidates = [window for window in workload if len(window.orders) >= size][:args.windows]
            if len(candidates) < args.windows:
                raise ValueError(f"Found only {len(candidates)} windows with {size} orders")
            if args.native_baseline:
                arms = _NATIVE_ARMS
            else:
                arms = _MODEL_ARMS if args.model else _BASELINE_ARMS
            for index, window in enumerate(candidates):
                ordered = arms[index % len(arms):] + arms[:index % len(arms)]
                for arm in ordered:
                    results.append(await run_window(path, window, size, arm, args.tool_delay, args.model))
    with args.dataset.open("rb") as dataset:
        digest = hashlib.file_digest(dataset, "sha256").hexdigest()
    report = {
        "source": _SOURCE, "sha256": digest,
        "rows_requested": args.rows,
        "langgraph_version": version("langgraph"),
        "langgraph_graph_module": graph_module.__file__,
        "native_only": args.native_baseline,
        "model": os.environ.get("AGENTOS_MODEL_ID", "deepseek-flash") if args.model else "deterministic",
        "synthetic_tool_delay_seconds": args.tool_delay, "results": results, "summary": summary(results),
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Official Online Retail II zip")
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--windows", type=int, default=20)
    parser.add_argument("--tool-delay", type=float, default=0.005)
    parser.add_argument("--model", action="store_true", help="Use DEEPSEEK_API_KEY for the paired two-agent pilot")
    parser.add_argument(
        "--native-baseline", action="store_true",
        help="Run only unmodified LangGraph LastValue and Reducer channels",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.model and not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("--model requires DEEPSEEK_API_KEY")
    if args.model and args.native_baseline:
        parser.error("--model and --native-baseline are mutually exclusive")
    if args.rows < 1 or args.windows < 1 or args.tool_delay < 0:
        parser.error("rows and windows must be positive and tool delay must be nonnegative")
    asyncio.run(main(args))
