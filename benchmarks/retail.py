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
from pathlib import Path
from typing import Annotated, TypedDict
from urllib.request import Request, urlopen
from xml.etree.ElementTree import iterparse
from zipfile import ZipFile

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from agentos import (
    CommitCoordinator, Intent, ProposalRejected, QuotaMerger, ReadTool, RecordWrite, RecoveryPolicy,
    RepairAnswer, SQLiteStore, ToolStagingProxy, concurrent_node, current_attempt,
    merge_commit_records,
)

_XML = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_SOURCE = "https://archive.ics.uci.edu/dataset/502/online+retail+ii"
_MODEL_ARMS = ("local_repair", "full_rerun")
_BASELINE_ARMS = ("native", "two_pl", "full_rerun", "merge_only", "local_repair")


@dataclass
class Window:
    day: int
    sku: str
    orders: dict[str, int]


class GraphState(TypedDict):
    commits: Annotated[list[dict], merge_commit_records]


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


async def call_model(messages: list[dict], max_tokens: int = 120, attempts: int = 3) -> RepairAnswer:
    """Call the relay model, retrying transient null/failed responses while counting tokens."""
    totals = [0, 0, 0]
    failure: str | None = "no attempts"
    for attempt in range(attempts):
        try:
            answer = await asyncio.to_thread(live_model, messages, max_tokens)
        except RuntimeError as exc:
            answer = RepairAnswer(None, failure=str(exc))
        totals[0] += answer.input_tokens
        totals[1] += answer.output_tokens
        totals[2] += answer.cached_tokens
        failure = answer.failure
        if answer.plan is not None:
            return RepairAnswer(answer.plan, *totals)
        await asyncio.sleep(1 + attempt)
    return RepairAnswer(None, *totals, failure)


def live_model(messages: list[dict], max_tokens: int = 120) -> RepairAnswer:
    base_url = os.environ.get("AGENTOS_MODEL_BASE_URL", "https://api.deepseek.com").rstrip("/")
    model = os.environ.get("AGENTOS_MODEL_ID", "deepseek-flash")
    payload = {
        "model": model, "messages": messages, "temperature": 0,
        "max_tokens": max_tokens, "response_format": {"type": "json_object"},
    }
    if base_url == "https://api.deepseek.com":
        payload["thinking"] = {"type": "disabled"}
    request = Request(
        f"{base_url}/chat/completions", json.dumps(payload).encode(),
        {"Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}", "Content-Type": "application/json"},
    )
    try:
        for attempt in range(3):
            try:
                with urlopen(request, timeout=60) as response:
                    data = json.load(response)
                break
            except (OSError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
    except TimeoutError:
        raise
    except OSError as exc:
        raise RuntimeError("Model request failed") from exc
    usage = data["usage"]
    content = data["choices"][0]["message"]["content"]
    try:
        plan = json.loads(content)
        failure = None if plan is not None else f"Model returned null: {content[:120]!r}"
    except (ValueError, TypeError):
        plan = None
        failure = f"Model returned malformed JSON: {content[:120]!r}"
    return RepairAnswer(
        plan, usage["prompt_tokens"], usage["completion_tokens"],
        usage.get("prompt_cache_hit_tokens", 0), failure,
    )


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


async def run_window(path, window, size, arm, delay, use_model):
    if arm == "native":
        return await run_native_window(window, size, delay)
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
        merger=QuotaMerger() if arm in ("merge_only", "local_repair") else None,
    )
    first_committed = asyncio.Event()
    simultaneous = asyncio.Barrier(size)
    serial = asyncio.Lock()
    queries = 0
    merge_results = []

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
            if arm == "full_rerun":
                reference = await catalog.ainvoke({"sku": window.sku})
            current = request.current
            if use_model:
                latest = f"Current inventory is {current}."
                if arm == "full_rerun":
                    messages = [{"role": "user", "content": f"{task_text(reference)} {latest}"}]
                else:
                    prior = "\n\n".join(str(message.content) for message in request.messages)
                    messages = [{"role": "user", "content": f"{prior} {latest}"}]
                return await call_model(messages)
            return RepairAnswer(allocate(quantity, current["primary"], current["backup"]))

        async def body(state):
            nonlocal count
            count += 1
            attempt = current_attempt()
            first, second = attempt.tracker["primary"], attempt.tracker["backup"]
            response = await tool_node.ainvoke([{
                "name": "catalog", "args": {"sku": window.sku}, "id": "catalog", "type": "tool_call",
            }])
            plan = allocate(quantity, first, second)
            if plan is None:
                raise ValueError("Replay workload must have enough inventory for every invoice")
            attempt.remember([HumanMessage(content=task_text(response["messages"][0].content))], plan)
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
                repair, apply, repair_timeout=30,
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
    return {
        "window": f"{window.day}/{window.sku}", "arm": arm, "agents": size,
        "invoices": [order for order, _ in orders], "fulfilled": len(fulfilled_orders),
        "fulfilled_orders": fulfilled_orders,
        "violations": check_inventory(stock, orders, fulfilled_orders),
        "elapsed_ms": elapsed, "queries": queries, "hard_conflicts": conflicts, "merged": merged,
        "recovery_ms": [run["duration_ms"] for run in recoveries],
        "tokens": sum(run["input_tokens"] + run["output_tokens"] for run in recoveries),
        "cached_tokens": sum(run["cached_tokens"] for run in recoveries),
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
            "violations": sum(row["violations"] for row in rows),
            "merged": sum(row["merged"] for row in rows),
            "orders_per_second": completed * 1000 / sum(times),
            "p95_ms": times[-1 - (len(times) // 20)],
            "median_recovery_ms": statistics.median(recovery) if recovery else None,
            "queries": sum(row["queries"] for row in rows), "tokens": sum(row["tokens"] for row in rows),
            "cached_tokens": sum(row["cached_tokens"] for row in rows),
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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.model and not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("--model requires DEEPSEEK_API_KEY")
    if args.rows < 1 or args.windows < 1 or args.tool_delay < 0:
        parser.error("rows and windows must be positive and tool delay must be nonnegative")
    asyncio.run(main(args))
