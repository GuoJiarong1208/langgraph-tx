"""Scenario 2: 100% real-LLM paired factorial benchmark using UCI Online Retail II.

Every arm runs real LLM agents on randomly sampled UCI Online Retail II windows.
Supports two structured suites aligned with controlled factorial design:
- main (5-level protocol comparison x concurrency scale N):
  langgraph_last_value, langgraph_reducer, two_pl, full_rerun, local_repair
- ablation (2x2 orthogonal merger x recovery design + merge_only):
  full_rerun, repair_only, merge_plus_rerun, local_repair, merge_only
"""

import argparse
import asyncio
import hashlib
import io
import json
import os
import random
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
from benchmarks.stats import build_hypothesis_tests, descriptive_stats

_XML = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_SOURCE = "https://archive.ics.uci.edu/dataset/502/online+retail+ii"
_ORDER_TIMEOUT = 60
_MAX_MODEL_REQUESTS = 4
_MAX_OUTPUT_TOKENS = 8000
_NATIVE_ARMS = ("langgraph_last_value", "langgraph_reducer")

MAIN_ARMS = (
    "langgraph_last_value",
    "langgraph_reducer",
    "two_pl",
    "full_rerun",
    "local_repair",
)
ABLATION_ARMS = (
    "full_rerun",
    "repair_only",
    "merge_plus_rerun",
    "local_repair",
    "merge_only",
)
ALL_ARMS = (
    "langgraph_last_value",
    "langgraph_reducer",
    "two_pl",
    "full_rerun",
    "repair_only",
    "merge_plus_rerun",
    "merge_only",
    "local_repair",
)
ARMS = ALL_ARMS


@dataclass
class Window:
    day: int
    sku: str
    orders: dict[str, int]
    description: str = ""
    price: float | None = None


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
    accepted: bool


def windows(path: Path, rows: int) -> list[Window]:
    """Group same-day, same-SKU real invoices from online_retail_II.xlsx into contention windows."""
    groups = defaultdict(lambda: defaultdict(int))
    metadata: dict[str, tuple[str, float | None]] = {}
    with ZipFile(path) as archive:
        if "xl/worksheets/sheet1.xml" in archive.namelist():
            workbook = path.read_bytes()
        else:
            member = next(
                (name for name in archive.namelist() if name.lower().endswith(".xlsx")),
                None,
            )
            if member is None:
                raise ValueError(f"No .xlsx workbook found inside {path}")
            workbook = archive.read(member)
    with ZipFile(io.BytesIO(workbook)) as book:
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
                    if column in "ABCDEF" and raw is not None:
                        values[column] = strings[int(raw)] if cell.get("t") == "s" else raw
                row.clear()
                if position == 1 or not set("ABDE").issubset(values):
                    continue
                order, sku = values["A"], values["B"]
                try:
                    quantity, day = int(values["D"]), int(float(values["E"]))
                except ValueError:
                    continue
                if quantity > 0 and order.isdigit():
                    groups[(day, sku)][order] += quantity
                    if sku not in metadata:
                        desc = values.get("C", "").strip()
                        try:
                            price = float(values["F"]) if "F" in values else None
                        except ValueError:
                            price = None
                        metadata[sku] = (desc, price)
    return [
        Window(day, sku, dict(orders), *metadata.get(sku, ("", None)))
        for (day, sku), orders in sorted(groups.items())
        if len(orders) > 1
    ]


def sample_windows(workload: list[Window], min_orders: int, count: int, seed: int) -> list[Window]:
    """Randomly sample experimental units without replacement from the eligible population."""
    eligible = [window for window in workload if len(window.orders) >= min_orders]
    if len(eligible) < count:
        raise ValueError(f"Found only {len(eligible)} eligible windows with >= {min_orders} orders")
    rng = random.Random(seed)
    return rng.sample(eligible, count)


def initial_stock(orders: list[tuple[str, int]]) -> dict[str, int]:
    """Set primary stock to the largest single order and backup to the remaining demand."""
    total = sum(qty for _, qty in orders)
    primary = max(qty for _, qty in orders)
    return {"primary": primary, "backup": total - primary}


def is_valid_plan(plan: object, quantity: int) -> bool:
    return (
        isinstance(plan, dict)
        and set(plan) == {"primary", "backup"}
        and all(type(value) is int and value >= 0 for value in plan.values())
        and sum(plan.values()) == quantity
    )


def check_inventory(stock: dict[str, int], orders: list[tuple[str, int]], fulfilled_orders: list[str]) -> int:
    fulfilled = sum(quantity for order, quantity in orders if order in fulfilled_orders)
    return int(min(stock.values()) < 0 or sum(stock.values()) + fulfilled != sum(q for _, q in orders))


def catalog_text(window: Window) -> str:
    details = []
    if window.description:
        details.append(f"Item: {window.description}.")
    if window.price is not None:
        details.append(f"Unit price: £{window.price:.2f}.")
    prefix = f"{window.sku} ({' '.join(details)})" if details else window.sku
    return f"{prefix} Can ship from primary or backup warehouse. Prefer primary first and fulfill the exact quantity."


def build_prompt(
    reference: str,
    quantity: int,
    current: dict[str, int],
    *,
    original_proposal: dict[str, int] | None = None,
    conflict_reason: str | None = None,
) -> str:
    prompt = (
        f"{reference} Fulfill order quantity {quantity}. "
        f"Current inventory is {json.dumps(current)}. "
        'Return one JSON object with nonnegative integer keys "primary" and "backup" summing to the order quantity. '
        "Business constraint: every warehouse must remain nonnegative after all concurrent deductions are applied."
    )
    if original_proposal is not None and conflict_reason is not None:
        prompt += (
            f" Revise the prior allocation {json.dumps(original_proposal)}."
            f" Conflict: {conflict_reason}. Preserve allocations that still work."
        )
    return prompt


async def ask_model(budget: ModelBudget, prompt: str) -> tuple[RepairAnswer, tuple[int, int, int]]:
    budget.start()
    before = budget.usage
    while True:
        answer = await budget.request(prompt, _MAX_OUTPUT_TOKENS)
        if answer.failure is None or not answer.retryable or answer.failure == "model_output_truncated":
            break
        if not budget.requests_left:
            break
    delta = tuple(after - prior for after, prior in zip(budget.usage, before))
    return answer, delta


@dataclass(frozen=True)
class InitialProposal:
    order: str
    plan: dict[str, int] | None
    failure: str | None


@dataclass(frozen=True)
class InitialBatch:
    proposals: dict[str, InitialProposal]
    wall_ms: float
    model_report: dict[str, int]


def aggregate_model_reports(
    budgets: dict[str, ModelBudget],
    initial_batch: InitialBatch | None = None,
) -> dict[str, int]:
    reports = [budget.report() for budget in budgets.values()]
    base = {key: sum(report[key] for report in reports) for key in ModelBudget(_ORDER_TIMEOUT).report()}
    base["input_tokens"] = sum(budget.usage[0] for budget in budgets.values())
    base["output_tokens"] = sum(budget.usage[1] for budget in budgets.values())
    if initial_batch is not None:
        for key, value in initial_batch.model_report.items():
            base[key] = base.get(key, 0) + value
    return base


async def collect_initial_proposals(window: Window, size: int) -> InitialBatch:
    """Call the real LLM once concurrently per (window, size) so all concurrent arms share identical Round-1 proposals."""
    orders = list(window.orders.items())[:size]
    initial = initial_stock(orders)
    reference = catalog_text(window)
    budgets: dict[str, ModelBudget] = {}
    proposals: dict[str, InitialProposal] = {}

    async def fetch_one(order: str, quantity: int) -> None:
        budget = budgets[order] = ModelBudget(_ORDER_TIMEOUT, max_requests=_MAX_MODEL_REQUESTS)
        answer, _ = await ask_model(budget, build_prompt(reference, quantity, initial))
        if answer.failure is not None or not is_valid_plan(answer.plan, quantity):
            proposals[order] = InitialProposal(order, None, answer.failure or "invalid_initial_allocation")
        else:
            proposals[order] = InitialProposal(order, dict(answer.plan), None)

    start = time.perf_counter()
    await asyncio.gather(*(fetch_one(order, quantity) for order, quantity in orders))
    wall_ms = (time.perf_counter() - start) * 1000
    return InitialBatch(proposals=proposals, wall_ms=wall_ms, model_report=aggregate_model_reports(budgets))


async def run_langgraph_window(
    window: Window, size: int, arm: str, *, initial_batch: InitialBatch | None = None,
) -> dict:
    """Run real LLM agents directly on unmodified LangGraph channels without AgentOS."""
    orders = list(window.orders.items())[:size]
    initial = initial_stock(orders)
    simultaneous = asyncio.Barrier(size)
    queries = 0
    budgets: dict[str, ModelBudget] = {}
    order_failures: dict[str, str] = {}
    schema = LastValueInventoryState if arm == "langgraph_last_value" else ReducerInventoryState
    graph = StateGraph(schema)

    @tool
    async def catalog(sku: str) -> str:
        """Load the SKU's product details and warehouse shipping policy."""
        nonlocal queries
        queries += 1
        return catalog_text(window)

    def branch(order: str, quantity: int) -> None:
        budget = budgets[order] = ModelBudget(_ORDER_TIMEOUT, max_requests=_MAX_MODEL_REQUESTS)

        async def body(state):
            snapshot = {"primary": state["primary"], "backup": state["backup"]}
            await simultaneous.wait()
            reference = await catalog.ainvoke({"sku": window.sku})
            if initial_batch is not None:
                cached = initial_batch.proposals[order]
                if cached.failure is not None or cached.plan is None:
                    order_failures[order] = cached.failure or "invalid_initial_allocation"
                    return {"plans": []}
                plan = dict(cached.plan)
            else:
                answer, _ = await ask_model(budget, build_prompt(reference, quantity, snapshot))
                if answer.failure is not None or not is_valid_plan(answer.plan, quantity):
                    order_failures[order] = answer.failure or "invalid_initial_allocation"
                    return {"plans": []}
                plan = answer.plan
            record = {"order": order, **plan}
            if arm == "langgraph_reducer":
                return {"primary": -plan["primary"], "backup": -plan["backup"], "plans": [record]}
            return {
                "primary": snapshot["primary"] - plan["primary"],
                "backup": snapshot["backup"] - plan["backup"],
                "plans": [record],
            }

        name = f"order_{order}"
        body.__name__ = name
        graph.add_node(name, body)
        graph.add_edge(START, name)
        graph.add_edge(name, "validate" if arm == "langgraph_reducer" else END)

    for order, quantity in orders:
        branch(order, quantity)
    if arm == "langgraph_reducer":
        def validate(state):
            if state["primary"] >= 0 and state["backup"] >= 0:
                return {"accepted": True}
            return {
                "primary": initial["primary"] - state["primary"],
                "backup": initial["backup"] - state["backup"],
                "accepted": False,
            }

        graph.add_node("validate", validate)
        graph.add_edge("validate", END)
    compiled = graph.compile()
    start = time.perf_counter()
    try:
        result = await asyncio.wait_for(compiled.ainvoke({**initial, "plans": []}), timeout=180)
    except InvalidUpdateError as exc:
        elapsed = (time.perf_counter() - start) * 1000
        stock = None
        accepted = False
        fulfilled_orders: list[str] = []
        error_type, error = type(exc).__name__, str(exc)
        status, graph_errors = "error", 1
        constraint_rejections = 0
    else:
        elapsed = (time.perf_counter() - start) * 1000
        stock = {"primary": result["primary"], "backup": result["backup"]}
        accepted = result.get("accepted", True)
        fulfilled_orders = [
            plan["order"] for plan in result["plans"]
            if accepted and plan["primary"] + plan["backup"] == window.orders[plan["order"]]
        ]
        error_type = error = None
        status = "completed" if accepted else "rejected"
        graph_errors = 0
        constraint_rejections = int(not accepted)
    initial_wall_ms = initial_batch.wall_ms if initial_batch is not None else 0.0
    return {
        "window": f"{window.day}/{window.sku}", "arm": arm, "agents": size,
        "invoices": [order for order, _ in orders], "fulfilled": len(fulfilled_orders),
        "fulfilled_orders": fulfilled_orders,
        "violations": None if stock is None else check_inventory(stock, orders, fulfilled_orders),
        "initial_stock": initial, "final_stock": stock,
        "status": status, "accepted": accepted, "graph_errors": graph_errors,
        "constraint_rejections": constraint_rejections,
        "error_type": error_type, "error": error,
        "initial_wall_ms": initial_wall_ms,
        "replayed_initial_proposals": initial_batch is not None,
        "elapsed_ms": initial_wall_ms + elapsed, "queries": queries, "hard_conflicts": 0, "merged": 0,
        "repair_attempts": 0, "serial_fallbacks": 0,
        "recovery_ms": [],
        **aggregate_model_reports(budgets, initial_batch),
        "recovery_failures": order_failures,
    }


async def run_window(
    path: Path, window: Window, size: int, arm: str, *, initial_batch: InitialBatch | None = None,
) -> dict:
    """Run one contention window under a single real-LLM concurrency control arm."""
    if arm in _NATIVE_ARMS:
        return await run_langgraph_window(window, size, arm, initial_batch=initial_batch)
    use_batch = initial_batch if (initial_batch is not None and arm != "two_pl") else None
    orders = list(window.orders.items())[:size]
    initial = initial_stock(orders)
    scope = f"{window.day}/{window.sku}/{arm}/{size}"
    use_merger = arm in ("merge_only", "merge_plus_rerun", "local_repair")
    keep_context = arm in ("repair_only", "local_repair")
    store = await SQLiteStore.open(path, scope, initial)
    coordinator = CommitCoordinator(
        store,
        constraints=[
            lambda candidate: "inventory is insufficient" if min(candidate.values()) < 0 else None,
        ],
        merger=QuotaMerger() if use_merger else None,
    )
    simultaneous = asyncio.Barrier(size)
    serial = asyncio.Lock()
    queries = 0
    merge_results: list[dict] = []
    budgets: dict[str, ModelBudget] = {}
    order_failures: dict[str, str] = {}

    @tool
    async def catalog(sku: str) -> str:
        """Load the SKU's product details and warehouse shipping policy."""
        nonlocal queries
        queries += 1
        return catalog_text(window)

    tool_node = ToolNode([catalog], awrap_tool_call=ToolStagingProxy({"catalog": ReadTool(())}))
    graph = StateGraph(GraphState)

    def branch(index: int, order: str, quantity: int) -> None:
        budget = budgets[order] = ModelBudget(_ORDER_TIMEOUT, max_requests=_MAX_MODEL_REQUESTS)
        first_attempt = True

        async def apply(attempt, plan):
            if not is_valid_plan(plan, quantity):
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
            reference = None
            if keep_context:
                reference = next(
                    (message.content for message in request.messages if isinstance(message, ToolMessage)), None,
                )
            if reference is None:
                reference = await catalog.ainvoke({"sku": window.sku})
            prompt = build_prompt(
                reference,
                quantity,
                current,
                original_proposal=request.original_proposal if keep_context else None,
                conflict_reason=request.conflict.reason if keep_context else None,
            )
            answer, delta = await ask_model(budget, prompt)
            return RepairAnswer(answer.plan, *delta, failure=answer.failure, retryable=False)

        async def body(state):
            nonlocal first_attempt
            is_first = first_attempt
            first_attempt = False
            attempt = current_attempt()
            snapshot = {"primary": attempt.tracker["primary"], "backup": attempt.tracker["backup"]}
            if arm != "two_pl" and is_first:
                await simultaneous.wait()
            call = {"name": "catalog", "args": {"sku": window.sku}, "id": "catalog", "type": "tool_call"}
            response = await tool_node.ainvoke([call])
            reference = response["messages"][0].content
            if is_first and use_batch is not None:
                cached = use_batch.proposals[order]
                if cached.failure is not None or cached.plan is None:
                    order_failures[order] = cached.failure or "invalid_initial_allocation"
                    return {}
                plan = dict(cached.plan)
            else:
                answer, _ = await ask_model(budget, build_prompt(reference, quantity, snapshot))
                if answer.failure is not None or not is_valid_plan(answer.plan, quantity):
                    order_failures[order] = answer.failure or "invalid_initial_allocation"
                    return {}
                plan = answer.plan
            attempt.remember(
                [
                    HumanMessage(content=f"Fulfill {quantity} items of {window.sku}."),
                    AIMessage(content="", tool_calls=[call]),
                    *response["messages"],
                ],
                plan,
            )
            return await apply(attempt, plan)

        async def merge_body(state):
            tracker = await coordinator.begin()
            snapshot = {"primary": tracker["primary"], "backup": tracker["backup"]}
            await simultaneous.wait()
            reference = await catalog.ainvoke({"sku": window.sku})
            if use_batch is not None:
                cached = use_batch.proposals[order]
                if cached.failure is not None or cached.plan is None:
                    order_failures[order] = cached.failure or "invalid_initial_allocation"
                    merge_results.append({"order": order, "status": "invalid_proposal"})
                    return
                plan = dict(cached.plan)
            else:
                answer, _ = await ask_model(budget, build_prompt(reference, quantity, snapshot))
                if answer.failure is not None or not is_valid_plan(answer.plan, quantity):
                    order_failures[order] = answer.failure or "invalid_initial_allocation"
                    merge_results.append({"order": order, "status": "invalid_proposal"})
                    return
                plan = answer.plan
            for key, amount in plan.items():
                if amount:
                    tracker.add(key, -amount)
            result = await coordinator.commit(tracker)
            merge_results.append({"order": order, "status": result.status})

        name = f"order_{index:02}"
        if arm == "merge_only":
            merge_body.__name__ = name
            graph.add_node(name, merge_body)
        else:
            body.__name__ = name
            policy = RecoveryPolicy(
                lambda state: Intent(order, {"quantity": quantity, "sku": window.sku}),
                repair,
                apply,
                repair_timeout=_ORDER_TIMEOUT,
            )
            decorated = concurrent_node(coordinator, recovery=policy)(body)

            async def execute(state):
                if arm == "two_pl":
                    async with serial:
                        return await decorated(state)
                return await decorated(state)

            graph.add_node(name, execute)
        graph.add_edge(START, name)
        graph.add_edge(name, END)

    for index, (order, quantity) in enumerate(orders):
        branch(index, order, quantity)
    compiled = graph.compile()
    start = time.perf_counter()
    result = await asyncio.wait_for(compiled.ainvoke({"commits": []}), timeout=300)
    elapsed = (time.perf_counter() - start) * 1000
    stock = (await store.snapshot()).state
    if arm == "merge_only":
        fulfilled_orders = [
            entry["order"] for entry in merge_results if entry["status"] in {"committed", "merged"}
        ]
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
    repair_attempts = sum(run["attempts"] for run in recoveries)
    serial_fallbacks = sum(run["fallback"] for run in recoveries)
    recovery_failures = {
        **order_failures,
        **{
            entry["operation_id"]: entry["recovery"]["failure"]
            for entry in result["commits"] if entry["recovery"]["failure"] is not None
        },
    }
    initial_wall_ms = use_batch.wall_ms if use_batch is not None else 0.0
    return {
        "window": f"{window.day}/{window.sku}", "arm": arm, "agents": size,
        "invoices": [order for order, _ in orders], "fulfilled": len(fulfilled_orders),
        "fulfilled_orders": fulfilled_orders,
        "violations": check_inventory(stock, orders, fulfilled_orders),
        "initial_stock": initial, "final_stock": stock,
        "status": "completed", "graph_errors": 0, "error_type": None, "error": None,
        "constraint_rejections": 0,
        "initial_wall_ms": initial_wall_ms,
        "replayed_initial_proposals": use_batch is not None,
        "elapsed_ms": initial_wall_ms + elapsed, "queries": queries, "hard_conflicts": conflicts, "merged": merged,
        "repair_attempts": repair_attempts, "serial_fallbacks": serial_fallbacks,
        "recovery_ms": [run["duration_ms"] for run in recoveries],
        **aggregate_model_reports(budgets, use_batch),
        "recovery_failures": recovery_failures,
    }


def summary(results: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in results:
        groups[(row["arm"], row["agents"])].append(row)
    report = {}
    for (arm, size), rows in sorted(groups.items()):
        n_windows = len(rows)
        completed = sum(row["fulfilled"] for row in rows)
        offered = n_windows * size
        graph_errors = sum(row.get("graph_errors", 0) for row in rows)
        violation_checks = sum(row["violations"] is not None for row in rows)
        violations = sum(row["violations"] or 0 for row in rows)
        merged = sum(row["merged"] for row in rows)
        hard_conflicts = sum(row["hard_conflicts"] for row in rows)
        total_conflicts = merged + hard_conflicts
        times = [row["elapsed_ms"] for row in rows]
        recovery = [value for row in rows for value in row["recovery_ms"]]
        report[f"{arm}/{size}"] = {
            "windows": n_windows,
            "orders": completed,
            "offered": offered,
            "completion_rate": completed / offered if offered else 0.0,
            "graph_errors": graph_errors,
            "crash_rate": graph_errors / n_windows if n_windows else 0.0,
            "constraint_rejections": sum(row.get("constraint_rejections", 0) for row in rows),
            "violations": violations,
            "violation_checks": violation_checks,
            "violation_rate": violations / violation_checks if violation_checks else None,
            "hard_conflicts": hard_conflicts,
            "merged": merged,
            "repair_attempts": sum(row.get("repair_attempts", 0) for row in rows),
            "serial_fallbacks": sum(row.get("serial_fallbacks", 0) for row in rows),
            "auto_merge_ratio": merged / total_conflicts if total_conflicts else None,
            "total_time_ms": descriptive_stats(times),
            "repair_time_ms": descriptive_stats(recovery),
            "orders_per_second": completed * 1000 / sum(times),
            "queries": sum(row["queries"] for row in rows),
            "input_tokens": sum(row.get("input_tokens", 0) for row in rows),
            "output_tokens": sum(row.get("output_tokens", 0) for row in rows),
            "tokens": sum(row["tokens"] for row in rows),
            "cached_tokens": sum(row["cached_tokens"] for row in rows),
            "model_calls": sum(row.get("model_calls", 0) for row in rows),
            "model_usage_unknown": sum(row.get("model_usage_unknown", 0) for row in rows),
            "truncations": sum(row.get("truncations", 0) for row in rows),
        }
    return report


def resolve_arms(suite: str, explicit_arms: list[str] | None) -> tuple[str, ...]:
    if explicit_arms:
        return tuple(dict.fromkeys(explicit_arms))
    if suite == "ablation":
        return ABLATION_ARMS
    if suite == "all":
        return ALL_ARMS
    return MAIN_ARMS


async def main(args) -> None:
    workload = windows(args.dataset, args.rows)
    arms = resolve_arms(args.suite, args.arms)
    sampled = sample_windows(workload, max(args.agents), args.windows, args.seed)
    order_rng = random.Random(args.seed + 1)
    results = []
    has_concurrent_arm = any(arm != "two_pl" for arm in arms)
    with tempfile.TemporaryDirectory(prefix="agentos-retail-") as directory:
        path = Path(directory) / "replay.db"
        for size in args.agents:
            for window in sampled:
                batch = await collect_initial_proposals(window, size) if has_concurrent_arm else None
                ordered = list(arms)
                order_rng.shuffle(ordered)
                for arm in ordered:
                    results.append(await run_window(path, window, size, arm, initial_batch=batch))
    with args.dataset.open("rb") as dataset:
        digest = hashlib.file_digest(dataset, "sha256").hexdigest()
    report = {
        "source": _SOURCE, "sha256": digest,
        "rows_requested": args.rows,
        "seed": args.seed,
        "suite": args.suite,
        "initial_proposal_mode": "shared_live_llm_replay",
        "langgraph_version": version("langgraph"),
        "langgraph_graph_module": graph_module.__file__,
        "model": os.environ.get("AGENTOS_MODEL_ID", "deepseek-flash"),
        "arms": list(arms),
        "agents": list(args.agents),
        "sampled_windows": [f"{w.day}/{w.sku}" for w in sampled],
        "results": results,
        "summary": summary(results),
        "hypothesis_tests": build_hypothesis_tests(
            results,
            unit_key="window",
            group_key="agents",
            rerun_arm="full_rerun",
            include_tokens=True,
            include_queries=True,
        ),
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Official Online Retail II zip")
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--windows", type=int, default=20)
    parser.add_argument("--agents", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--suite", choices=("main", "ablation", "all"), default="main")
    parser.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("DEEPSEEK_API_KEY is required for the retail LLM benchmark")
    if args.rows < 1 or args.windows < 1 or not args.agents or min(args.agents) < 2:
        parser.error("rows and windows must be positive and agents must be >= 2")
    asyncio.run(main(args))
