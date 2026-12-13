from __future__ import annotations

import argparse
import asyncio
import json
import os
from operator import add
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from .coordinator import CommitCoordinator
from .langgraph import concurrent_node
from .mergers import QuotaMerger, nonnegative
from .models import State
from .recovery import (
    CachedRead,
    Intent,
    RecoveryPolicy,
    RepairAnswer,
    current_attempt,
    merge_commit_records,
)
from .store import MemoryStore, SQLiteStore
from .tracker import current_tracker


class BudgetDemoState(TypedDict, total=False):
    commits: Annotated[list[dict[str, Any]], add]
    balance: int
    version: int


class RecoveryDemoState(TypedDict, total=False):
    commits: Annotated[list[dict[str, Any]], merge_commit_records]
    reservations: Annotated[list[int], add]
    balance: int
    version: int
    repair_calls: int
    context_reused: bool
    violations: int


def nonnegative_budget(candidate: State) -> str | None:
    return "Budget would become negative" if candidate["budget"] < 0 else None


async def run_budget_demo() -> BudgetDemoState:
    coordinator = CommitCoordinator(MemoryStore({"budget": 100}), constraints=[nonnegative_budget])
    both_read = asyncio.Barrier(2)

    async def propose(amount: int) -> None:
        tracker = current_tracker()
        if tracker["budget"] >= amount:
            tracker.add("budget", -amount)
        await both_read.wait()

    @concurrent_node(coordinator)
    async def flights(state: BudgetDemoState) -> None:
        await propose(70)

    @concurrent_node(coordinator)
    async def hotel(state: BudgetDemoState) -> None:
        await propose(60)

    async def summarize(state: BudgetDemoState) -> BudgetDemoState:
        snapshot = await coordinator.snapshot()
        return {"balance": snapshot.state["budget"], "version": snapshot.versions["budget"]}

    builder = StateGraph(BudgetDemoState)
    builder.add_node(flights)
    builder.add_node(hotel)
    builder.add_node(summarize)
    builder.add_edge(START, "flights")
    builder.add_edge(START, "hotel")
    builder.add_edge(["flights", "hotel"], "summarize")
    builder.add_edge("summarize", END)
    return await builder.compile().ainvoke({"commits": []})


async def run_incremental_demo() -> RecoveryDemoState:
    with TemporaryDirectory(prefix="agentos-demo-") as directory:
        store = await SQLiteStore.open(Path(directory) / "demo.db", "budget", {"budget": 100})
        coordinator = CommitCoordinator(
            store, merger=QuotaMerger(), constraints=[nonnegative("budget")],
        )
        both_read = asyncio.Barrier(2)
        flights_committed = asyncio.Event()
        repair_calls = 0
        reused_evidence = False

        async def repair(request):
            nonlocal repair_calls, reused_evidence
            repair_calls += 1
            reused_evidence = (
                request.tool_results == {"hotel_quote": "confirmed price: 60"}
                and len(request.messages) == 1
                and request.original_proposal == 60
            )
            return RepairAnswer(min(request.goal, request.current["budget"]))

        async def apply(attempt, plan):
            attempt.tracker.add("budget", -plan)
            return {"reservations": [plan]}

        def policy(operation_id):
            return RecoveryPolicy(
                lambda state: Intent(operation_id, 70 if operation_id == "flight" else 60),
                repair,
                apply,
            )

        @concurrent_node(coordinator, recovery=policy("flight"))
        async def flights(state):
            attempt = current_attempt()
            assert attempt.tracker["budget"] == 100
            attempt.remember([HumanMessage(content="Reserve the flight for 70")], 70)
            attempt.tracker.add("budget", -70)
            await both_read.wait()
            return {"reservations": [70]}

        @concurrent_node(coordinator, recovery=policy("hotel"))
        async def hotel(state):
            attempt = current_attempt()
            assert attempt.tracker["budget"] == 100
            attempt.remember_read("quote", "hotel_quote", CachedRead("confirmed price: 60", {}))
            attempt.remember([HumanMessage(content="Reserve the hotel for 60")], 60)
            attempt.tracker.add("budget", -60)
            await both_read.wait()
            await flights_committed.wait()
            return {"reservations": [60]}

        async def run_flights(state):
            update = await flights(state)
            flights_committed.set()
            return update

        async def summarize(state):
            snapshot = await coordinator.snapshot()
            balance = snapshot.state["budget"]
            return {
                "balance": balance,
                "version": snapshot.versions["budget"],
                "repair_calls": repair_calls,
                "context_reused": reused_evidence,
                "violations": int(balance < 0),
            }

        builder = StateGraph(RecoveryDemoState)
        builder.add_node("flights", run_flights)
        builder.add_node("hotel", hotel)
        builder.add_node("summarize", summarize)
        builder.add_edge(START, "flights")
        builder.add_edge(START, "hotel")
        builder.add_edge(["flights", "hotel"], "summarize")
        builder.add_edge("summarize", END)
        return await builder.compile().ainvoke({"commits": []})


async def run_retail_demo() -> dict:
    from benchmarks.retail import Window, run_window

    window = Window(40148, "10125", {"489597": 1, "489654": 4})
    methods = (
        ("langgraph_last_value", "原生默认通道", "模型生成两份分配后，同超步写 primary，LangGraph 抛出 InvalidUpdateError。"),
        ("langgraph_reducer", "原生 Reducer + 约束", "模型获得相同业务约束；归约候选主仓为 -1，整窗拒绝并恢复 4/1，不修补。"),
        ("two_pl", "全程锁串行", "结果正确，但读取、模型决策和提交全程串行，第二个任务需要等待。"),
        ("merge_only", "仅确定性合并", "第二笔旧方案使主仓变成 -1，约束拒绝；没有修补，因此只完成第一单。"),
        ("full_rerun", "整节点重跑", "重新查询目录并由模型重算为 3 + 1，结果正确，但目录查询从 2 次增至 3 次。"),
        ("local_repair", "AgentOS 局部修补", "保留目录结果，只按最新库存把第二单修成 3 + 1，两单完成且库存为 0/0。"),
    )
    with TemporaryDirectory(prefix="agentos-retail-demo-") as directory:
        rows = []
        for arm, name, explanation in methods:
            row = await run_window(Path(directory) / "demo.db", window, 2, arm)
            if row["graph_errors"]:
                outcome = "执行失败"
            elif row["violations"]:
                outcome = "状态违例"
            elif row["fulfilled"] < 2:
                outcome = "安全但未全部履约"
            else:
                outcome = "正确"
            rows.append({
                "method": arm,
                "name": name,
                "outcome": outcome,
                "explanation": explanation,
                **row,
            })
    return {
        "sample": {
            "source": "UCI Online Retail II",
            "date_serial": 40148,
            "sku": "10125",
            "orders": [{"invoice": "489597", "quantity": 1}, {"invoice": "489654", "quantity": 4}],
            "initial_stock": {"primary": 4, "backup": 1},
        },
        "methods": rows,
        "conclusion": "局部修补复用 2 次初始目录查询，不重跑整个节点；最终履约 2/2、库存 0/0、违例 0。",
    }


async def main(compact: bool = False) -> None:
    demo = await run_retail_demo()
    if compact:
        sample = demo["sample"]
        print(
            f"Retail SKU {sample['sku']}: orders=1+4, "
            f"initial stock=(primary 4, backup 1)"
        )
        for row in demo["methods"]:
            stock = json.dumps(row["final_stock"], separators=(",", ":"))
            violations = "N/A" if row["violations"] is None else row["violations"]
            print(
                f"{row['name']}: {row['outcome']} | 履约 {row['fulfilled']}/2 | "
                f"库存 {stock} | 违例 {violations} | 查询 {row['queries']}"
            )
            print(f"  {row['explanation']}")
        print(demo["conclusion"])
        return
    print(json.dumps(demo, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare conflict handling on one UCI Retail window")
    parser.add_argument("--compact", action="store_true", help="Print one presentation-friendly example")
    args = parser.parse_args()
    if not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("DEEPSEEK_API_KEY is required for the Retail LLM demo")
    asyncio.run(main(args.compact))
