from __future__ import annotations

import asyncio
import json
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .coordinator import CommitCoordinator
from .langgraph import concurrent_node
from .models import State
from .store import MemoryStore
from .tracker import current_tracker


class BudgetDemoState(TypedDict, total=False):
    commits: Annotated[list[dict[str, Any]], add]
    balance: int
    version: int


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


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_budget_demo()), indent=2))
