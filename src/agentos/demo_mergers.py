"""Run deterministic examples for the three built-in merge strategies."""

from __future__ import annotations

import asyncio
import json

from .coordinator import CommitCoordinator, Constraint, Merger
from .mergers import DictPathMerger, PythonASTMerger, QuotaMerger, nonnegative
from .models import JSONValue
from .store import MemoryStore


async def example(
    name: str, initial: JSONValue, left: JSONValue, right: JSONValue, merger: Merger,
    constraints: tuple[Constraint, ...] = (), *, increment: bool = False,
) -> dict:
    coordinator = CommitCoordinator(
        MemoryStore({"value": initial}), merger=merger, constraints=constraints,
    )
    first, second = await asyncio.gather(coordinator.begin(), coordinator.begin())
    for tracker, value in ((first, left), (second, right)):
        if increment:
            tracker.add("value", value)
        else:
            tracker.set("value", value)
    # Both proposals share version zero; order only makes the output reproducible.
    results = [await coordinator.commit(first), await coordinator.commit(second)]
    snapshot = await coordinator.snapshot()
    return {
        "scenario": name,
        "statuses": [result.status for result in results],
        "reason": results[-1].conflict.reason if results[-1].conflict else None,
        "state": snapshot.state,
        "versions": snapshot.versions,
    }


async def main() -> None:
    source = "def first():\n    return 1\n\ndef second():\n    return 2\n"
    examples = [
        await example("quota_merge", 100, -40, -30, QuotaMerger(),
                      (nonnegative("value"),), increment=True),
        await example("quota_rejected", 100, -60, -50, QuotaMerger(),
                      (nonnegative("value"),), increment=True),
        await split_inventory_example(reject=False),
        await split_inventory_example(reject=True),
        await example("json_paths", {"x": 1, "y": 1}, {"x": 2, "y": 1},
                      {"x": 1, "y": 2}, DictPathMerger()),
        await example("python_definitions", source, source.replace("return 1", "return 10"),
                      source.replace("return 2", "return 20"), PythonASTMerger()),
    ]
    print(json.dumps(examples, indent=2, ensure_ascii=False))


async def split_inventory_example(*, reject: bool) -> dict:
    """Keep a two-warehouse allocation atomic on both success and rejection."""
    coordinator = CommitCoordinator(
        MemoryStore({"primary": 10, "backup": 8}), merger=QuotaMerger(),
        constraints=[nonnegative("primary", "backup")],
    )
    first, second = await asyncio.gather(coordinator.begin(), coordinator.begin())
    first.add("primary", -2)
    first.add("backup", -5 if reject else -1)
    second.add("primary", -3)
    second.add("backup", -4 if reject else -2)
    results = [await coordinator.commit(first), await coordinator.commit(second)]
    snapshot = await coordinator.snapshot()
    return {
        "scenario": "split_inventory_rejected" if reject else "split_inventory_merge",
        "statuses": [result.status for result in results],
        "reason": results[-1].conflict.reason if results[-1].conflict else None,
        "state": snapshot.state,
        "versions": snapshot.versions,
    }


if __name__ == "__main__":
    asyncio.run(main())
