"""Scenario 1: paired contention microbenchmark over shared quota slots.

N agents concurrently deduct from ten shared numeric slots. A hotspot knob
steers agents towards slot_0, whose capacity is set below the total demand so
that constraint conflicts are guaranteed. Five execution strategies run the
identical seeded workload:

- native: unprotected read-modify-write on a shared dict (no version checks)
- two_pl: pessimistic lock held across read, inference delay and commit
- naive_occ: optimistic commit, full node rerun on any version conflict
- merge_only: deterministic QuotaMerger ablation without repair
- local_repair: full AgentOS pipeline (merge, then context-preserving repair)
"""

import argparse
import asyncio
import json
import random
import statistics
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from agentos import (
    CommitCoordinator, Intent, QuotaMerger, RecoveryPolicy, RepairAnswer, SQLiteStore,
    concurrent_node, current_attempt, merge_commit_records, nonnegative,
)

ARMS = ("native", "two_pl", "naive_occ", "merge_only", "local_repair")


class Slots(TypedDict):
    commits: Annotated[list[dict], merge_commit_records]


def build_workload(seed: int, size: int, trial: int, slots: int, hotspot: float, max_delta: int, split: bool = False) -> list:
    rng = random.Random(f"{seed}/{size}/{trial}")
    cold = max(slots - 1, 1)
    ops = []
    for _ in range(size):
        if split:
            # Every agent allocates its delta across slot_0 (preferred) and slot_1 (backup).
            target = "slot_0"
        else:
            target = "slot_0" if rng.random() < hotspot else f"slot_{1 + rng.randrange(cold)}"
        ops.append((target, rng.randint(1, max_delta)))
    return ops


def initial_slots(ops: list, slots: int, max_delta: int, ratio: float, split: bool = False) -> dict:
    state = {f"slot_{index}": max_delta * len(ops) * 2 for index in range(slots)}
    if split:
        # Total stock exactly covers total demand; the preferred slot holds only a share.
        demand = sum(delta for _, delta in ops)
        state["slot_0"] = int(demand * ratio)
        state["slot_1"] = demand - state["slot_0"]
    else:
        hot_demand = sum(delta for target, delta in ops if target == "slot_0")
        state["slot_0"] = int(hot_demand * ratio)
    return state


def split_plan(delta: int, primary: int, backup: int) -> dict | None:
    """Allocate a delta across the preferred and backup slot, like the retail allocation."""
    if primary + backup < delta:
        return None
    from_primary = min(primary, delta)
    return {"slot_0": from_primary, "slot_1": delta - from_primary}


async def run_trial(path, arm, size, trial, ops, initial, delay, retries, split=False):
    scope = f"{arm}/{size}/{trial}" + ("/split" if split else "")
    amounts = {}
    statuses = {}
    stock = dict(initial)  # native arm only
    serial = asyncio.Lock()  # two_pl arm only
    store = coordinator = None
    if arm != "native":
        store = await SQLiteStore.open(path, scope, initial)
        merger = QuotaMerger() if arm in ("merge_only", "local_repair") else None
        coordinator = CommitCoordinator(store, constraints=[nonnegative(*initial)], merger=merger)
    graph = StateGraph(Slots)

    def make_native(index, target, delta):
        async def body(state):
            value = stock[target]
            await asyncio.sleep(delay)
            amount = min(delta, value)
            stock[target] = value - amount  # last writer wins: earlier updates are lost
            amounts[index] = amount
        body.__name__ = f"agent_{index}"
        return body

    def make_two_pl(index, target, delta):
        async def body(state):
            async with serial:
                tracker = await coordinator.begin()
                value = tracker[target]
                await asyncio.sleep(delay)
                amount = min(delta, value)
                if amount > 0:
                    tracker.add(target, -amount)
                    result = await coordinator.commit(tracker)
                    amounts[index] = amount if result.ok else 0
                else:
                    amounts[index] = 0
        body.__name__ = f"agent_{index}"
        return body

    def make_naive_occ(index, target, delta):
        async def body(state):
            for retry in range(retries + 1):
                tracker = await coordinator.begin()
                value = tracker[target]
                await asyncio.sleep(delay)
                amount = min(delta, value)
                if amount <= 0:
                    naive_attempts[index] = retry
                    amounts[index] = 0
                    return
                tracker.add(target, -amount)
                result = await coordinator.commit(tracker)
                if result.ok:
                    naive_attempts[index] = retry
                    amounts[index] = amount
                    return
            naive_attempts[index] = retries
            amounts[index] = 0

        body.__name__ = f"agent_{index}"
        return body

    def make_merge_only(index, target, delta):
        async def body(state):
            tracker = await coordinator.begin()
            tracker[target]
            await asyncio.sleep(delay)
            tracker.add(target, -delta)  # full proposal: conflict means failure without repair
            result = await coordinator.commit(tracker)
            statuses[index] = result.status
            amounts[index] = delta if result.ok else 0

        body.__name__ = f"agent_{index}"
        return body

    def make_local_repair(index, target, delta):
        async def body(state):
            attempt = current_attempt()
            value = attempt.tracker[target]
            await asyncio.sleep(delay)
            attempt.remember(
                [HumanMessage(content=f"Reserve {delta} from {target}; observed {value}.")],
                {"amount": delta},
            )
            attempt.tracker.add(target, -delta)

        async def repair(request):
            current = request.current.get(target)
            amount = min(delta, current) if type(current) in (int, float) else 0
            if amount <= 0:
                return RepairAnswer(None)
            return RepairAnswer({"amount": amount})

        async def apply(attempt, plan):
            attempt.tracker.add(target, -plan["amount"])

        policy = RecoveryPolicy(
            lambda state: Intent(f"agent_{index}", {"delta": delta, "slot": target}),
            repair, apply,
        )
        body.__name__ = f"agent_{index}"
        return concurrent_node(coordinator, recovery=policy)(body)

    def make_native_split(index, target, delta):
        async def body(state):
            snapshot = dict(stock)
            await asyncio.sleep(delay)
            plan = split_plan(delta, snapshot["slot_0"], snapshot["slot_1"])
            for key, amount in plan.items():
                stock[key] = snapshot[key] - amount  # stale split: last writer wins
            amounts[index] = delta
        body.__name__ = f"agent_{index}"
        return body

    def make_two_pl_split(index, target, delta):
        async def body(state):
            async with serial:
                tracker = await coordinator.begin()
                plan = split_plan(delta, tracker["slot_0"], tracker["slot_1"])
                await asyncio.sleep(delay)
                for key, amount in plan.items():
                    if amount:
                        tracker.add(key, -amount)
                result = await coordinator.commit(tracker)
                amounts[index] = delta if result.ok else 0
        body.__name__ = f"agent_{index}"
        return body

    def make_naive_split(index, target, delta):
        async def body(state):
            for retry in range(retries + 1):
                tracker = await coordinator.begin()
                plan = split_plan(delta, tracker["slot_0"], tracker["slot_1"])
                await asyncio.sleep(delay)
                for key, amount in plan.items():
                    if amount:
                        tracker.add(key, -amount)
                result = await coordinator.commit(tracker)
                if result.ok:
                    naive_attempts[index] = retry
                    amounts[index] = delta
                    return
            naive_attempts[index] = retries
            amounts[index] = 0
        body.__name__ = f"agent_{index}"
        return body

    def make_merge_only_split(index, target, delta):
        async def body(state):
            tracker = await coordinator.begin()
            plan = split_plan(delta, tracker["slot_0"], tracker["slot_1"])
            await asyncio.sleep(delay)
            for key, amount in plan.items():
                if amount:
                    tracker.add(key, -amount)
            result = await coordinator.commit(tracker)
            statuses[index] = result.status
            amounts[index] = delta if result.ok else 0
        body.__name__ = f"agent_{index}"
        return body

    def make_local_repair_split(index, target, delta):
        async def body(state):
            attempt = current_attempt()
            primary, backup = attempt.tracker["slot_0"], attempt.tracker["slot_1"]
            await asyncio.sleep(delay)
            plan = split_plan(delta, primary, backup)
            attempt.remember(
                [HumanMessage(content=f"Allocate {delta} across slot_0={primary} and slot_1={backup}.")],
                plan,
            )
            for key, amount in plan.items():
                if amount:
                    attempt.tracker.add(key, -amount)

        async def repair(request):
            current = request.current
            return RepairAnswer(split_plan(delta, current["slot_0"], current["slot_1"]))

        async def apply(attempt, plan):
            for key, amount in plan.items():
                if amount:
                    attempt.tracker.add(key, -amount)

        policy = RecoveryPolicy(
            lambda state: Intent(f"agent_{index}", {"delta": delta}), repair, apply,
        )
        body.__name__ = f"agent_{index}"
        return concurrent_node(coordinator, recovery=policy)(body)

    quota_factories = {
        "native": make_native, "two_pl": make_two_pl, "naive_occ": make_naive_occ,
        "merge_only": make_merge_only, "local_repair": make_local_repair,
    }
    split_factories = {
        "native": make_native_split, "two_pl": make_two_pl_split, "naive_occ": make_naive_split,
        "merge_only": make_merge_only_split, "local_repair": make_local_repair_split,
    }
    factories = split_factories if split else quota_factories
    naive_attempts = {}
    for index, (target, delta) in enumerate(ops):
        node = factories[arm](index, target, delta)
        graph.add_node(f"agent_{index:02}", node)
        graph.add_edge(START, f"agent_{index:02}")
        graph.add_edge(f"agent_{index:02}", END)
    start = time.perf_counter()
    output = await asyncio.wait_for(graph.compile().ainvoke({"commits": []}), timeout=120)
    elapsed = (time.perf_counter() - start) * 1000

    commits = output["commits"]
    fulfilled = conflicts = merged = retries_spent = 0
    recovery_ms = []
    if arm == "local_repair":
        fulfilled = sum(1 for entry in commits if entry["status"] in {"committed", "merged"})
        conflicts = sum(1 for entry in commits if "initial_attempt" in entry)
        merged = sum(1 for entry in commits if entry["status"] == "merged")
        recovery_ms = [
            entry["recovery"]["duration_ms"] for entry in commits if "initial_attempt" in entry
        ]
        final = (await store.snapshot()).state
        violations = int(min(final.values()) < 0)
    else:
        fulfilled = sum(1 for amount in amounts.values() if amount > 0)
        merged = sum(1 for status in statuses.values() if status == "merged")
        final = stock if arm == "native" else (await store.snapshot()).state
        retries_spent = sum(naive_attempts.values())
        if arm == "merge_only":
            conflicts = sum(1 for status in statuses.values() if status == "conflict")
        else:
            conflicts = retries_spent
        deducted = sum(amounts.values())
        violations = int(
            min(final.values()) < 0 or sum(final.values()) != sum(initial.values()) - deducted
        )
    return {
        "arm": arm, "agents": size, "trial": trial, "elapsed_ms": elapsed,
        "workload": "split" if split else "quota",
        "fulfilled": fulfilled, "offered": size, "violations": violations,
        "conflicts": conflicts, "merged": merged, "retries": retries_spent,
        "extra_inference_ms": retries_spent * delay * 1000,
        "recoveries": len(recovery_ms), "recovery_ms": recovery_ms,
        "commit_metrics": asdict(coordinator.metrics()) if coordinator is not None else None,
    }


def summary(results):
    groups = {}
    for row in results:
        groups.setdefault((row["arm"], row["agents"]), []).append(row)
    report = {}
    for (arm, size), rows in sorted(groups.items()):
        times = sorted(row["elapsed_ms"] for row in rows)
        recovery = [value for row in rows for value in row["recovery_ms"]]
        report[f"{arm}/{size}"] = {
            "trials": len(rows),
            "fulfilled": sum(row["fulfilled"] for row in rows),
            "offered": sum(row["offered"] for row in rows),
            "violations": sum(row["violations"] for row in rows),
            "conflicts": sum(row["conflicts"] for row in rows),
            "merged": sum(row["merged"] for row in rows),
            "retries": sum(row["retries"] for row in rows),
            "extra_inference_ms": sum(row["extra_inference_ms"] for row in rows),
            "recoveries": sum(row["recoveries"] for row in rows),
            "median_recovery_ms": statistics.median(recovery) if recovery else None,
            "p50_ms": times[len(times) // 2],
            "p95_ms": times[-1 - (len(times) // 20)],
            "agents_per_second": sum(row["fulfilled"] for row in rows) * 1000 / sum(times),
        }
    return report


async def main(args):
    results = []
    with tempfile.TemporaryDirectory(prefix="agentos-contention-") as directory:
        path = Path(directory) / "contention.db"
        for size in args.agents:
            for trial in range(args.trials):
                ops = build_workload(
                    args.seed, size, trial, args.slots, args.hotspot, args.max_delta, args.split,
                )
                initial = initial_slots(ops, args.slots, args.max_delta, args.capacity_ratio, args.split)
                for arm in ARMS:
                    results.append(await run_trial(
                        path, arm, size, trial, ops, initial, args.delay, args.retries, args.split,
                    ))
    report = {
        "scenario": "contention",
        "arms": list(ARMS),
        "seed": args.seed,
        "slots": args.slots,
        "workload": "split" if args.split else "quota",
        "synthetic_inference_delay_seconds": args.delay,
        "hotspot_probability": args.hotspot,
        "max_delta": args.max_delta,
        "hot_capacity_ratio": args.capacity_ratio,
        "naive_occ_max_retries": args.retries,
        "results": results,
        "summary": summary(results),
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--slots", type=int, default=10)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--delay", type=float, default=0.005)
    parser.add_argument("--hotspot", type=float, default=0.6)
    parser.add_argument("--max-delta", type=int, default=5)
    parser.add_argument("--capacity-ratio", type=float, default=0.6)
    parser.add_argument("--split", action="store_true", help="Allocation workload: every agent splits its delta across a preferred and a backup slot")
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        not args.agents or min(args.agents) < 1 or args.slots < 2 or args.trials < 1
        or args.delay < 0 or not 0 <= args.hotspot <= 1 or args.max_delta < 1
        or not 0 < args.capacity_ratio <= 1 or args.retries < 0
    ):
        parser.error("invalid numeric arguments")
    asyncio.run(main(args))
