"""Scenario 1: paired factorial contention microbenchmark over shared quota slots.

Controlled microbenchmark manipulating concurrency scale N and inference latency delay.
Supports two structured suites:
- main (5-level protocol comparison):
  langgraph_last_value, langgraph_reducer, two_pl, full_rerun, local_repair
- ablation (2x2 orthogonal merger x recovery design + merge_only):
  full_rerun, repair_only, merge_plus_rerun, local_repair, merge_only
"""

import argparse
import asyncio
import json
import random
import tempfile
import time
from dataclasses import asdict
from importlib.metadata import version
from operator import add
from pathlib import Path
from typing import Annotated, TypedDict

import langgraph.graph as graph_module
from langchain_core.messages import HumanMessage
from langgraph.errors import InvalidUpdateError
from langgraph.graph import END, START, StateGraph

from agentos import (
    CommitCoordinator, Intent, QuotaMerger, RecoveryPolicy, RepairAnswer, RecordWrite, SQLiteStore,
    concurrent_node, current_attempt, merge_commit_records, nonnegative,
)
from benchmarks.stats import build_hypothesis_tests, descriptive_stats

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
_NATIVE_ARMS = ("langgraph_last_value", "langgraph_reducer")


class Slots(TypedDict):
    commits: Annotated[list[dict], merge_commit_records]


def _make_native_schema(slot_names: list[str], reducer: bool):
    fields: dict[str, object] = {"plans": Annotated[list[dict], add], "accepted": bool}
    for name in slot_names:
        fields[name] = Annotated[int, add] if reducer else int
    return TypedDict("NativeSlotsState", fields)


def build_workload(
    seed: int, size: int, trial: int, slots: int, hotspot: float, max_delta: int, split: bool = False,
) -> list[tuple[str, int]]:
    rng = random.Random(f"{seed}/{size}/{trial}")
    cold = max(slots - 1, 1)
    ops = []
    for _ in range(size):
        if split:
            target = "slot_0"
        else:
            target = "slot_0" if rng.random() < hotspot else f"slot_{1 + rng.randrange(cold)}"
        ops.append((target, rng.randint(1, max_delta)))
    return ops


def initial_slots(ops: list[tuple[str, int]], slots: int, max_delta: int, ratio: float, split: bool = False) -> dict[str, int]:
    state = {f"slot_{index}": max_delta * len(ops) * 2 for index in range(slots)}
    if split:
        demand = sum(delta for _, delta in ops)
        state["slot_0"] = int(demand * ratio)
        state["slot_1"] = demand - state["slot_0"]
    else:
        hot_demand = sum(delta for target, delta in ops if target == "slot_0")
        state["slot_0"] = int(hot_demand * ratio)
    return state


def split_plan(delta: int, primary: int, backup: int) -> dict[str, int] | None:
    if primary + backup < delta:
        return None
    from_primary = min(primary, delta)
    return {"slot_0": from_primary, "slot_1": delta - from_primary}


async def run_native_trial(arm: str, size: int, trial: int, ops: list[tuple[str, int]], initial: dict[str, int], delay: float, split: bool) -> dict:
    """Run unmodified LangGraph default LastValue or Annotated[int, add] channels."""
    schema = _make_native_schema(list(initial), reducer=(arm == "langgraph_reducer"))
    graph = StateGraph(schema)
    simultaneous = asyncio.Barrier(size)

    def make_branch(index: int, target: str, delta: int):
        async def body(state):
            snapshot = {k: state[k] for k in initial}
            await simultaneous.wait()
            await asyncio.sleep(delay)
            if split:
                plan = split_plan(delta, snapshot["slot_0"], snapshot["slot_1"])
                deductions = {k: amt for k, amt in (plan or {}).items() if amt > 0}
            else:
                amount = min(delta, snapshot[target])
                deductions = {target: amount} if amount > 0 else {}
            record = {"agent": index, "deducted": sum(deductions.values())}
            if arm == "langgraph_reducer":
                return {**{k: -amt for k, amt in deductions.items()}, "plans": [record]}
            return {**{k: snapshot[k] - amt for k, amt in deductions.items()}, "plans": [record]}

        body.__name__ = f"agent_{index:02}"
        return body

    for index, (target, delta) in enumerate(ops):
        name = f"agent_{index:02}"
        graph.add_node(name, make_branch(index, target, delta))
        graph.add_edge(START, name)
        graph.add_edge(name, "validate" if arm == "langgraph_reducer" else END)
    if arm == "langgraph_reducer":
        def validate(state):
            if all(state[key] >= 0 for key in initial):
                return {"accepted": True}
            return {
                **{key: initial[key] - state[key] for key in initial},
                "accepted": False,
            }

        graph.add_node("validate", validate)
        graph.add_edge("validate", END)

    compiled = graph.compile()
    start = time.perf_counter()
    try:
        output = await asyncio.wait_for(compiled.ainvoke({**initial, "plans": []}), timeout=120)
    except InvalidUpdateError as exc:
        elapsed = (time.perf_counter() - start) * 1000
        return {
            "arm": arm, "agents": size, "trial": trial, "elapsed_ms": elapsed,
            "workload": "split" if split else "quota",
            "status": "error", "graph_errors": 1, "error_type": type(exc).__name__,
            "accepted": False, "constraint_rejections": 0,
            "fulfilled": 0, "offered": size, "violations": None,
            "hard_conflicts": 0, "merged": 0, "retries": 0,
            "extra_inference_ms": 0.0, "recoveries": 0, "recovery_ms": [],
            "commit_metrics": None,
        }
    elapsed = (time.perf_counter() - start) * 1000
    final = {k: output[k] for k in initial}
    accepted = output.get("accepted", True)
    fulfilled = sum(1 for item in output["plans"] if accepted and item["deducted"] > 0)
    deducted = sum(item["deducted"] for item in output["plans"]) if accepted else 0
    violations = int(min(final.values()) < 0 or sum(final.values()) != sum(initial.values()) - deducted)
    return {
        "arm": arm, "agents": size, "trial": trial, "elapsed_ms": elapsed,
        "workload": "split" if split else "quota",
        "status": "completed" if accepted else "rejected", "graph_errors": 0, "error_type": None,
        "accepted": accepted, "constraint_rejections": int(not accepted),
        "fulfilled": fulfilled, "offered": size, "violations": violations,
        "hard_conflicts": 0, "merged": 0, "retries": 0,
        "extra_inference_ms": 0.0, "recoveries": 0, "recovery_ms": [],
        "commit_metrics": None,
    }


async def run_trial(
    path: Path, arm: str, size: int, trial: int, ops: list[tuple[str, int]],
    initial: dict[str, int], delay: float, retries: int, split: bool = False,
) -> dict:
    if arm in _NATIVE_ARMS:
        return await run_native_trial(arm, size, trial, ops, initial, delay, split)

    scope = f"{arm}/{size}/{trial}" + ("/split" if split else "")
    use_merger = arm in ("merge_only", "merge_plus_rerun", "local_repair")
    use_repairer = arm in ("repair_only", "local_repair")
    store = await SQLiteStore.open(path, scope, initial)
    coordinator = CommitCoordinator(
        store,
        constraints=[nonnegative(*initial)],
        merger=QuotaMerger() if use_merger else None,
    )
    serial = asyncio.Lock()
    simultaneous = asyncio.Barrier(size)
    amounts: dict[int, int] = {}
    statuses: dict[int, str] = {}
    rerun_retries: dict[int, int] = {}
    rerun_recovery_ms: list[float] = []
    rerun_merged = 0
    graph = StateGraph(Slots)

    def make_two_pl(index: int, target: str, delta: int):
        async def body(state):
            async with serial:
                tracker = await coordinator.begin()
                if split:
                    plan = split_plan(delta, tracker["slot_0"], tracker["slot_1"])
                    await asyncio.sleep(delay)
                    if plan is None:
                        amounts[index] = 0
                        return
                    for key, amount in plan.items():
                        if amount:
                            tracker.add(key, -amount)
                    result = await coordinator.commit(tracker)
                    amounts[index] = delta if result.ok else 0
                else:
                    value = tracker[target]
                    await asyncio.sleep(delay)
                    amount = min(delta, value)
                    if amount > 0:
                        tracker.add(target, -amount)
                        result = await coordinator.commit(tracker)
                        amounts[index] = amount if result.ok else 0
                    else:
                        amounts[index] = 0
        body.__name__ = f"agent_{index:02}"
        return body

    def make_rerun(index: int, target: str, delta: int):
        async def body(state):
            nonlocal rerun_merged
            conflict_started: float | None = None
            for retry in range(retries + 1):
                tracker = await coordinator.begin()
                if split:
                    plan = split_plan(delta, tracker["slot_0"], tracker["slot_1"])
                    if retry == 0:
                        await simultaneous.wait()
                    await asyncio.sleep(delay)
                    if plan is None:
                        rerun_retries[index] = retry
                        amounts[index] = 0
                        if conflict_started is not None:
                            rerun_recovery_ms.append((time.perf_counter() - conflict_started) * 1000)
                        return
                    for key, amount in plan.items():
                        if amount:
                            tracker.add(key, -amount)
                    proposed_amount = delta
                else:
                    value = tracker[target]
                    if retry == 0:
                        await simultaneous.wait()
                    await asyncio.sleep(delay)
                    amount = min(delta, value)
                    if amount <= 0:
                        rerun_retries[index] = retry
                        amounts[index] = 0
                        if conflict_started is not None:
                            rerun_recovery_ms.append((time.perf_counter() - conflict_started) * 1000)
                        return
                    tracker.add(target, -amount)
                    proposed_amount = amount
                result = await coordinator.commit(tracker)
                if result.ok:
                    rerun_retries[index] = retry
                    amounts[index] = proposed_amount
                    if result.status == "merged":
                        rerun_merged += 1
                    if conflict_started is not None:
                        rerun_recovery_ms.append((time.perf_counter() - conflict_started) * 1000)
                    return
                if conflict_started is None:
                    conflict_started = time.perf_counter()
            rerun_retries[index] = retries
            amounts[index] = 0
            if conflict_started is not None:
                rerun_recovery_ms.append((time.perf_counter() - conflict_started) * 1000)
        body.__name__ = f"agent_{index:02}"
        return body

    def make_merge_only(index: int, target: str, delta: int):
        async def body(state):
            tracker = await coordinator.begin()
            if split:
                plan = split_plan(delta, tracker["slot_0"], tracker["slot_1"])
                await simultaneous.wait()
                await asyncio.sleep(delay)
                for key, amount in (plan or {}).items():
                    if amount:
                        tracker.add(key, -amount)
            else:
                tracker[target]
                await simultaneous.wait()
                await asyncio.sleep(delay)
                tracker.add(target, -delta)
            result = await coordinator.commit(tracker)
            statuses[index] = result.status
            amounts[index] = delta if result.ok else 0
        body.__name__ = f"agent_{index:02}"
        return body

    def make_repairer(index: int, target: str, delta: int):
        first_attempt = True

        def stage(attempt):
            fields = ("slot_0", "slot_1") if split else (target,)
            attempt.stage(
                "deduction",
                lambda before, after: RecordWrite(
                    "deductions", str(index),
                    {key: before.state[key] - after.state[key] for key in fields},
                ),
            )

        async def body(state):
            nonlocal first_attempt
            attempt = current_attempt()
            if split:
                primary, backup = attempt.tracker["slot_0"], attempt.tracker["slot_1"]
                if first_attempt:
                    first_attempt = False
                    await simultaneous.wait()
                await asyncio.sleep(delay)
                plan = split_plan(delta, primary, backup)
                attempt.remember(
                    [HumanMessage(content=f"Allocate {delta} across slot_0={primary} and slot_1={backup}.")],
                    plan,
                )
                for key, amount in (plan or {}).items():
                    if amount:
                        attempt.tracker.add(key, -amount)
            else:
                value = attempt.tracker[target]
                if first_attempt:
                    first_attempt = False
                    await simultaneous.wait()
                await asyncio.sleep(delay)
                attempt.remember(
                    [HumanMessage(content=f"Reserve {delta} from {target}; observed {value}.")],
                    {"amount": delta},
                )
                attempt.tracker.add(target, -delta)
            stage(attempt)

        async def repair(request):
            current = request.current
            if split:
                return RepairAnswer(split_plan(delta, current["slot_0"], current["slot_1"]))
            cur = current.get(target)
            amount = min(delta, cur) if type(cur) in (int, float) else 0
            return RepairAnswer({"amount": amount}) if amount > 0 else RepairAnswer(None)

        async def apply(attempt, plan):
            if split:
                for key, amount in plan.items():
                    if amount:
                        attempt.tracker.add(key, -amount)
            else:
                attempt.tracker.add(target, -plan["amount"])
            stage(attempt)

        policy = RecoveryPolicy(
            lambda state: Intent(f"agent_{index}", {"delta": delta, "slot": target}),
            repair,
            apply,
        )
        body.__name__ = f"agent_{index:02}"
        return concurrent_node(coordinator, recovery=policy)(body)

    for index, (target, delta) in enumerate(ops):
        if arm == "two_pl":
            node = make_two_pl(index, target, delta)
        elif arm in ("full_rerun", "merge_plus_rerun"):
            node = make_rerun(index, target, delta)
        elif arm == "merge_only":
            node = make_merge_only(index, target, delta)
        else:
            node = make_repairer(index, target, delta)
        name = f"agent_{index:02}"
        graph.add_node(name, node)
        graph.add_edge(START, name)
        graph.add_edge(name, END)

    start = time.perf_counter()
    output = await asyncio.wait_for(graph.compile().ainvoke({"commits": []}), timeout=180)
    elapsed = (time.perf_counter() - start) * 1000
    commits = output["commits"]
    final = (await store.snapshot()).state

    if use_repairer:
        fulfilled = sum(1 for entry in commits if entry["status"] in {"committed", "merged"})
        hard_conflicts = sum(1 for entry in commits if "initial_attempt" in entry)
        merged = sum(1 for entry in commits if entry["status"] == "merged")
        recovery_ms = [entry["recovery"]["duration_ms"] for entry in commits if "initial_attempt" in entry]
        retries_spent = 0
        repair_attempts = sum(entry["recovery"]["attempts"] for entry in commits if "initial_attempt" in entry)
        serial_fallbacks = sum(entry["recovery"]["fallback"] for entry in commits if "initial_attempt" in entry)
        records = [await store.record("deductions", str(index)) for index in range(size)]
        deducted = sum(sum(record.values()) for record in records if record is not None)
    else:
        fulfilled = sum(1 for amount in amounts.values() if amount > 0)
        retries_spent = sum(rerun_retries.values())
        repair_attempts = serial_fallbacks = 0
        if arm == "merge_only":
            merged = sum(1 for st in statuses.values() if st == "merged")
            hard_conflicts = sum(1 for st in statuses.values() if st == "conflict")
            recovery_ms = []
        elif arm in ("full_rerun", "merge_plus_rerun"):
            merged = rerun_merged
            hard_conflicts = len(rerun_recovery_ms)
            recovery_ms = rerun_recovery_ms
        else:
            merged = 0
            hard_conflicts = 0
            recovery_ms = []
        deducted = sum(amounts.values())
    violations = int(
        min(final.values()) < 0 or sum(final.values()) != sum(initial.values()) - deducted
    )

    return {
        "arm": arm, "agents": size, "trial": trial, "elapsed_ms": elapsed,
        "workload": "split" if split else "quota",
        "status": "completed", "graph_errors": 0, "error_type": None,
        "accepted": True, "constraint_rejections": 0,
        "fulfilled": fulfilled, "offered": size, "violations": violations,
        "hard_conflicts": hard_conflicts, "merged": merged, "retries": retries_spent,
        "repair_attempts": repair_attempts, "serial_fallbacks": serial_fallbacks,
        "deducted": deducted,
        "extra_inference_ms": retries_spent * delay * 1000,
        "recoveries": len(recovery_ms), "recovery_ms": recovery_ms,
        "commit_metrics": asdict(coordinator.metrics()),
    }


def summary(results: list[dict]) -> dict:
    groups: dict[tuple[str, int], list[dict]] = {}
    for row in results:
        groups.setdefault((row["arm"], row["agents"]), []).append(row)
    report = {}
    for (arm, size), rows in sorted(groups.items()):
        trials = len(rows)
        fulfilled = sum(row["fulfilled"] for row in rows)
        offered = sum(row["offered"] for row in rows)
        graph_errors = sum(row["graph_errors"] for row in rows)
        violation_checks = sum(row["violations"] is not None for row in rows)
        violations = sum(row["violations"] or 0 for row in rows)
        merged = sum(row["merged"] for row in rows)
        hard_conflicts = sum(row["hard_conflicts"] for row in rows)
        total_conflicts = merged + hard_conflicts
        times = [row["elapsed_ms"] for row in rows]
        recovery = [value for row in rows for value in row["recovery_ms"]]
        report[f"{arm}/{size}"] = {
            "trials": trials,
            "fulfilled": fulfilled,
            "offered": offered,
            "completion_rate": fulfilled / offered if offered else 0.0,
            "graph_errors": graph_errors,
            "crash_rate": graph_errors / trials if trials else 0.0,
            "constraint_rejections": sum(row.get("constraint_rejections", 0) for row in rows),
            "violations": violations,
            "violation_checks": violation_checks,
            "violation_rate": violations / violation_checks if violation_checks else None,
            "hard_conflicts": hard_conflicts,
            "merged": merged,
            "repair_attempts": sum(row.get("repair_attempts", 0) for row in rows),
            "serial_fallbacks": sum(row.get("serial_fallbacks", 0) for row in rows),
            "auto_merge_ratio": merged / total_conflicts if total_conflicts else None,
            "retries": sum(row["retries"] for row in rows),
            "extra_inference_ms": sum(row["extra_inference_ms"] for row in rows),
            "total_time_ms": descriptive_stats(times),
            "repair_time_ms": descriptive_stats(recovery),
            "agents_per_second": fulfilled * 1000 / sum(times),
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
    arms = resolve_arms(args.suite, args.arms)
    rng = random.Random(args.seed)
    results = []
    with tempfile.TemporaryDirectory(prefix="agentos-contention-") as directory:
        path = Path(directory) / "contention.db"
        for size in args.agents:
            for trial in range(args.trials):
                ops = build_workload(
                    args.seed, size, trial, args.slots, args.hotspot, args.max_delta, args.split,
                )
                initial = initial_slots(ops, args.slots, args.max_delta, args.capacity_ratio, args.split)
                ordered = list(arms)
                rng.shuffle(ordered)
                for arm in ordered:
                    results.append(await run_trial(
                        path, arm, size, trial, ops, initial, args.delay, args.retries, args.split,
                    ))
    report = {
        "scenario": "contention",
        "suite": args.suite,
        "arms": list(arms),
        "seed": args.seed,
        "langgraph_version": version("langgraph"),
        "langgraph_graph_module": graph_module.__file__,
        "slots": args.slots,
        "workload": "split" if args.split else "quota",
        "synthetic_inference_delay_seconds": args.delay,
        "hotspot_probability": args.hotspot,
        "max_delta": args.max_delta,
        "hot_capacity_ratio": args.capacity_ratio,
        "full_rerun_max_retries": args.retries,
        "results": results,
        "summary": summary(results),
        "hypothesis_tests": build_hypothesis_tests(
            results,
            unit_key="trial",
            group_key="agents",
            rerun_arm="full_rerun",
            include_tokens=False,
            include_queries=False,
        ),
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--slots", type=int, default=10)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument("--hotspot", type=float, default=0.6)
    parser.add_argument("--max-delta", type=int, default=5)
    parser.add_argument("--capacity-ratio", type=float, default=0.6)
    parser.add_argument("--split", action="store_true", help="Allocation workload across primary/backup slots")
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--suite", choices=("main", "ablation", "all"), default="main")
    parser.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        not args.agents or min(args.agents) < 2 or args.slots < 2 or args.trials < 1
        or args.delay < 0 or not 0 <= args.hotspot <= 1 or args.max_delta < 1
        or not 0 < args.capacity_ratio <= 1 or args.retries < 0
    ):
        parser.error("invalid numeric arguments")
    asyncio.run(main(args))
