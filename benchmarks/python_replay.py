"""Scenario 3: 100% real-LLM paired factorial code-conflict benchmark (GitGoodBench Lite).

Replays real two-parent Python merge conflicts through LangGraph StateGraph.
Supports structured suites aligned with controlled factorial design:
- main (5-level protocol comparison):
  langgraph_last_value, langgraph_reducer, two_pl, whole_file, local_repair
- paired (head-to-head LLM repair scope comparison):
  local_repair, whole_file
- ablation (2x2 orthogonal merger x repair-scope design + merge_only):
  full_rerun, repair_only, whole_file, local_repair, merge_only
"""

import argparse
import ast
import asyncio
import csv
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import deque
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, TypedDict
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

import langgraph.graph as graph_module
from langgraph.errors import InvalidUpdateError
from langgraph.graph import END, START, StateGraph

from agentos import (
    CommitCoordinator, DeliveryWorker, Intent, ProposalRejected, RecoveryPolicy, RepairAnswer, SQLiteStore,
    concurrent_node, current_attempt, file_export, merge_python, python_validator,
)
from benchmarks.model import ModelBudget
from benchmarks.retail import GraphState
from benchmarks.stats import build_hypothesis_tests, descriptive_stats

_DATASET = "https://huggingface.co/datasets/JetBrains/git_good_bench"
_MARKERS = re.compile(
    r"^<{12} AGENTOS_CURRENT\n.*?^>{12} AGENTOS_PROPOSAL(?:\n|$)", re.MULTILINE | re.DOTALL
)
_MARKER_LINE = re.compile(r"^(?:<{12} AGENTOS_CURRENT|\|{12} AGENTOS_BASE|>{12} AGENTOS_PROPOSAL)$", re.MULTILINE)
_REPAIR_SECONDS = 120
_OUTPUT_TOKENS = 8192
_REGION_LIMIT = 16000
_PYTEST_SECONDS = 60

_NATIVE_ARMS = ("langgraph_last_value", "langgraph_reducer")
MAIN_ARMS = (
    "langgraph_last_value",
    "langgraph_reducer",
    "two_pl",
    "whole_file",
    "local_repair",
)
PAIRED_ARMS = ("local_repair", "whole_file")
ABLATION_ARMS = (
    "full_rerun",
    "repair_only",
    "whole_file",
    "local_repair",
    "merge_only",
)
ALL_ARMS = (
    "langgraph_last_value",
    "langgraph_reducer",
    "two_pl",
    "full_rerun",
    "repair_only",
    "whole_file",
    "merge_only",
    "local_repair",
)


def _last_write(_old: str, new: str) -> str:
    return new


class LastValueFileState(TypedDict):
    file: str


class ReducerFileState(TypedDict):
    file: Annotated[str, _last_write]


def fetch(url: str, cache: Path) -> bytes:
    path = cache / hashlib.sha256(url.encode()).hexdigest()
    if not path.exists():
        headers = {"User-Agent": "AgentOS-replay"}
        token = os.environ.get("GITHUB_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        with urlopen(Request(url, headers=headers), timeout=10) as response:
            data = response.read(2_000_001)
        if len(data) > 2_000_000:
            raise ValueError("Source exceeds replay size limit")
        path.write_bytes(data)
    return path.read_bytes()


def load_replay(row: dict, cache: Path) -> tuple[str, tuple[str, str, str, str]]:
    scenario = ast.literal_eval(row["scenario"])
    repo = row["name"]
    left, right = scenario["parents"]
    paths = [path for path in scenario["files_in_merge_conflict"] if path.endswith(".py")]
    if len(paths) != 1:
        raise ValueError("Pilot requires one conflicted Python file")
    path = paths[0]
    safe_repo = quote(repo, safe="/")
    comparison = fetch(
        f"https://api.github.com/repos/{safe_repo}/compare/{quote(left)}...{quote(right)}", cache
    )
    base = json.loads(comparison)["merge_base_commit"]["sha"]
    commits = (base, left, right, scenario["merge_commit_hash"])
    contents = tuple(
        fetch(
            f"https://raw.githubusercontent.com/{safe_repo}/{quote(commit)}/{quote(path, safe='/')}",
            cache,
        ).decode("utf-8")
        for commit in commits
    )
    return path, contents


def mark_conflicts(root: Path, base: str, current: str, proposal: str) -> str:
    paths = []
    for name, content in (("current", current), ("base", base), ("proposal", proposal)):
        path = root / name
        path.write_text(content, encoding="utf-8", newline="")
        paths.append(path)
    process = subprocess.run(
        ["git", "merge-file", "-p", "--diff3", "--marker-size=12",
         "-L", "AGENTOS_CURRENT", "-L", "AGENTOS_BASE", "-L", "AGENTOS_PROPOSAL", *paths],
        capture_output=True, timeout=10,
    )
    if not 0 <= process.returncode <= 127 or not process.stdout:
        raise ValueError("git merge-file could not build a code candidate")
    return process.stdout.decode("utf-8").replace("\r\n", "\n")


async def repair_blocks(marked: str, path: str, budget: ModelBudget) -> RepairAnswer:
    blocks = list(_MARKERS.finditer(marked))
    if not blocks:
        return RepairAnswer({"source": marked})
    batches = deque()
    batch = []
    length = 0
    for index, block in enumerate(blocks):
        previous = blocks[index - 1].end() if index else 0
        following = blocks[index + 1].start() if index + 1 < len(blocks) else len(marked)
        before = max(previous, block.start() - 160)
        after = min(following, block.end() + 160)
        region_size = after - before
        if region_size > _REGION_LIMIT:
            return RepairAnswer(None, failure="conflict_block_too_large", retryable=False)
        if length + region_size > _REGION_LIMIT:
            batches.append(batch)
            batch, length = [], 0
        batch.append({
            "block": index,
            "before": marked[before:block.start()],
            "conflict": block.group(),
            "after": marked[block.end():after],
        })
        length += region_size
    if batch:
        batches.append(batch)

    replacements = []
    while batches:
        if len(batches) > budget.requests_left:
            return RepairAnswer(None, failure="insufficient_batch_budget", retryable=False)
        regions = batches.popleft()
        prompt = (
            f"Resolve these Python merge conflicts in {path}. Preserve relevant edits and indentation. "
            'Return a JSON object {"replacements": ["replacement for first listed block", "..."]}. '
            "Resolve only each entry's conflict field. Use before and after for context. "
            f"Return replacements in the listed order without markers or context.\n{json.dumps(regions)}"
        )
        answer = await budget.request(prompt, _OUTPUT_TOKENS)
        if answer.failure == "model_output_truncated" and len(regions) > 1:
            middle = len(regions) // 2
            batches.appendleft(regions[middle:])
            batches.appendleft(regions[:middle])
            continue
        if answer.failure:
            if answer.retryable and answer.failure != "model_output_truncated" and len(batches) < budget.requests_left:
                batches.appendleft(regions)
                continue
            return RepairAnswer(None, failure=answer.failure, retryable=False)
        parts = answer.plan.get("replacements") if isinstance(answer.plan, dict) else None
        if not isinstance(parts, list) or len(parts) != len(regions) or not all(
            isinstance(part, str) and not _MARKER_LINE.search(part) for part in parts
        ):
            return RepairAnswer(None, failure="invalid_block_replacements", retryable=False)
        replacements.extend(parts)

    candidate = marked
    for block, part in reversed(list(zip(blocks, replacements, strict=True))):
        replacement = part.rstrip("\n") + "\n" if part else ""
        candidate = candidate[:block.start()] + replacement + candidate[block.end():]
    return RepairAnswer({"source": candidate})


async def _run_native_code_replay(
    case_id: str, path: str, contents: tuple[str, str, str, str], arm: str,
) -> dict:
    """Run unmodified LangGraph LastValue or overwrite-Reducer channel on concurrent code edits."""
    started = asyncio.get_running_loop().time()
    base, left, right, expected = contents
    both_proposed = asyncio.Barrier(2)
    schema = LastValueFileState if arm == "langgraph_last_value" else ReducerFileState
    graph = StateGraph(schema)

    def make_branch(name: str, source: str):
        async def change(state):
            _ = state["file"]
            await both_proposed.wait()
            return {"file": source}

        change.__name__ = name
        return change

    for name, content in (("left", left), ("right", right)):
        graph.add_node(name, make_branch(name, content))
        graph.add_edge(START, name)
        graph.add_edge(name, END)

    compiled = graph.compile()
    try:
        output = await asyncio.wait_for(compiled.ainvoke({"file": base}), timeout=30)
    except InvalidUpdateError as exc:
        elapsed = (asyncio.get_running_loop().time() - started) * 1000
        return {
            "id": case_id, "file": path, "arm": arm, "status": "error",
            "graph_errors": 1, "error_type": type(exc).__name__, "error": str(exc),
            "validation": "syntax",
            "model_calls": 0, "model_usage_unknown": 0, "truncations": 0,
            "input_tokens": 0, "output_tokens": 0, "tokens": 0, "cached_tokens": 0,
            "elapsed_ms": elapsed, "entered_recovery": False, "merged": 0, "hard_conflicts": 0,
            "violations": None, "conflict_reason": None, "recovery": {"duration_ms": 0.0},
            "publication_matches_committed_version": False, "matches_historical_merge_ast": False,
        }
    elapsed = (asyncio.get_running_loop().time() - started) * 1000
    actual = output["file"]
    # Overwrite reducer loses one branch whenever left != right (lost update violation).
    lost_update = actual.replace("\r\n", "\n") in {
        left.replace("\r\n", "\n"), right.replace("\r\n", "\n"),
    } and left.replace("\r\n", "\n") != right.replace("\r\n", "\n")
    try:
        actual_ast = ast.dump(ast.parse(actual))
        syntax_ok = True
    except SyntaxError:
        actual_ast = None
        syntax_ok = False
    matches_ast = syntax_ok and actual_ast == ast.dump(ast.parse(expected))
    violations = int((not syntax_ok) or lost_update)
    return {
        "id": case_id, "file": path, "arm": arm, "status": "completed",
        "graph_errors": 0, "error_type": None, "error": None,
        "validation": "syntax",
        "model_calls": 0, "model_usage_unknown": 0, "truncations": 0,
        "input_tokens": 0, "output_tokens": 0, "tokens": 0, "cached_tokens": 0,
        "elapsed_ms": elapsed, "entered_recovery": False, "merged": 0, "hard_conflicts": 0,
        "violations": violations, "conflict_reason": "lost_update" if lost_update else None,
        "recovery": {"duration_ms": 0.0},
        "publication_matches_committed_version": True,
        "matches_historical_merge_ast": matches_ast,
    }


async def replay(
    root: Path, case_id: str, path: str, contents: tuple[str, str, str, str], model: bool = True,
    *, arm: str = "local_repair", pytest_project: Path | None = None,
) -> dict:
    if arm in _NATIVE_ARMS:
        return await _run_native_code_replay(case_id, path, contents, arm)
    started = asyncio.get_running_loop().time()
    base, left, right, expected = contents
    store = await SQLiteStore.open(root / "replay.db", f"{case_id}/{arm}", {"file": base})

    use_merger = arm in ("local_repair", "whole_file", "merge_only")
    use_local_hunks = arm in ("local_repair", "repair_only")

    def merge(request):
        result = merge_python(
            request.base.state["file"], request.current.state["file"], request.proposed["file"]
        )
        return None if result is None else {"file": result}

    coordinator = CommitCoordinator(store, merger=merge if use_merger else None)
    both_proposed = asyncio.Barrier(2)
    left_committed = asyncio.Event()
    serial = asyncio.Lock()

    work = root / case_id / arm
    work.mkdir(parents=True, exist_ok=True)
    budget = ModelBudget(_REPAIR_SECONDS)
    syntax_validator = python_validator({"file": path})
    candidate_validator = syntax_validator
    if pytest_project is not None:
        candidate_validator = python_validator(
            {"file": path}, project=pytest_project, command=(sys.executable, "-m", "pytest", "-q"),
            timeout=_PYTEST_SECONDS,
        )

    async def whole_file_merge(current: str) -> tuple[RepairAnswer, tuple[int, int, int]]:
        budget.start()
        before = budget.usage
        versions = json.dumps({"base": base, "current": current, "proposal": right})
        prompt = (
            f"Merge the three versions of {path}, preserving both branches' relevant changes. "
            'Return a JSON object {"source": "complete merged Python file"}. ' + versions
        )
        while True:
            answer = await budget.request(prompt, _OUTPUT_TOKENS)
            if answer.failure is None or not answer.retryable or answer.failure == "model_output_truncated":
                break
        tokens = tuple(after - prior for after, prior in zip(budget.usage, before))
        return answer, tokens

    async def repair(request):
        if not model or arm == "merge_only":
            return RepairAnswer(None)
        budget.start()
        before = budget.usage
        current = request.current["file"]
        if not use_local_hunks:
            answer, tokens = await whole_file_merge(current)
            return RepairAnswer(answer.plan, *tokens, failure=answer.failure, retryable=False)
        marked = await asyncio.to_thread(mark_conflicts, work, base, current, right)
        answer = await repair_blocks(marked, path, budget)
        tokens = tuple(after - prior for after, prior in zip(budget.usage, before))
        return RepairAnswer(answer.plan, *tokens, failure=answer.failure, retryable=False)

    async def apply(attempt, plan):
        candidate = plan.get("source") if isinstance(plan, dict) else None
        if not isinstance(candidate, str) or _MARKER_LINE.search(candidate):
            raise ProposalRejected("invalid_merged_source")
        attempt.tracker.set("file", candidate)
        attempt.stage("export", file_export("file", path))

    def branch(name: str, source: str):
        initial = True

        async def change(state):
            nonlocal initial
            attempt = current_attempt()
            current_file = attempt.tracker["file"]
            candidate = source
            if arm == "two_pl" and name == "right":
                # Under 2PL, right observes left's already-committed file and integrates serially.
                merged_clean = merge_python(base, current_file, source)
                if merged_clean is not None:
                    candidate = merged_clean
                elif model:
                    answer, _ = await whole_file_merge(current_file)
                    if answer.failure == "model_output_truncated":
                        marked = await asyncio.to_thread(mark_conflicts, work, base, current_file, source)
                        answer = await repair_blocks(marked, path, budget)
                    if answer.failure is not None or not isinstance(answer.plan, dict) or not isinstance(answer.plan.get("source"), str):
                        raise ProposalRejected(answer.failure or "invalid_merged_source")
                    candidate = answer.plan["source"]
                else:
                    raise ProposalRejected("two_pl_requires_model_on_conflict")
            elif not initial:
                if model:
                    raise ProposalRejected("paired_recovery_exhausted")
                candidate = merge_python(base, current_file, source)
                if candidate is None:
                    raise ProposalRejected("Serial rerun still requires a legal merge")
            attempt.tracker.set("file", candidate)
            attempt.stage("export", file_export("file", path))
            if initial and arm != "two_pl":
                initial = False
                await both_proposed.wait()
                if name == "right":
                    await left_committed.wait()
            else:
                initial = False

        change.__name__ = name
        policy = RecoveryPolicy(
            lambda state: Intent(name, case_id), repair, apply,
            syntax_validator if name == "left" else candidate_validator,
            repair_timeout=_REPAIR_SECONDS,
        )
        node = concurrent_node(coordinator, recovery=policy)(change)

        async def run(state):
            if arm == "two_pl":
                async with serial:
                    output = await node(state)
                    if name == "left":
                        left_committed.set()
                    return output
            output = await node(state)
            if name == "left":
                left_committed.set()
            return output

        return run

    graph = StateGraph(GraphState)
    for name, content in (("left", left), ("right", right)):
        graph.add_node(name, branch(name, content))
        graph.add_edge(START, name)
        graph.add_edge(name, END)
    graph_timeout = 300 if model else 10
    if pytest_project is not None:
        graph_timeout += 3 * _PYTEST_SECONDS
    output = await asyncio.wait_for(graph.compile().ainvoke({"commits": []}), timeout=graph_timeout)
    right_result = next(item for item in output["commits"] if item["node"] == "right")
    worker = DeliveryWorker(store, export_root=work / "exports")
    while await worker.drain_once():
        pass
    published = await worker.resolve_file("file", path)
    succeeded = right_result["status"] in {"merged", "committed"}
    actual = published.read_text(encoding="utf-8") if published else None
    committed_snapshot = (await store.snapshot()).state["file"]
    pub_matches = actual is not None and actual.replace("\r\n", "\n") == committed_snapshot.replace("\r\n", "\n")
    try:
        committed_valid = compile(committed_snapshot, path, "exec") is not None
    except SyntaxError:
        committed_valid = False
    entered_recovery = "initial_attempt" in right_result
    merged_count = int(right_result["status"] == "merged")
    return {
        "id": case_id, "file": path, "arm": arm if model else "merge_only", "status": right_result["status"],
        "graph_errors": 0, "error_type": None, "error": None,
        "validation": "pytest" if pytest_project is not None else "syntax",
        **budget.report(),
        "input_tokens": budget.usage[0],
        "output_tokens": budget.usage[1],
        "elapsed_ms": (asyncio.get_running_loop().time() - started) * 1000,
        "entered_recovery": entered_recovery,
        "merged": merged_count,
        "hard_conflicts": int(entered_recovery),
        "repair_attempts": right_result["recovery"]["attempts"] if entered_recovery else 0,
        "serial_fallbacks": int(right_result["recovery"]["fallback"]) if entered_recovery else 0,
        "violations": int((not committed_valid) or (not pub_matches)),
        "conflict_reason": right_result["conflict"]["reason"] if right_result["conflict"] else None,
        "recovery": right_result["recovery"],
        "publication_matches_committed_version": pub_matches,
        "matches_historical_merge_ast": succeeded and actual is not None
        and ast.dump(ast.parse(actual)) == ast.dump(ast.parse(expected)),
    }


def resolve_arms(suite: str | None, explicit_arms: list[str] | None, model: bool) -> tuple[str, ...]:
    if explicit_arms:
        return tuple(dict.fromkeys(explicit_arms))
    if not model:
        return ("merge_only",)
    if suite == "paired":
        return PAIRED_ARMS
    if suite == "ablation":
        return ABLATION_ARMS
    if suite == "all":
        return ALL_ARMS
    return MAIN_ARMS


def summarize_cases(cases: list[dict], arms: tuple[str, ...]) -> dict:
    summary_out = {}
    for arm in arms:
        rows = [row for row in cases if row.get("arm") == arm]
        if not rows:
            continue
        n_cases = len(rows)
        graph_errors = sum(row.get("graph_errors", 0) for row in rows)
        violation_checks = sum(row.get("violations") is not None for row in rows)
        violations = sum(row.get("violations") or 0 for row in rows)
        published_repairs = sum(
            row["status"] in {"committed", "merged"} and row["publication_matches_committed_version"]
            for row in rows
        )
        merged = sum(row.get("merged", 0) for row in rows)
        hard_conflicts = sum(row.get("hard_conflicts", 0) for row in rows)
        total_conflicts = merged + hard_conflicts
        ast_matches = sum(row["matches_historical_merge_ast"] for row in rows)
        recovery_times = [row["recovery"]["duration_ms"] for row in rows if row.get("entered_recovery")]
        summary_out[arm] = {
            "cases": n_cases,
            "hard_conflicts": hard_conflicts,
            "merged": merged,
            "repair_attempts": sum(row.get("repair_attempts", 0) for row in rows),
            "serial_fallbacks": sum(row.get("serial_fallbacks", 0) for row in rows),
            "auto_merge_ratio": merged / total_conflicts if total_conflicts else None,
            "published_repairs": published_repairs,
            "completion_rate": published_repairs / n_cases if n_cases else 0.0,
            "graph_errors": graph_errors,
            "crash_rate": graph_errors / n_cases if n_cases else 0.0,
            "violations": violations,
            "violation_checks": violation_checks,
            "violation_rate": violations / violation_checks if violation_checks else None,
            "historical_ast_matches": ast_matches,
            "ast_match_rate": ast_matches / n_cases if n_cases else 0.0,
            "pytest_cases": sum(row["validation"] == "pytest" for row in rows),
            "pytest_passes": sum(
                row["validation"] == "pytest" and row["status"] in {"committed", "merged"} for row in rows
            ),
            "total_time_ms": descriptive_stats(row["elapsed_ms"] for row in rows),
            "repair_time_ms": descriptive_stats(recovery_times),
            "recovery_ms": sum(row["recovery"]["duration_ms"] for row in rows),
            "input_tokens": sum(row.get("input_tokens", 0) for row in rows),
            "output_tokens": sum(row.get("output_tokens", 0) for row in rows),
            **{
                key: sum(row[key] for row in rows)
                for key in ("model_calls", "model_usage_unknown", "tokens", "cached_tokens", "truncations")
            },
        }
    return summary_out


async def main(args) -> None:
    args.cache.mkdir(parents=True, exist_ok=True)
    cases = []
    with args.dataset.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["programming_language"] == "python" and row["sample_type"] == "merge":
                cases.append(row)
    seed = getattr(args, "seed", None)
    skip = getattr(args, "skip", 0)
    if seed is not None and skip == 0:
        random.Random(seed).shuffle(cases)
    with args.dataset.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    use_model = getattr(args, "model", True)
    suite = getattr(args, "suite", "paired" if not hasattr(args, "suite") else "main")
    arms = resolve_arms(suite, getattr(args, "arms", None), use_model)
    order_rng = random.Random((seed or 42) + 1)
    report = {
        "dataset": _DATASET, "sha256": digest, "matching_rows": len(cases),
        "seed": seed, "suite": suite, "arms": list(arms),
        "langgraph_version": version("langgraph"),
        "langgraph_graph_module": graph_module.__file__,
        "cases": [],
        "model": os.environ.get("AGENTOS_MODEL_ID", "deepseek-flash") if use_model else None,
    }
    projects = dict(args.pytest_project)
    complete_cases: list[dict] = []
    paired_conflicts: list[dict] = []
    incomplete_cases = 0
    with tempfile.TemporaryDirectory(prefix="agentos-code-replay-", ignore_cleanup_errors=True) as directory:
        for row in cases[skip:][:args.limit]:
            try:
                path, contents = await asyncio.to_thread(load_replay, row, args.cache)
                ast.parse(contents[3])
            except (HTTPError, URLError, TimeoutError, UnicodeDecodeError, ValueError, SyntaxError) as exc:
                reason = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else str(exc)
                report["cases"].append({"id": row["id"], "excluded": reason})
                continue
            ordered = list(arms)
            order_rng.shuffle(ordered)
            pair = []
            for arm in ordered:
                try:
                    result = await replay(
                        Path(directory), row["id"], path, contents, use_model, arm=arm,
                        pytest_project=projects.get(row["id"]),
                    )
                except (OSError, ValueError, SyntaxError, subprocess.TimeoutExpired) as exc:
                    result = {
                        "id": row["id"], "file": path, "arm": arm, "status": "replay_error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                pair.append(result)
            complete = all(result["status"] != "replay_error" for result in pair)
            for result in pair:
                result["pair_complete"] = complete
            report["cases"].extend(pair)
            incomplete_cases += int(not complete)
            if complete:
                complete_cases.extend(pair)
                if all(result["entered_recovery"] for result in pair):
                    paired_conflicts.extend(pair)
    report["incomplete_cases"] = incomplete_cases
    # When running pure paired recovery arms, preserve paired-conflict summary; otherwise summarize all complete cases.
    summary_source = paired_conflicts if set(arms) <= {"local_repair", "whole_file"} else complete_cases
    report["summary"] = summarize_cases(summary_source, arms)
    report["hypothesis_tests"] = build_hypothesis_tests(
        complete_cases,
        unit_key="id",
        group_key=None,
        rerun_arm="whole_file",
        include_tokens=True,
        include_queries=False,
    )
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


def parse_pytest_project(value: str) -> tuple[str, Path]:
    case_id, separator, directory = value.partition("=")
    if not (separator and case_id and directory and Path(directory).is_dir()):
        raise argparse.ArgumentTypeError("Expected CASE_ID=DIRECTORY for a trusted pytest checkout")
    return case_id, Path(directory).resolve()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="GitGoodBench Lite CSV")
    parser.add_argument("--cache", type=Path, required=True, help="Directory for public source files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--skip", type=int, default=0, help="Number of matching rows to skip before taking --limit")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling cases and arm ordering")
    parser.add_argument("--suite", choices=("main", "paired", "ablation", "all"), default="main")
    parser.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=None)
    parser.add_argument(
        "--pytest-project", action="append", type=parse_pytest_project, default=[], metavar="CASE_ID=DIRECTORY",
        help="Run pytest for the case using a trusted local checkout. Repeat for additional cases.",
    )
    args = parser.parse_args()
    args.model = True
    if not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("DEEPSEEK_API_KEY is required for the Python code-conflict LLM benchmark")
    if args.skip < 0 or args.limit < 1:
        parser.error("--skip must be nonnegative and --limit must be positive")
    if len(dict(args.pytest_project)) != len(args.pytest_project):
        parser.error("--pytest-project may only be provided once per case ID")
    asyncio.run(main(args))
