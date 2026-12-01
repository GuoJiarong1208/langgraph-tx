"""Replay real GitGoodBench two-parent Python file updates through StateGraph."""

import argparse
import ast
import asyncio
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from langgraph.graph import END, START, StateGraph

from agentos import (
    CommitCoordinator, DeliveryWorker, Intent, ProposalRejected, RecoveryPolicy, RepairAnswer, SQLiteStore,
    concurrent_node, current_attempt, file_export, merge_python, python_validator,
)
from benchmarks.model import ModelBudget
from benchmarks.retail import GraphState

_DATASET = "https://huggingface.co/datasets/JetBrains/git_good_bench"
_MARKERS = re.compile(
    r"^<{12} AGENTOS_CURRENT\n.*?^>{12} AGENTOS_PROPOSAL(?:\n|$)", re.MULTILINE | re.DOTALL
)
_MARKER_LINE = re.compile(r"^(?:<{12} AGENTOS_CURRENT|\|{12} AGENTOS_BASE|>{12} AGENTOS_PROPOSAL)$", re.MULTILINE)
_REPAIR_SECONDS = 120
_OUTPUT_TOKENS = 8192
_REGION_LIMIT = 16000
_MODEL_ARMS = ("local_repair", "whole_file")
_PYTEST_SECONDS = 60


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


async def replay(
    root: Path, case_id: str, path: str, contents: tuple[str, str, str, str], model: bool,
    *, arm: str = "local_repair", pytest_project: Path | None = None,
) -> dict:
    started = asyncio.get_running_loop().time()
    base, left, right, expected = contents
    store = await SQLiteStore.open(root / "replay.db", f"{case_id}/{arm}", {"file": base})

    def merge(request):
        result = merge_python(
            request.base.state["file"], request.current.state["file"], request.proposed["file"]
        )
        return None if result is None else {"file": result}

    coordinator = CommitCoordinator(store, merger=merge)
    both_proposed = asyncio.Barrier(2)
    left_committed = asyncio.Event()

    work = root / case_id / arm
    work.mkdir(parents=True)
    budget = ModelBudget(_REPAIR_SECONDS)
    syntax_validator = python_validator({"file": path})
    candidate_validator = syntax_validator
    if pytest_project is not None:
        candidate_validator = python_validator(
            {"file": path}, project=pytest_project, command=(sys.executable, "-m", "pytest", "-q"),
            timeout=_PYTEST_SECONDS,
        )

    async def repair(request):
        if not model:
            return RepairAnswer(None)
        budget.start()
        before = budget.usage
        current = request.current["file"]
        if arm == "whole_file":
            versions = json.dumps({"base": base, "current": current, "proposal": right})
            prompt = (
                f"Merge the three versions of {path}, preserving both branches' relevant changes. "
                'Return a JSON object {"source": "complete merged Python file"}. ' + versions
            )
            while True:
                answer = await budget.request(prompt, _OUTPUT_TOKENS)
                if answer.failure is None or not answer.retryable or answer.failure == "model_output_truncated":
                    break
        else:
            marked = await asyncio.to_thread(mark_conflicts, work, base, current, right)
            answer = await repair_blocks(marked, path, budget)
        tokens = (after - prior for after, prior in zip(budget.usage, before))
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
            candidate = source
            if not initial:
                if model:
                    raise ProposalRejected("paired_recovery_exhausted")
                candidate = merge_python(base, attempt.tracker["file"], source)
                if candidate is None:
                    raise ProposalRejected("Serial rerun still requires a legal merge")
            attempt.tracker.set("file", candidate)
            attempt.stage("export", file_export("file", path))
            if initial:
                initial = False
                await both_proposed.wait()
                if name == "right":
                    await left_committed.wait()

        change.__name__ = name
        policy = RecoveryPolicy(
            lambda state: Intent(name, case_id), repair, apply,
            syntax_validator if name == "left" else candidate_validator,
            repair_timeout=_REPAIR_SECONDS,
        )
        node = concurrent_node(coordinator, recovery=policy)(change)

        async def run(state):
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
        # Validation can run on the first candidate and after each repair round.
        graph_timeout += 3 * _PYTEST_SECONDS
    output = await asyncio.wait_for(graph.compile().ainvoke({"commits": []}), timeout=graph_timeout)
    right_result = next(item for item in output["commits"] if item["node"] == "right")
    worker = DeliveryWorker(store, export_root=work / "exports")
    while await worker.drain_once():
        pass
    published = await worker.resolve_file("file", path)
    succeeded = right_result["status"] in {"merged", "committed"}
    actual = published.read_text(encoding="utf-8") if published else None
    return {
        "id": case_id, "file": path, "arm": arm if model else "merge_only", "status": right_result["status"],
        "validation": "pytest" if pytest_project is not None else "syntax",
        **budget.report(),
        "elapsed_ms": (asyncio.get_running_loop().time() - started) * 1000,
        "entered_recovery": "initial_attempt" in right_result,
        "conflict_reason": right_result["conflict"]["reason"] if right_result["conflict"] else None,
        "recovery": right_result["recovery"],
        "publication_matches_committed_version": actual is not None and actual.replace("\r\n", "\n")
        == (await store.snapshot()).state["file"].replace("\r\n", "\n"),
        "matches_historical_merge_ast": succeeded and actual is not None
        and ast.dump(ast.parse(actual)) == ast.dump(ast.parse(expected)),
    }


async def main(args):
    args.cache.mkdir(parents=True, exist_ok=True)
    cases = []
    with args.dataset.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["programming_language"] == "python" and row["sample_type"] == "merge":
                cases.append(row)
    with args.dataset.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    report = {
        "dataset": _DATASET, "sha256": digest, "matching_rows": len(cases), "cases": [],
        "model": os.environ.get("AGENTOS_MODEL_ID", "deepseek-flash") if args.model else None,
    }
    arms = _MODEL_ARMS if args.model else ("merge_only",)
    projects = dict(args.pytest_project)
    paired_conflicts = []
    incomplete_cases = 0
    with tempfile.TemporaryDirectory(prefix="agentos-code-replay-", ignore_cleanup_errors=True) as directory:
        for index, row in enumerate(cases[getattr(args, "skip", 0):][:args.limit]):
            try:
                path, contents = await asyncio.to_thread(load_replay, row, args.cache)
                ast.parse(contents[3])
            except (HTTPError, URLError, TimeoutError, UnicodeDecodeError, ValueError, SyntaxError) as exc:
                reason = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else str(exc)
                report["cases"].append({"id": row["id"], "excluded": reason})
                continue
            offset = index % len(arms)
            pair = []
            for arm in arms[offset:] + arms[:offset]:
                try:
                    result = await replay(
                        Path(directory), row["id"], path, contents, args.model, arm=arm,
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
            if complete and all(result["entered_recovery"] for result in pair):
                paired_conflicts.extend(pair)
    report["incomplete_cases"] = incomplete_cases
    report["summary"] = {}
    for arm in arms:
        rows = [row for row in paired_conflicts if row["arm"] == arm]
        if not rows:
            continue
        report["summary"][arm] = {
            "hard_conflicts": len(rows),
            "published_repairs": sum(
                row["status"] in {"committed", "merged"} and row["publication_matches_committed_version"]
                for row in rows
            ),
            "historical_ast_matches": sum(row["matches_historical_merge_ast"] for row in rows),
            "pytest_cases": sum(row["validation"] == "pytest" for row in rows),
            "pytest_passes": sum(
                row["validation"] == "pytest" and row["status"] in {"committed", "merged"} for row in rows
            ),
            "recovery_ms": sum(row["recovery"]["duration_ms"] for row in rows),
            **{
                key: sum(row[key] for row in rows)
                for key in ("model_calls", "model_usage_unknown", "tokens", "cached_tokens", "truncations")
            },
        }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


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
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--skip", type=int, default=0, help="Number of matching rows to skip before taking --limit")
    parser.add_argument("--model", action="store_true", help="Compare local block repair with whole-file model merge")
    parser.add_argument(
        "--pytest-project", action="append", type=parse_pytest_project, default=[], metavar="CASE_ID=DIRECTORY",
        help="Run pytest for the case using a trusted local checkout. Repeat for additional cases.",
    )
    args = parser.parse_args()
    if args.model and not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("--model requires DEEPSEEK_API_KEY")
    if args.skip < 0 or args.limit < 1:
        parser.error("--skip must be nonnegative and --limit must be positive")
    if len(dict(args.pytest_project)) != len(args.pytest_project):
        parser.error("--pytest-project may only be provided once per case ID")
    asyncio.run(main(args))
