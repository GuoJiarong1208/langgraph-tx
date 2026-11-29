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
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from langgraph.graph import END, START, StateGraph

from agentos import (
    CommitCoordinator, DeliveryWorker, Intent, ProposalRejected, RecoveryPolicy, RepairAnswer, SQLiteStore,
    concurrent_node, current_attempt, file_export, merge_python, python_validator,
)
from benchmarks.retail import GraphState, call_model, live_model

_DATASET = "https://huggingface.co/datasets/JetBrains/git_good_bench"
_MARKERS = re.compile(
    r"^<{12} AGENTOS_CURRENT\n.*?^>{12} AGENTOS_PROPOSAL(?:\n|$)", re.MULTILINE | re.DOTALL
)


def fetch(url: str, cache: Path) -> bytes:
    path = cache / hashlib.sha256(url.encode()).hexdigest()
    if not path.exists():
        with urlopen(Request(url, headers={"User-Agent": "AgentOS-replay"}), timeout=10) as response:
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


async def replay(root: Path, case_id: str, path: str, contents: tuple[str, str, str, str], model: bool) -> dict:
    base, left, right, expected = contents
    store = await SQLiteStore.open(root / "replay.db", case_id, {"file": base})

    def merge(request):
        result = merge_python(
            request.base.state["file"], request.current.state["file"], request.proposed["file"]
        )
        return None if result is None else {"file": result}

    coordinator = CommitCoordinator(store, merger=merge)
    both_proposed = asyncio.Barrier(2)
    left_committed = asyncio.Event()

    work = root / case_id
    work.mkdir()
    marked = ""

    async def repair(request):
        nonlocal marked
        if not model:
            return RepairAnswer(None)
        marked = await asyncio.to_thread(mark_conflicts, work, base, request.current["file"], right)
        blocks = list(_MARKERS.finditer(marked))
        if not blocks:
            return RepairAnswer({"replacements": []})
        regions = [
            marked[max(0, block.start() - 160):min(len(marked), block.end() + 160)]
            for block in blocks
        ]
        if sum(map(len, regions)) > 16000:
            return RepairAnswer(None)
        instructions = (
            "Resolve the following indexed Python merge conflicts. Preserve both relevant edits and indentation. "
            'Return a JSON object {"replacements": ["replacement text for block 0", "..."]}. '
            "Return only the replacement for each conflict block, with no conflict markers or adjacent context. "
            f"The file is {path}. Regions by block index:\n{json.dumps(regions)}"
        )
        return await call_model([{"role": "user", "content": instructions}], 8192)

    async def apply(attempt, plan):
        blocks = list(_MARKERS.finditer(marked))
        parts = plan.get("replacements") if isinstance(plan, dict) else None
        if not isinstance(parts, list) or len(parts) != len(blocks) or not all(
            isinstance(part, str) for part in parts
        ):
            raise ProposalRejected("Code repair needs one replacement per conflict block")
        candidate = marked
        for block, part in reversed(list(zip(blocks, parts))):
            replacement = part.rstrip("\n") + "\n" if part else ""
            candidate = candidate[:block.start()] + replacement + candidate[block.end():]
        if _MARKERS.search(candidate):
            raise ProposalRejected("Merge conflict markers remain")
        attempt.tracker.set("file", candidate)
        attempt.stage("export", file_export("file", path))

    def branch(name: str, source: str):
        initial = True

        async def change(state):
            nonlocal initial
            attempt = current_attempt()
            candidate = source
            if not initial:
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
            lambda state: Intent(name, case_id), repair, apply, python_validator({"file": "candidate.py"}),
            repair_timeout=120,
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
    output = await asyncio.wait_for(graph.compile().ainvoke({"commits": []}), timeout=300 if model else 10)
    right_result = next(item for item in output["commits"] if item["node"] == "right")
    worker = DeliveryWorker(store, export_root=work / "exports")
    while await worker.drain_once():
        pass
    published = await worker.resolve_file("file", path)
    succeeded = right_result["status"] in {"merged", "committed"}
    actual = published.read_text(encoding="utf-8") if published else None
    return {
        "id": case_id, "file": path, "status": right_result["status"],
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
    report = {"dataset": _DATASET, "matching_rows": len(cases), "cases": []}
    with tempfile.TemporaryDirectory(prefix="agentos-code-replay-") as directory:
        for row in cases[:args.limit]:
            try:
                path, contents = await asyncio.to_thread(load_replay, row, args.cache)
                report["cases"].append(await replay(Path(directory), row["id"], path, contents, args.model))
            except (HTTPError, URLError, TimeoutError, UnicodeDecodeError, ValueError, SyntaxError) as exc:
                reason = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else str(exc)
                report["cases"].append({"id": row["id"], "excluded": reason})
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="GitGoodBench Lite CSV")
    parser.add_argument("--cache", type=Path, required=True, help="Directory for public source files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--model", action="store_true", help="Attempt model repair of unresolved code blocks")
    args = parser.parse_args()
    if args.model and not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("--model requires DEEPSEEK_API_KEY")
    asyncio.run(main(args))
