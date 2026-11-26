from __future__ import annotations

import asyncio
import shutil
from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from .models import JSONValue, Snapshot, State, copy_value
from .recovery import CachedRead, EffectBuilder, ProposalRejected, current_attempt
from .store import PendingDelivery, _json


@dataclass(frozen=True)
class ReadTool:
    # None is volatile. An empty tuple declares immutable data.
    dependencies: tuple[str, ...] | None = None


@dataclass(frozen=True)
class WriteTool:
    stage: Callable[[State], EffectBuilder]


class ToolStagingProxy:
    def __init__(self, tools: Mapping[str, ReadTool | WriteTool]) -> None:
        self.tools = dict(tools)

    async def __call__(
        self,
        request: ToolCallRequest,
        execute: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage:
        attempt = current_attempt()
        name = request.tool_call["name"]
        registration = self.tools.get(name)
        call_id = request.tool_call.get("id")
        if registration is None or not isinstance(call_id, str) or not call_id:
            raise ProposalRejected(f"Tool {name!r} needs a registered capability and a call ID")
        args = copy_value(request.tool_call["args"])
        assert isinstance(args, dict)
        if isinstance(registration, WriteTool):
            attempt.stage(call_id, registration.stage(args))
            return ToolMessage(
                content=_json({"status": "staged"}), name=name, tool_call_id=call_id,
            )

        versions = None
        if registration.dependencies is not None:
            versions = {}
            for field in registration.dependencies:
                attempt.tracker.get(field)
                versions[field] = attempt.tracker.read_set[field]
        response = await execute(request)
        if not isinstance(response, ToolMessage):
            raise ProposalRejected("Registered read tools must return ToolMessage")
        if response.status == "success":
            value = copy_value(response.artifact if response.artifact is not None else response.content)
            attempt.remember_read(call_id, f"{name}:{_json(args)}", CachedRead(value, versions))
        return response


def file_export(field: str, target: str) -> EffectBuilder:
    """Export the file content and revision accepted by the coordinator."""
    def build(before: Snapshot, after: Snapshot) -> PendingDelivery:
        content = after.state.get(field)
        if not isinstance(content, str):
            raise ProposalRejected(f"File field {field!r} must contain text")
        return PendingDelivery(
            "file", target, {"content": content, "revision": after.versions[field]},
        )

    return build


def python_validator(
    files: Mapping[str, str], *,
    project: Path | None = None,
    command: Sequence[str] = (),
    timeout: float = 10,
) -> Callable[[Snapshot], Awaitable[str | None]]:
    """Validate the accepted candidate with a configured, trusted test command."""
    paths = {field: Path(name) for field, name in files.items()}
    argv = tuple(command)
    for path in paths.values():
        if path.is_absolute() or path.drive or ".." in path.parts or path.suffix != ".py":
            raise ValueError("Candidate paths must be relative Python files")
    if not 0 < timeout < float("inf"):
        raise ValueError("Validation needs a finite positive timeout")

    async def validate(snapshot: Snapshot) -> str | None:
        for field, path in paths.items():
            content = snapshot.state.get(field)
            if not isinstance(content, str):
                return f"Missing Python source for {field}"
            try:
                compile(content, str(path), "exec")
            except (SyntaxError, ValueError):
                return f"Python syntax validation failed for {field}"
        if not argv:
            return None

        with TemporaryDirectory(prefix="agentos-validate-") as directory:
            root = Path(directory).resolve()
            if project is not None:
                await asyncio.to_thread(
                    shutil.copytree, project, root, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(".git", ".venv", ".local-python", "__pycache__"),
                )
            for field, relative in paths.items():
                path = (root / relative).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("Configured file path leaves the validation directory")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(snapshot.state[field], encoding="utf-8", newline="")
            process = await asyncio.create_subprocess_exec(
                *argv, cwd=root, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                async with asyncio.timeout(timeout):
                    code = await process.wait()
            except TimeoutError:
                return "Python regression test timed out"
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
            return None if code == 0 else "Python regression test failed"

    return validate


def apply_json_changes(document: State, changes: Sequence[Mapping[str, Any]]) -> State:
    """Apply explicit set or remove operations at object paths."""
    updated = deepcopy(document)
    for change in changes:
        if not isinstance(change, Mapping):
            raise ProposalRejected("Each JSON change must be an object")
        path = change.get("path")
        operation = change.get("op")
        if not isinstance(path, list) or not path or not all(isinstance(key, str) for key in path):
            raise ProposalRejected("JSON changes require a nonempty list of object keys")
        current = updated
        for key in path[:-1]:
            child = current.get(key)
            if not isinstance(child, dict):
                raise ProposalRejected(f"JSON object path is missing at {key!r}")
            current = child
        if operation == "set" and "value" in change:
            current[path[-1]] = copy_value(change["value"])
        elif operation == "remove" and path[-1] in current:
            del current[path[-1]]
        else:
            raise ProposalRejected("Invalid JSON set or remove operation")
    return updated


_MISSING = object()
_CONFLICT = object()


def merge_json(base: State, current: State, proposed: State) -> State | None:
    """Three-way merge object paths. Lists and scalars are treated as whole values."""
    def equivalent(left: Any, right: Any) -> bool:
        if type(left) is not type(right):
            return False
        if isinstance(left, dict):
            return left.keys() == right.keys() and all(equivalent(left[key], right[key]) for key in left)
        if isinstance(left, list):
            return len(left) == len(right) and all(equivalent(a, b) for a, b in zip(left, right))
        return left == right

    def merge(old: Any, live: Any, patch: Any) -> Any:
        if equivalent(patch, old) or equivalent(patch, live):
            return live
        if equivalent(live, old):
            return patch
        if not all(isinstance(value, dict) for value in (old, live, patch)):
            return _CONFLICT
        combined = {}
        for key in sorted(old.keys() | live.keys() | patch.keys()):
            value = merge(old.get(key, _MISSING), live.get(key, _MISSING), patch.get(key, _MISSING))
            if value is _CONFLICT:
                return _CONFLICT
            if value is not _MISSING:
                combined[key] = value
        return combined

    answer = merge(base, current, proposed)
    return None if answer is _CONFLICT else deepcopy(answer)


def merge_python(base: str, current: str, proposed: str) -> str | None:
    """Merge nonoverlapping text edits and require compilable Python."""
    lines = base.splitlines(keepends=True)

    def edits(text: str) -> list[tuple[int, int, tuple[str, ...]]]:
        target = text.splitlines(keepends=True)
        return [
            (start, end, tuple(target[left:right]))
            for operation, start, end, left, right in
            SequenceMatcher(a=lines, b=target, autojunk=False).get_opcodes()
            if operation != "equal"
        ]

    committed = edits(current)
    pending = edits(proposed)
    for first in committed:
        for second in pending:
            if first == second:
                continue
            start, end, _ = first
            other_start, other_end, _ = second
            if max(start, other_start) < min(end, other_end) or (
                start == end and other_start <= start <= other_end
            ) or (other_start == other_end and start <= other_start <= end):
                return None
    for start, end, replacement in sorted(set(committed + pending), reverse=True):
        lines[start:end] = replacement
    source = "".join(lines)
    try:
        compile(source, "<merged>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError):
        return None
    return source
