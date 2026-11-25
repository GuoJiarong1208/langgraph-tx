from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import asdict
from functools import wraps
from typing import Any

from .coordinator import CommitCoordinator
from .models import CommitResult, Conflict, State
from .tracker import _active_tracker

GraphUpdate = dict[str, Any]
ConflictHandler = Callable[
    [Conflict, CommitCoordinator, GraphUpdate, State], Awaitable[CommitResult]
]


def concurrent_node(
    coordinator: CommitCoordinator,
    *,
    result_key: str = "commits",
    on_conflict: ConflictHandler | None = None,
) -> Callable[[Callable[..., Awaitable[GraphUpdate | None]]], Callable[..., Awaitable[GraphUpdate]]]:
    """Wrap an async StateGraph node that accesses business state via current_tracker()."""
    def decorate(node: Callable[..., Awaitable[GraphUpdate | None]]):
        @wraps(node)
        async def run(*args: Any, **kwargs: Any) -> GraphUpdate:
            tracker = await coordinator.begin()
            token = _active_tracker.set(tracker)
            try:
                output = await node(*args, **kwargs)
                update = {} if output is None else output
                if not isinstance(update, dict) or result_key in update:
                    raise ValueError(f"Node must return a dict or None and reserve {result_key!r}")
            except BaseException:
                tracker._closed = True
                raise
            finally:
                _active_tracker.reset(token)

            original = await coordinator.commit(tracker)
            result = original
            if original.conflict is not None and on_conflict is not None:
                result = await on_conflict(original.conflict, coordinator, update, tracker.tool_results)
            record = {"node": node.__name__, **asdict(result)}
            if result is not original:
                record["initial_attempt"] = asdict(original)
            graph_update = dict(update) if result.ok else {}
            graph_update[result_key] = [record]
            return graph_update

        return run

    return decorate
