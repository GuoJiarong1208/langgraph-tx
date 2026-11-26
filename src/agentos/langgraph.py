from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import asdict
from functools import wraps
from inspect import signature
from typing import Any

from .coordinator import CommitCoordinator
from .models import CommitResult, Conflict, State
from .recovery import IncrementalRepairer, RecoveryPolicy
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
    recovery: RecoveryPolicy | None = None,
) -> Callable[[Callable[..., Awaitable[GraphUpdate | None]]], Callable[..., Awaitable[GraphUpdate]]]:
    """Wrap an async StateGraph node that accesses business state via current_tracker()."""
    if recovery is not None and on_conflict is not None:
        raise ValueError("Choose either RecoveryPolicy or the legacy on_conflict callback")
    repairer = IncrementalRepairer(coordinator, recovery) if recovery is not None else None

    def decorate(node: Callable[..., Awaitable[GraphUpdate | None]]):
        node_signature = signature(node) if repairer is not None else None

        @wraps(node)
        async def run(*args: Any, **kwargs: Any) -> GraphUpdate:
            if repairer is not None and node_signature is not None:
                state = next(iter(node_signature.bind(*args, **kwargs).arguments.values()))
                return await repairer.run(
                    node.__name__, state, lambda: node(*args, **kwargs), result_key
                )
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
