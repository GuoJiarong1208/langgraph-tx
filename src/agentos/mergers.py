from __future__ import annotations

import ast
import math
from collections.abc import Callable

from .models import AddValue, MergeRequest, State
from .tools import merge_json


class QuotaMerger:
    """Rebase an all-AddValue proposal, including multiple quota fields.

    Deltas must express replayable business operations, not assignments encoded
    as increments. The coordinator still checks stale external reads and validates
    the entire candidate against constraints before publishing any field.
    """

    def __call__(self, request: MergeRequest) -> State | None:
        if not request.writes or any(
            not isinstance(operation, AddValue) for operation in request.writes.values()
        ):
            return None
        patch: State = {}
        for key, operation in request.writes.items():
            current = request.current.state.get(key)
            if type(current) not in (int, float):
                return None
            try:
                value = current + operation.delta
            except OverflowError:
                return None
            if type(value) is float and not math.isfinite(value):
                return None
            patch[key] = value
        return patch


class DictPathMerger:
    """Three-way merge nested JSON objects field by field."""

    def __call__(self, request: MergeRequest) -> State | None:
        if len(request.writes) != 1:
            return None
        patch: State = {}
        for key in request.writes:
            base = request.base.state.get(key)
            current = request.current.state.get(key)
            proposed = request.proposed.get(key)
            if key not in request.base.state or key not in request.current.state:
                return None
            if not isinstance(base, dict) or not isinstance(current, dict) or not isinstance(proposed, dict):
                return None
            merged = merge_json(base, current, proposed)
            if merged is None:
                return None
            patch[key] = merged
        return patch


class PythonASTMerger:
    """Merge independent top-level Python definitions and reject API hazards."""

    def __call__(self, request: MergeRequest) -> State | None:
        if len(request.writes) != 1:
            return None
        patch: State = {}
        for key in request.writes:
            base = request.base.state.get(key)
            current = request.current.state.get(key)
            proposed = request.proposed.get(key)
            if not all(isinstance(source, str) for source in (base, current, proposed)):
                return None
            merged = merge_python_ast(base, current, proposed)
            if merged is None:
                return None
            patch[key] = merged
        return patch


def merge_python_ast(base: str, current: str, proposed: str) -> str | None:
    """Merge edits to distinct existing definitions, conservatively preserving APIs.

    Concurrent module layout or callable interface changes require repair. This
    syntactic check cannot establish behavioral compatibility; use python_validator
    with project regression tests before publishing source.
    """
    try:
        old_tree = ast.parse(base)
        live_tree = ast.parse(current)
        proposal_tree = ast.parse(proposed)
        for tree in (old_tree, live_tree, proposal_tree):
            compile(tree, "<candidate>", "exec", dont_inherit=True)
        old = _definitions(old_tree)
        live = _definitions(live_tree)
        proposal = _definitions(proposal_tree)
    except (SyntaxError, ValueError, TypeError):
        return None
    if _dump(proposal_tree) in (_dump(old_tree), _dump(live_tree)):
        return current
    if _dump(live_tree) == _dump(old_tree):
        return proposed
    if not (_layout(old_tree) == _layout(live_tree) == _layout(proposal_tree)):
        return None
    changed_live = {name for name in old if _dump(live[name]) != _dump(old[name])}
    changed_proposal = {name for name in old if _dump(proposal[name]) != _dump(old[name])}
    for name in changed_live & changed_proposal:
        if _dump(live[name]) != _dump(proposal[name]):
            return None
    # Reject interface changes even for indirect/aliased calls that a local AST
    # walk cannot resolve. Include methods, decorators and class inheritance.
    if not (_interfaces(old_tree) == _interfaces(live_tree) == _interfaces(proposal_tree)):
        return None
    # Keep all module statements in their original positions (e.g. f(); then g).
    for index, node in enumerate(live_tree.body):
        if isinstance(node, _DEFINITIONS) and node.name in changed_proposal:
            live_tree.body[index] = proposal[node.name]
    try:
        source = ast.unparse(live_tree) + "\n"
        compile(source, "<merged>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError, TypeError):
        return None
    return source


def nonnegative(*fields: str) -> Callable[[State], str | None]:
    """Build a state constraint requiring each named numeric value to be >= 0."""
    if not fields or any(type(field) is not str for field in fields):
        raise ValueError("At least one string field is required")

    def check(state: State) -> str | None:
        for field in fields:
            value = state.get(field)
            if not _finite_number(value) or value < 0:
                return f"{field} must be a nonnegative number"
        return None

    return check


def at_most(field: str, maximum: int | float) -> Callable[[State], str | None]:
    """Build a state constraint limiting one numeric value to a maximum."""
    if (
        type(field) is not str
        or type(maximum) not in (int, float)
        or (type(maximum) is float and not math.isfinite(maximum))
    ):
        raise ValueError("A string field and numeric maximum are required")

    def check(state: State) -> str | None:
        value = state.get(field)
        if not _finite_number(value) or value > maximum:
            return f"{field} must not exceed {maximum}"
        return None

    return check


_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _finite_number(value: object) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _definitions(tree: ast.Module) -> dict[str, ast.stmt]:
    definitions: dict[str, ast.stmt] = {}
    for node in tree.body:
        if isinstance(node, _DEFINITIONS):
            if node.name in definitions:
                raise ValueError(f"Duplicate top-level definition: {node.name}")
            definitions[node.name] = node
    return definitions


def _dump(node: ast.AST | None) -> str | None:
    return None if node is None else ast.dump(node, include_attributes=False)


def _layout(tree: ast.Module) -> list[tuple[str, str | None]]:
    return [
        (type(node).__name__, node.name) if isinstance(node, _DEFINITIONS)
        else ("statement", _dump(node))
        for node in tree.body
    ]


def _interfaces(tree: ast.AST) -> list[tuple]:
    interfaces = []
    for node in ast.walk(tree):
        if isinstance(node, _DEFINITIONS):
            signature = (type(node).__name__, node.name, tuple(map(_dump, node.decorator_list)))
            if isinstance(node, ast.ClassDef):
                signature += (tuple(map(_dump, node.bases)), tuple(map(_dump, node.keywords)))
            else:
                signature += (_dump(node.args), _dump(node.returns))
            signature += (tuple(map(_dump, getattr(node, "type_params", []))),)
            interfaces.append(signature)
    return interfaces
