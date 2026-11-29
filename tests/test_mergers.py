import ast
import asyncio

import pytest

from agentos import (
    CommitCoordinator,
    DictPathMerger,
    MemoryStore,
    PythonASTMerger,
    QuotaMerger,
    SQLiteStore,
    at_most,
    merge_python_ast,
    nonnegative,
)


@pytest.fixture(params=["memory", "sqlite"])
def make_coordinator(request, tmp_path):
    async def create(state, **kwargs):
        store = (
            MemoryStore(state) if request.param == "memory"
            else await SQLiteStore.open(tmp_path / "mergers.db", "test", state)
        )
        return CommitCoordinator(store, **kwargs)
    return create


@pytest.mark.asyncio
async def test_quota_merger_rebases_parallel_deductions_and_checks_constraints(make_coordinator):
    coordinator = await make_coordinator(
        {"budget": 100},
        merger=QuotaMerger(),
        constraints=[nonnegative("budget"), at_most("budget", 100)],
    )
    first, second = await asyncio.gather(coordinator.begin(), coordinator.begin())
    first.add("budget", -40)
    second.add("budget", -30)
    assert (await coordinator.commit(first)).status == "committed"

    merged = await coordinator.commit(second)

    assert merged.status == "merged"
    assert (await coordinator.snapshot()).state == {"budget": 30}


@pytest.mark.asyncio
async def test_quota_merger_rejects_non_increment_operations():
    coordinator = CommitCoordinator(MemoryStore({"budget": 100}), merger=QuotaMerger())
    first, second = await coordinator.begin(), await coordinator.begin()
    first.set("budget", 80)
    second.set("budget", 70)
    await coordinator.commit(first)

    result = await coordinator.commit(second)

    assert result.status == "conflict"
    assert (await coordinator.snapshot()).state == {"budget": 80}


@pytest.mark.asyncio
async def test_dict_path_merger_combines_disjoint_nested_updates(make_coordinator):
    coordinator = await make_coordinator(
        {"profile": {"name": "A", "settings": {"theme": "light", "alerts": True}}},
        merger=DictPathMerger(),
    )
    first, second = await coordinator.begin(), await coordinator.begin()
    left = first["profile"]
    left["name"] = "B"
    first.set("profile", left)
    right = second["profile"]
    right["settings"]["theme"] = "dark"
    second.set("profile", right)
    await coordinator.commit(first)

    result = await coordinator.commit(second)

    assert result.status == "merged"
    assert (await coordinator.snapshot()).state["profile"] == {
        "name": "B", "settings": {"theme": "dark", "alerts": True},
    }


def test_python_ast_merger_combines_independent_definitions():
    base = "def first():\n    return 1\n\ndef second():\n    return 2\n"
    current = base.replace("return 1", "return 10")
    proposed = base.replace("return 2", "return 20")

    result = merge_python_ast(base, current, proposed)

    assert result is not None
    namespace = {}
    exec(result, namespace)
    assert (namespace["first"](), namespace["second"]()) == (10, 20)


def test_python_ast_merger_rejects_overlapping_definition_and_signature_dependency():
    base = "def value(x):\n    return x\n\ndef run():\n    return value(1)\n"
    current = base.replace("def value(x):", "def value(x, y=0):")
    proposed = base.replace("return value(1)", "return value(2)")

    assert merge_python_ast(base, current, proposed) is None
    assert merge_python_ast(base, current, current.replace("y=0", "y=1")) is None


@pytest.mark.asyncio
async def test_constraints_reject_merged_quota_without_publishing(make_coordinator):
    coordinator = await make_coordinator(
        {"budget": 100}, merger=QuotaMerger(), constraints=[nonnegative("budget")]
    )
    first, second = await coordinator.begin(), await coordinator.begin()
    first.add("budget", -60)
    second.add("budget", -50)
    await coordinator.commit(first)

    result = await coordinator.commit(second)

    assert result.status == "conflict"
    assert result.conflict.kind == "constraint"
    assert (await coordinator.snapshot()).state == {"budget": 40}
    assert (await coordinator.snapshot()).versions == {"budget": 1}
    assert result.conflict.proposed == {"budget": -10}


@pytest.mark.asyncio
async def test_ast_merger_commits_the_combined_source(make_coordinator):
    base = "def first():\n    return 1\n\ndef second():\n    return 2\n"
    coordinator = await make_coordinator({"source": base}, merger=PythonASTMerger())
    first, second = await coordinator.begin(), await coordinator.begin()
    first.set("source", base.replace("return 1", "return 10"))
    second.set("source", base.replace("return 2", "return 20"))
    results = await asyncio.gather(coordinator.commit(first), coordinator.commit(second))
    assert sorted(result.status for result in results) == ["committed", "merged"]
    expected = base.replace("return 1", "return 10").replace("return 2", "return 20")
    snapshot = await coordinator.snapshot()
    assert ast.dump(ast.parse(snapshot.state["source"])) == ast.dump(ast.parse(expected))
    assert snapshot.versions == {"source": 2}


@pytest.mark.asyncio
@pytest.mark.parametrize("current, proposed", [
    ({"x": 2}, {"x": 3}),
    ({}, {"x": 2}),
    ({"x": [1, 2]}, {"x": [1, 3]}),
    ({"x": True}, {"x": 1.0}),
])
async def test_dict_merge_rejects_overlap_delete_edit_lists_and_type_collisions(current, proposed):
    coordinator = CommitCoordinator(MemoryStore({"doc": {"x": 1}}), merger=DictPathMerger())
    first, second = await coordinator.begin(), await coordinator.begin()
    first.set("doc", current)
    second.set("doc", proposed)
    await coordinator.commit(first)
    before = await coordinator.snapshot()
    assert (await coordinator.commit(second)).status == "conflict"
    assert await coordinator.snapshot() == before


@pytest.mark.asyncio
async def test_dict_merge_supports_deletion_and_null_on_disjoint_paths():
    coordinator = CommitCoordinator(
        MemoryStore({"doc": {"x": 1, "y": 2}}), merger=DictPathMerger()
    )
    first, second = await coordinator.begin(), await coordinator.begin()
    first.set("doc", {"y": 2})
    second.set("doc", {"x": 1, "y": None})
    await coordinator.commit(first)
    assert (await coordinator.commit(second)).status == "merged"
    assert (await coordinator.snapshot()).state == {"doc": {"y": None}}


@pytest.mark.asyncio
async def test_cross_field_constraint_checks_merged_document(make_coordinator):
    def ordered(state):
        return None if state["range"]["low"] <= state["range"]["high"] else "invalid range"

    coordinator = await make_coordinator(
        {"range": {"low": 0, "high": 10}}, merger=DictPathMerger(), constraints=[ordered]
    )
    first, second = await coordinator.begin(), await coordinator.begin()
    first.set("range", {"low": 7, "high": 10})
    second.set("range", {"low": 0, "high": 5})
    await coordinator.commit(first)
    before = await coordinator.snapshot()
    result = await coordinator.commit(second)
    assert result.conflict.kind == "constraint"
    assert result.conflict.reason == "invalid range"
    assert await coordinator.snapshot() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("merger, value, left, right", [
    (DictPathMerger(), {"x": 0, "y": 0}, {"x": 1, "y": 0}, {"x": 0, "y": 1}),
    (PythonASTMerger(), "a = 1\n", "a = 2\n", "a = 3\n"),
])
async def test_multi_field_proposals_requiring_dependency_analysis_are_rejected(merger, value, left, right):
    coordinator = CommitCoordinator(MemoryStore({"value": value, "derived": 0}), merger=merger)
    first, second = await coordinator.begin(), await coordinator.begin()
    second["value"]
    first.set("value", left)
    second.set("value", right)
    second.set("derived", 1)
    await coordinator.commit(first)
    before = await coordinator.snapshot()
    assert (await coordinator.commit(second)).status == "conflict"
    assert await coordinator.snapshot() == before


def test_python_merge_preserves_module_execution_order():
    base = "def first():\n    return 1\n\nvalue = first()\n\ndef second():\n    return 2\n"
    result = merge_python_ast(base, base.replace("return 1", "return 10"), base.replace("return 2", "return 20"))
    assert result is not None
    namespace = {}
    exec(result, namespace)
    assert namespace["value"] == 10
    assert namespace["second"]() == 20


@pytest.mark.parametrize("base", [
    "class First:\n    def value(self):\n        return 1\n\nclass Second:\n    def value(self):\n        return 2\n",
    "async def first():\n    return 1\n\nasync def second():\n    return 2\n",
])
def test_python_merges_different_classes_and_async_functions(base):
    result = merge_python_ast(base, base.replace("return 1", "return 10"), base.replace("return 2", "return 20"))
    expected = base.replace("return 1", "return 10").replace("return 2", "return 20")
    assert result is not None
    assert ast.dump(ast.parse(result)) == ast.dump(ast.parse(expected))


@pytest.mark.parametrize("change", [
    lambda source: source.replace("first()", "first(x=1)"),
    lambda source: source.replace("def first", "@decorator\ndef first"),
    lambda source: "import math\n" + source,
    lambda source: source + "\ndef third():\n    return 3\n",
    lambda source: source.replace("return 1", "return ("),
    lambda source: source.replace("return 1", "return 11"),
])
def test_python_rejects_concurrent_api_layout_syntax_and_same_definition_changes(change):
    base = "def first():\n    return 1\n\ndef second():\n    return 2\n"
    current = base.replace("return 1", "return 10")
    assert merge_python_ast(base, current, change(base)) is None


def test_python_rejects_method_signature_changes_on_different_classes():
    base = "class A:\n    def f(self):\n        return 1\n\nclass B:\n    def g(self):\n        return 2\n"
    assert merge_python_ast(base, base.replace("f(self)", "f(self, x)"), base.replace("return 2", "return 20")) is None


@pytest.mark.parametrize("candidate", ["def f(:", "return 1", "def f(): pass\ndef f(): pass"])
def test_python_rejects_invalid_or_ambiguous_sources(candidate):
    assert merge_python_ast(candidate, candidate, candidate) is None


def test_python_identical_edits_and_unchanged_branch_preserve_source():
    base = "# keep this comment\ndef f():\n    return 1\n"
    current = base.replace("return 1", "return 2")
    assert merge_python_ast(base, current, current) == current
    assert merge_python_ast(base, current, base) == current
    assert merge_python_ast(base, base, current) == current


@pytest.mark.parametrize("value", [None, True, "1", float("nan"), float("inf"), -float("inf")])
def test_numeric_constraints_reject_invalid_values(value):
    assert nonnegative("n")({"n": value}) is not None
    assert at_most("n", 10)({"n": value}) is not None


def test_numeric_constraints_validate_bounds_and_missing_fields():
    assert nonnegative("n")({"n": 0}) is None
    assert at_most("n", 10)({"n": 10}) is None
    assert nonnegative("n")({"n": -1})
    assert at_most("n", 10)({"n": 11})
    assert nonnegative("n")({})
    assert at_most("n", 10)({})
    with pytest.raises(ValueError):
        nonnegative()
    with pytest.raises(ValueError):
        at_most("n", float("nan"))


@pytest.mark.asyncio
async def test_quota_rejects_overflow_and_concurrent_type_change():
    for current in (1.7e308, 10 ** 400, True, "not a quota"):
        coordinator = CommitCoordinator(MemoryStore({"n": 0}), merger=QuotaMerger())
        first, second = await coordinator.begin(), await coordinator.begin()
        first.set("n", current)
        second.add("n", 1.7e308)
        await coordinator.commit(first)
        assert (await coordinator.commit(second)).status == "conflict"
        assert (await coordinator.snapshot()).versions == {"n": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("first_deltas", [{"primary": -2}, {"primary": -2, "backup": -1}])
async def test_multifield_quota_rebases_stale_and_fresh_fields(make_coordinator, first_deltas):
    coordinator = await make_coordinator(
        {"primary": 10, "backup": 8}, merger=QuotaMerger(),
        constraints=[nonnegative("primary", "backup")],
    )
    first, second = await coordinator.begin(), await coordinator.begin()
    for field, delta in first_deltas.items():
        first.add(field, delta)
    assert (second["primary"], second["backup"]) == (10, 8)
    second.add("primary", -3)
    second.add("backup", -2)
    assert (await coordinator.commit(first)).status == "committed"
    result = await coordinator.commit(second)
    assert result.status == "merged"
    snapshot = await coordinator.snapshot()
    assert snapshot.state == {"primary": 5, "backup": 6 + first_deltas.get("backup", 0)}
    assert snapshot.versions == {"primary": 2, "backup": 1 + int("backup" in first_deltas)}
    assert result.versions == snapshot.versions


@pytest.mark.asyncio
@pytest.mark.parametrize("set_first", [True, False])
async def test_multifield_quota_rejects_mixed_operations_atomically(make_coordinator, set_first):
    coordinator = await make_coordinator({"primary": 10, "backup": 8}, merger=QuotaMerger())
    first, second = await coordinator.begin(), await coordinator.begin()
    first.add("primary", -1)
    if set_first:
        second.set("backup", 6)
        second.add("primary", -2)
    else:
        second.add("primary", -2)
        second.set("backup", 6)
    await coordinator.commit(first)
    before = await coordinator.snapshot()
    result = await coordinator.commit(second)
    assert result.conflict.kind == "version"
    assert await coordinator.snapshot() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("constraint, backup_delta, expected_reason", [
    (nonnegative("primary", "backup"), -4, "backup must be a nonnegative number"),
    (lambda state: "reserve too low" if sum(state.values()) < 9 else None, -2, "reserve too low"),
])
async def test_multifield_quota_constraint_failure_rolls_back_every_field(
    make_coordinator, constraint, backup_delta, expected_reason,
):
    coordinator = await make_coordinator(
        {"primary": 10, "backup": 8}, merger=QuotaMerger(), constraints=[constraint],
    )
    first, second = await coordinator.begin(), await coordinator.begin()
    first.add("primary", -2)
    first.add("backup", -5)
    second.add("primary", -1)
    second.add("backup", backup_delta)
    assert (await coordinator.commit(first)).ok
    before = await coordinator.snapshot()
    result = await coordinator.commit(second)
    assert result.conflict.kind == "constraint"
    assert result.conflict.reason == expected_reason
    assert result.conflict.proposed == {"primary": 7, "backup": 3 + backup_delta}
    assert await coordinator.snapshot() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("observe_keys", [False, True])
async def test_multifield_quota_cannot_bypass_stale_external_reads(make_coordinator, observe_keys):
    coordinator = await make_coordinator(
        {"primary": 10, "backup": 8, "limit": 5}, merger=QuotaMerger(),
    )
    first, second = await coordinator.begin(), await coordinator.begin()
    if observe_keys:
        assert set(second) == {"primary", "backup", "limit"}
        first.set("new_policy", 1)
    else:
        assert second["limit"] == 5
        first.set("limit", 3)
    second.add("primary", -1)
    second.add("backup", -1)
    await coordinator.commit(first)
    before = await coordinator.snapshot()
    result = await coordinator.commit(second)
    assert result.conflict.kind == "version"
    assert result.conflict.keyset_changed is observe_keys
    assert await coordinator.snapshot() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("current", [True, "not a quota", None, 1.7e308, 10 ** 400])
async def test_multifield_quota_invalid_later_field_discards_partial_patch(make_coordinator, current):
    coordinator = await make_coordinator({"primary": 10, "backup": 0}, merger=QuotaMerger())
    first, second = await coordinator.begin(), await coordinator.begin()
    first.set("backup", current)
    second.add("primary", -1)
    second.add("backup", 1.7e308)
    await coordinator.commit(first)
    before = await coordinator.snapshot()
    result = await coordinator.commit(second)
    assert result.conflict.kind == "version"
    assert await coordinator.snapshot() == before


@pytest.mark.asyncio
async def test_multifield_quota_transfer_preserves_total_and_zero_delta(make_coordinator):
    coordinator = await make_coordinator(
        {"primary": 10, "backup": 0, "reserved": 2}, merger=QuotaMerger(),
        constraints=[nonnegative("primary", "backup"),
                     lambda state: None if sum(state.values()) == 12 else "total changed"],
    )
    first, second = await coordinator.begin(), await coordinator.begin()
    for tracker, amount in ((first, 2), (second, 3)):
        tracker.add("primary", -amount)
        tracker.add("backup", amount)
        tracker.add("reserved", 0)
    await coordinator.commit(first)
    assert (await coordinator.commit(second)).status == "merged"
    snapshot = await coordinator.snapshot()
    assert snapshot.state == {"primary": 5, "backup": 5, "reserved": 2}
    assert snapshot.versions == {"primary": 2, "backup": 2, "reserved": 2}


@pytest.mark.asyncio
async def test_multifield_quota_many_contenders_do_not_lose_deductions(make_coordinator):
    coordinator = await make_coordinator(
        {"primary": 16, "backup": 32}, merger=QuotaMerger(),
        constraints=[nonnegative("primary", "backup")],
    )
    trackers = await asyncio.gather(*(coordinator.begin() for _ in range(16)))
    for tracker in trackers:
        tracker.add("primary", -1)
        tracker.add("backup", -2)
    results = await asyncio.gather(*(coordinator.commit(tracker) for tracker in trackers))
    assert sum(result.status == "committed" for result in results) == 1
    assert sum(result.status == "merged" for result in results) == 15
    snapshot = await coordinator.snapshot()
    assert snapshot.state == {"primary": 0, "backup": 0}
    assert snapshot.versions == {"primary": 16, "backup": 16}
