import json
import re
from asyncio import get_running_loop
from io import StringIO
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from agentos import RepairAnswer
from benchmarks import contention, model, python_replay, retail, stats


def _fake_retail_model(prompts: list[str]):
    def request(messages, max_tokens, timeout):
        prompt = messages[0]["content"]
        prompts.append(prompt)
        assert 0 < timeout <= 60
        quantity = int(re.search(r"Fulfill order quantity (\d+)\.", prompt).group(1))
        stock = json.loads(re.search(r"Current inventory is (\{[^}]+\})\.", prompt).group(1))
        from_primary = min(stock["primary"], quantity)
        return RepairAnswer({"primary": from_primary, "backup": quantity - from_primary}, 12, 5), True

    return request


@pytest.mark.asyncio
async def test_retail_runs_llm_protocol_arms_and_verifies_cache_reuse(tmp_path, monkeypatch):
    prompts: list[str] = []
    monkeypatch.setattr(model, "live_model", _fake_retail_model(prompts))
    window = retail.Window(1, "85123A", {"first": 5, "second": 5}, "HEART T-LIGHT HOLDER", 2.55)
    arms = ("two_pl", "full_rerun", "merge_only", "local_repair")
    prompts_by_arm = {}
    rows = {}
    for arm in arms:
        start = len(prompts)
        rows[arm] = await retail.run_window(tmp_path / "stock.db", window, 2, arm)
        prompts_by_arm[arm] = prompts[start:]

    assert rows["two_pl"]["fulfilled"] == 2
    assert rows["two_pl"]["hard_conflicts"] == 0
    assert rows["two_pl"]["violations"] == 0
    assert rows["two_pl"]["queries"] == 2
    assert rows["two_pl"]["model_calls"] == 2

    assert rows["merge_only"]["fulfilled"] == 1
    assert rows["merge_only"]["hard_conflicts"] == 1
    assert rows["merge_only"]["violations"] == 0
    assert rows["merge_only"]["queries"] == 2
    assert rows["merge_only"]["model_calls"] == 2

    assert rows["full_rerun"]["fulfilled"] == 2
    assert rows["full_rerun"]["hard_conflicts"] == 1
    assert rows["full_rerun"]["violations"] == 0
    assert rows["full_rerun"]["queries"] == 3
    assert rows["full_rerun"]["model_calls"] == 3
    assert all("prior allocation" not in p for p in prompts_by_arm["full_rerun"])

    assert rows["local_repair"]["fulfilled"] == 2
    assert rows["local_repair"]["hard_conflicts"] == 1
    assert rows["local_repair"]["violations"] == 0
    assert rows["local_repair"]["queries"] == 2
    assert rows["local_repair"]["model_calls"] == 3
    assert any("prior allocation" in p for p in prompts_by_arm["local_repair"])
    assert any("HEART T-LIGHT HOLDER" in p and "£2.55" in p for p in prompts_by_arm["local_repair"])


@pytest.mark.asyncio
@pytest.mark.parametrize("truncate_last", [False, True])
async def test_python_split_only_publishes_complete_candidate(tmp_path, monkeypatch, truncate_last):
    filler = "".join(f"# {index}\n" for index in range(8))
    base = "a = 0\n" + filler + "b = 0\n"
    left = "a = 1\n" + filler + "b = 1\n"
    right = "a = 2\n" + filler + "b = 2\n"
    expected = "a = 3\n" + filler + "b = 3\n"
    calls = []

    def request(messages, max_tokens, timeout):
        prompt = messages[0]["content"]
        assert max_tokens == 8192 and 0 < timeout <= 120
        calls.append(prompt)
        if "complete merged Python file" in prompt:
            return RepairAnswer({"source": expected}, 7, 3), True
        regions = json.loads(prompt.split("\n", 1)[1])
        assert [region["block"] for region in regions] == {1: [0, 1], 2: [0], 3: [1]}[len(calls)]
        for region in regions:
            assert region["conflict"].count("AGENTOS_CURRENT") == 1
            assert "AGENTOS_" not in region["before"] + region["after"]
        if len(calls) == 1 or (len(calls) == 3 and truncate_last):
            return RepairAnswer(None, 7, 8192, failure="model_output_truncated"), True
        return RepairAnswer({"replacements": ["a = 3" if len(calls) == 2 else "b = 3"]}, 7, 3), True

    monkeypatch.setattr(model, "live_model", request)
    args = (tmp_path, "sample", "code.py", (base, left, right, expected), True)
    local = await python_replay.replay(*args)
    whole = await python_replay.replay(*args, arm="whole_file")
    assert local["model_calls"] == 3
    assert local["truncations"] == (2 if truncate_last else 1)
    assert local["tokens"] >= 8192
    assert local["publication_matches_committed_version"]
    assert local["matches_historical_merge_ast"] is not truncate_last
    assert whole["matches_historical_merge_ast"]
    assert whole["model_calls"] == 1
    if truncate_last:
        assert local["status"] == "conflict"
        assert local["recovery"]["failure"] == "model_output_truncated"
        assert not local["recovery"]["fallback"]
        store = await python_replay.SQLiteStore.open(tmp_path / "replay.db", "sample/local_repair", {})
        assert (await store.snapshot()).state["file"] == left


@pytest.mark.asyncio
async def test_python_report_keeps_other_pairs_when_one_arm_fails(tmp_path, monkeypatch):
    dataset = tmp_path / "cases.csv"
    dataset.write_text(
        "id,programming_language,sample_type\nfirst,python,merge\nbad,python,merge\nlast,python,merge\n",
        encoding="utf-8",
    )

    def load(row, cache):
        base = "x = 0\0\n" if row["id"] == "bad" else "x = 0\n"
        return "code.py", (base, "x = 1\n", "x = 2\n", "x = 3\n")

    def request(messages, max_tokens, timeout):
        prompt = messages[0]["content"]
        if "complete merged Python file" in prompt:
            return RepairAnswer({"source": "x = 3\n"}), True
        return RepairAnswer({"replacements": ["x = 3"]}), True

    monkeypatch.setattr(python_replay, "load_replay", load)
    monkeypatch.setattr(model, "live_model", request)
    output = tmp_path / "result.json"
    await python_replay.main(SimpleNamespace(
        dataset=dataset, cache=tmp_path / "cache", output=output, model=True, limit=3, pytest_project=[],
    ))
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["incomplete_cases"] == 1
    assert {row["id"] for row in report["cases"] if row["pair_complete"]} == {"first", "last"}
    assert [row["arm"] for row in report["cases"] if row["status"] == "replay_error"] == ["local_repair"]
    assert {arm: row["hard_conflicts"] for arm, row in report["summary"].items()} == {
        "local_repair": 2, "whole_file": 2,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [3, 4])
async def test_python_replay_runs_project_pytest_before_publication(tmp_path, monkeypatch, value):
    project = tmp_path / "project"
    project.mkdir()
    (project / "calc.py").write_text("result = 3\n", encoding="utf-8")
    (project / "test_calc.py").write_text(
        "from calc import result\n\ndef test_result():\n    assert result == 3\n", encoding="utf-8",
    )
    case_id, checkout = python_replay.parse_pytest_project(f"case={project}")

    def request(*args):
        return RepairAnswer({"source": f"result = {value}\n"}), True

    monkeypatch.setattr(model, "live_model", request)
    contents = tuple(f"result = {number}\n" for number in range(4))
    row = await python_replay.replay(
        tmp_path, case_id, "calc.py", contents, True, arm="whole_file", pytest_project=checkout,
    )
    assert row["validation"] == "pytest"
    assert row["publication_matches_committed_version"]
    if value == 3:
        assert row["status"] == "committed"
        assert row["matches_historical_merge_ast"]
    else:
        assert row["status"] == "conflict"
        assert row["conflict_reason"] == "Python regression test failed"
        store = await python_replay.SQLiteStore.open(tmp_path / "replay.db", "case/whole_file", {})
        assert (await store.snapshot()).state["file"] == contents[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_after", ["2", "120"])
async def test_http_retry_waits_or_stops_within_deadline(monkeypatch, retry_after):
    calls = 0
    waits = []
    budget = model.ModelBudget(30)

    def request(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise HTTPError(
                "https://example.invalid", 429, "rate limited", {"Retry-After": retry_after}, None,
            )
        return RepairAnswer({"source": "x = 1"}), True

    async def sleep(delay):
        waits.append(delay)
        budget.retry_at = get_running_loop().time()

    monkeypatch.setattr(model, "live_model", request)
    monkeypatch.setattr(model.asyncio, "sleep", sleep)
    assert (await budget.request("merge", 120)).failure == "model_http_429"
    answer = await budget.request("merge", 120)
    if retry_after == "2":
        assert answer.plan == {"source": "x = 1"}
        assert calls == 2
        assert waits == pytest.approx([2], abs=0.1)
    else:
        assert answer.failure == "model_deadline_exceeded"
        assert calls == 1
        assert waits == []


@pytest.mark.asyncio
async def test_request_deadline_stops_new_calls_and_keeps_usage_unknown(monkeypatch):
    def request(*args):
        raise TimeoutError

    monkeypatch.setattr(model, "live_model", request)
    budget = model.ModelBudget(30)
    assert (await budget.request("merge", 120)).failure == "model_deadline_exceeded"
    budget.deadline = get_running_loop().time() - 1
    assert (await budget.request("merge", 120)).failure == "model_deadline_exceeded"
    assert budget.report()["model_calls"] == 1
    assert budget.report()["model_usage_unknown"] == 1


@pytest.mark.asyncio
async def test_oversized_single_block_stops_before_model_request():
    marked = "<<<<<<<<<<<< AGENTOS_CURRENT\n" + "a" * 16000 + "\n>>>>>>>>>>>> AGENTOS_PROPOSAL\n"
    budget = model.ModelBudget(120)
    answer = await python_replay.repair_blocks(marked, "example.py", budget)
    assert answer.failure == "conflict_block_too_large"
    assert not answer.retryable
    assert budget.calls == 0


def test_model_classifies_length_before_parsing(monkeypatch):
    response = {
        "choices": [{"finish_reason": "length", "message": {"content": '{"source": "incomplete'}}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 8192},
    }
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-placeholder")
    monkeypatch.setattr(model, "urlopen", lambda *args, **kwargs: StringIO(json.dumps(response)))
    answer, known = model.live_model([], 8192, 1)
    assert known
    assert answer.failure == "model_output_truncated"
    assert answer.output_tokens == 8192


@pytest.mark.asyncio
async def test_native_langgraph_channels_fail_or_reject_without_agentos(tmp_path, monkeypatch):
    async def no_agentos_store(*args, **kwargs):
        pytest.fail("Native LangGraph arms must not open the AgentOS SQLiteStore")

    prompts: list[str] = []
    monkeypatch.setattr(model, "live_model", _fake_retail_model(prompts))
    monkeypatch.setattr(retail.SQLiteStore, "open", no_agentos_store)
    window = retail.Window(1, "sku", {"first": 1, "second": 4})
    rows = {
        arm: await retail.run_window(tmp_path / "unused.db", window, 2, arm)
        for arm in retail._NATIVE_ARMS
    }

    last_value = rows["langgraph_last_value"]
    assert last_value["status"] == "error"
    assert last_value["error_type"] == "InvalidUpdateError"
    assert last_value["graph_errors"] == 1
    assert last_value["fulfilled"] == 0
    assert last_value["violations"] is None
    assert last_value["final_stock"] is None
    assert last_value["queries"] == 2
    assert last_value["model_calls"] == 2

    reducer = rows["langgraph_reducer"]
    assert reducer["status"] == "rejected"
    assert reducer["accepted"] is False
    assert reducer["graph_errors"] == 0
    assert reducer["fulfilled_orders"] == []
    assert reducer["initial_stock"] == {"primary": 4, "backup": 1}
    assert reducer["final_stock"] == {"primary": 4, "backup": 1}
    assert reducer["violations"] == 0
    assert reducer["constraint_rejections"] == 1
    assert reducer["hard_conflicts"] == 0
    assert reducer["queries"] == 2
    assert reducer["model_calls"] == 2

    report = retail.summary(list(rows.values()))
    assert report["langgraph_last_value/2"]["violation_checks"] == 0
    assert report["langgraph_last_value/2"]["graph_errors"] == 1
    assert report["langgraph_last_value/2"]["crash_rate"] == 1.0
    assert report["langgraph_last_value/2"]["completion_rate"] == 0.0
    assert report["langgraph_reducer/2"]["violation_checks"] == 1
    assert report["langgraph_reducer/2"]["violations"] == 0
    assert report["langgraph_reducer/2"]["violation_rate"] == 0.0
    assert report["langgraph_reducer/2"]["completion_rate"] == 0.0
    assert report["langgraph_reducer/2"]["constraint_rejections"] == 1


def test_paired_statistics_wilcoxon_and_mcnemar():
    desc = stats.descriptive_stats([10, 20, 30, 40, 50])
    assert desc["median"] == 30.0
    assert desc["iqr"] == 20.0
    # 10 paired samples where treatment is strictly smaller than control
    w = stats.wilcoxon_signed_rank([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
    assert w["median_diff"] == -4.0
    assert w["p_value"] < 0.01 and w["significant_005"]
    m = stats.mcnemar_test([0] * 10, [1] * 10)
    assert m["treatment_only"] == 0 and m["control_only"] == 10
    assert m["p_value"] < 0.01 and m["significant_005"]


@pytest.mark.asyncio
async def test_retail_2x2_orthogonal_ablation_and_random_sampling(tmp_path, monkeypatch):
    prompts: list[str] = []
    monkeypatch.setattr(model, "live_model", _fake_retail_model(prompts))
    pool = [retail.Window(day, f"sku{day}", {f"o{i}": 2 for i in range(4)}) for day in range(10)]
    s1 = retail.sample_windows(pool, 4, 3, seed=42)
    s2 = retail.sample_windows(pool, 4, 3, seed=42)
    s3 = retail.sample_windows(pool, 4, 3, seed=99)
    assert [w.sku for w in s1] == [w.sku for w in s2]
    assert [w.sku for w in s1] != [w.sku for w in s3]

    # N=4 window with orders [6, 2, 2, 2]: primary=6, backup=6 exercises both QuotaMerger and local repair.
    window = retail.Window(1, "sku", {"o0": 6, "o1": 2, "o2": 2, "o3": 2})
    rows = []
    for arm in ("full_rerun", "repair_only", "merge_plus_rerun", "local_repair"):
        rows.append(await retail.run_window(tmp_path / "ablation.db", window, 4, arm))
    by_arm = {row["arm"]: row for row in rows}
    assert all(row["violations"] == 0 and row["fulfilled"] == 4 for row in rows)
    assert all(row["queries"] >= 4 for row in rows)
    assert by_arm["local_repair"]["queries"] <= by_arm["full_rerun"]["queries"]
    assert by_arm["repair_only"]["queries"] <= by_arm["full_rerun"]["queries"]
    assert by_arm["full_rerun"]["queries"] > 4
    assert all("repair_attempts" in row and "serial_fallbacks" in row for row in rows)
    tests = stats.build_hypothesis_tests(rows, unit_key="window", group_key="agents", rerun_arm="full_rerun")
    assert "H3.2_merger_effect_with_repair" in tests["N=4"]
    assert "H3.3_repair_effect_with_merger" in tests["N=4"]


@pytest.mark.asyncio
async def test_contention_unified_main_and_ablation_arms(tmp_path):
    ops = [("slot_0", 4), ("slot_0", 3), ("slot_0", 3), ("slot_1", 2)]
    initial = {"slot_0": 6, "slot_1": 10}
    rows = []
    for arm in contention.ALL_ARMS:
        rows.append(await contention.run_trial(tmp_path / "c.db", arm, 4, 0, ops, initial, 0.0, 4, False))
    by_arm = {row["arm"]: row for row in rows}
    assert by_arm["langgraph_last_value"]["graph_errors"] == 1
    assert by_arm["langgraph_reducer"]["status"] == "rejected"
    assert by_arm["langgraph_reducer"]["accepted"] is False
    assert by_arm["langgraph_reducer"]["violations"] == 0
    assert by_arm["langgraph_reducer"]["constraint_rejections"] == 1
    for safe_arm in ("two_pl", "full_rerun", "repair_only", "merge_plus_rerun", "merge_only", "local_repair"):
        assert by_arm[safe_arm]["violations"] == 0
    rep = contention.summary(rows)
    assert rep["langgraph_last_value/4"]["crash_rate"] == 1.0
    assert rep["langgraph_reducer/4"]["violation_rate"] == 0.0
    assert rep["langgraph_reducer/4"]["completion_rate"] == 0.0
    assert rep["langgraph_reducer/4"]["constraint_rejections"] == 1
    assert rep["local_repair/4"]["total_time_ms"]["iqr"] == 0.0
    h = stats.build_hypothesis_tests(
        rows, unit_key="trial", group_key="agents", rerun_arm="full_rerun", include_tokens=False, include_queries=False,
    )
    assert "H1.1_crash_vs_langgraph_last_value" in h["N=4"]
    assert "H1.2_violation_vs_langgraph_reducer" in h["N=4"]
    assert "H2.1_total_time_vs_two_pl" in h["N=4"]


@pytest.mark.asyncio
async def test_python_replay_native_and_two_pl_arms(tmp_path, monkeypatch):
    def request(*args):
        return RepairAnswer({"source": "x = 3\n"}, 10, 4), True

    monkeypatch.setattr(model, "live_model", request)
    contents = ("x = 0\n", "x = 1\n", "x = 2\n", "x = 3\n")
    lv = await python_replay.replay(tmp_path, "c1", "code.py", contents, True, arm="langgraph_last_value")
    red = await python_replay.replay(tmp_path, "c1", "code.py", contents, True, arm="langgraph_reducer")
    tpl = await python_replay.replay(tmp_path, "c1", "code.py", contents, True, arm="two_pl")
    assert lv["status"] == "error" and lv["graph_errors"] == 1 and lv["error_type"] == "InvalidUpdateError"
    assert red["status"] == "completed" and red["violations"] == 1
    assert tpl["status"] == "committed" and tpl["violations"] == 0 and tpl["matches_historical_merge_ast"]


@pytest.mark.asyncio
async def test_model_reducer_accepts_valid_complementary_allocations(tmp_path, monkeypatch):
    calls = 0

    def request(messages, max_tokens, timeout):
        nonlocal calls
        calls += 1
        assert "Business constraint" in messages[0]["content"]
        plan = {"primary": 5, "backup": 0} if calls == 1 else {"primary": 0, "backup": 5}
        return RepairAnswer(plan), True

    monkeypatch.setattr(model, "live_model", request)
    row = await retail.run_window(
        tmp_path / "valid.db", retail.Window(1, "sku", {"first": 5, "second": 5}),
        2, "langgraph_reducer",
    )

    assert row["status"] == "completed"
    assert row["accepted"] is True
    assert row["fulfilled"] == 2
    assert row["final_stock"] == {"primary": 0, "backup": 0}
    assert row["violations"] == 0
    assert row["constraint_rejections"] == 0

    # Verify McNemar completion & rejection tests against validated langgraph_reducer
    paired_rows = []
    for day in range(16):
        paired_rows.append({
            "window": f"{day}/sku", "arm": "local_repair", "agents": 2,
            "fulfilled": 2, "violations": 0, "graph_errors": 0, "constraint_rejections": 0,
            "elapsed_ms": 100.0, "tokens": 50, "queries": 2,
        })
        paired_rows.append({
            "window": f"{day}/sku", "arm": "langgraph_reducer", "agents": 2,
            "fulfilled": 0, "violations": 0, "graph_errors": 0, "constraint_rejections": 1,
            "elapsed_ms": 80.0, "tokens": 40, "queries": 2,
        })
    h = stats.build_hypothesis_tests(paired_rows, unit_key="window", group_key="agents")
    assert h["N=2"]["H1.2_completion_vs_langgraph_reducer"]["treatment_only"] == 16
    assert h["N=2"]["H1.2_completion_vs_langgraph_reducer"]["significant_005"]
    assert h["N=2"]["H1.2_rejection_vs_langgraph_reducer"]["control_only"] == 16
    assert h["N=2"]["H1.2_rejection_vs_langgraph_reducer"]["significant_005"]


@pytest.mark.asyncio
async def test_retail_shared_initial_llm_batch_replays_fairly_and_accounts_tokens(tmp_path, monkeypatch):
    prompts: list[str] = []
    monkeypatch.setattr(model, "live_model", _fake_retail_model(prompts))
    window = retail.Window(1, "85123A", {"first": 5, "second": 5}, "HEART T-LIGHT HOLDER", 2.55)

    # Round-1 real LLM calls happen exactly once (2 calls for 2 orders).
    batch = await retail.collect_initial_proposals(window, 2)
    assert len(prompts) == 2
    assert batch.model_report["model_calls"] == 2
    assert batch.model_report["input_tokens"] == 24
    assert batch.model_report["output_tokens"] == 10
    assert batch.proposals["first"].plan == {"primary": 5, "backup": 0}
    assert batch.proposals["second"].plan == {"primary": 5, "backup": 0}

    # Concurrent arms reuse batch without extra Round-1 live_model calls, while still accounting Round-1 cost.
    lv = await retail.run_window(tmp_path / "s.db", window, 2, "langgraph_last_value", initial_batch=batch)
    red = await retail.run_window(tmp_path / "s.db", window, 2, "langgraph_reducer", initial_batch=batch)
    mo = await retail.run_window(tmp_path / "s.db", window, 2, "merge_only", initial_batch=batch)
    assert len(prompts) == 2  # Zero extra LLM calls for non-repair arms!
    assert lv["replayed_initial_proposals"] is True and lv["model_calls"] == 2 and lv["tokens"] == 34
    assert red["replayed_initial_proposals"] is True and red["status"] == "rejected" and red["model_calls"] == 2
    assert mo["replayed_initial_proposals"] is True and mo["fulfilled"] == 1 and mo["model_calls"] == 2

    # local_repair and full_rerun only spend 1 live LLM call each (for conflict repair), total model_calls = 3.
    lr = await retail.run_window(tmp_path / "s.db", window, 2, "local_repair", initial_batch=batch)
    assert len(prompts) == 3
    assert lr["replayed_initial_proposals"] is True and lr["fulfilled"] == 2
    assert lr["queries"] == 2 and lr["model_calls"] == 3 and lr["tokens"] == 51

    fr = await retail.run_window(tmp_path / "s.db", window, 2, "full_rerun", initial_batch=batch)
    assert len(prompts) == 4
    assert fr["replayed_initial_proposals"] is True and fr["fulfilled"] == 2
    assert fr["queries"] == 3 and fr["model_calls"] == 3 and fr["tokens"] == 51

    # two_pl ignores initial_batch and calls the LLM live sequentially on up-to-date stock (2 calls).
    tpl = await retail.run_window(tmp_path / "s.db", window, 2, "two_pl", initial_batch=batch)
    assert len(prompts) == 6
    assert tpl["replayed_initial_proposals"] is False and tpl["fulfilled"] == 2
    assert tpl["hard_conflicts"] == 0 and tpl["model_calls"] == 2 and tpl["tokens"] == 34


def test_holm_adjust_controls_familywise_significance():
    assert stats.holm_adjust([0.01, 0.02, 0.03]) == pytest.approx([0.03, 0.04, 0.04])
    assert stats.holm_adjust([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])


@pytest.mark.asyncio
async def test_contention_reducer_accepts_valid_deductions(tmp_path):
    row = await contention.run_trial(
        tmp_path / "valid.db", "langgraph_reducer", 2, 0,
        [("slot_0", 1), ("slot_1", 2)], {"slot_0": 6, "slot_1": 10}, 0.0, 4, False,
    )

    assert row["status"] == "completed"
    assert row["accepted"] is True
    assert row["fulfilled"] == 2
    assert row["violations"] == 0
    assert row["constraint_rejections"] == 0


@pytest.mark.asyncio
async def test_two_pl_falls_back_to_block_repair_after_whole_file_truncation(tmp_path, monkeypatch):
    calls = []

    def request(messages, max_tokens, timeout):
        prompt = messages[0]["content"]
        calls.append(prompt)
        if "complete merged Python file" in prompt:
            return RepairAnswer(None, output_tokens=8192, failure="model_output_truncated"), True
        assert '"replacements"' in prompt
        return RepairAnswer({"replacements": ["x = 3"]}), True

    monkeypatch.setattr(model, "live_model", request)
    row = await python_replay.replay(
        tmp_path, "truncate", "code.py", ("x = 0\n", "x = 1\n", "x = 2\n", "x = 3\n"),
        True, arm="two_pl",
    )

    assert row["status"] == "committed"
    assert row["matches_historical_merge_ast"] is True
    assert row["publication_matches_committed_version"] is True
    assert row["model_calls"] == 2
    assert row["truncations"] == 1
    assert len(calls) == 2
