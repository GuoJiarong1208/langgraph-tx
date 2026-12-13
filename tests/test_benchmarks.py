import json
from asyncio import get_running_loop
from io import StringIO
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from agentos import RepairAnswer
from benchmarks import model, python_replay, retail


@pytest.mark.asyncio
async def test_retail_pairs_model_arms_and_keeps_rule_arm_separate(tmp_path, monkeypatch):
    prompts = []

    def request(messages, max_tokens, timeout):
        prompts.append(messages[0]["content"])
        assert 0 < timeout <= 30
        return RepairAnswer({"primary": 0, "backup": 5}, 12, 5), True

    monkeypatch.setattr(model, "live_model", request)
    window = retail.Window(1, "sku", {"first": 5, "second": 5})
    rows = {
        arm: await retail.run_window(tmp_path / "stock.db", window, 2, arm, 0, True)
        for arm in retail._MODEL_ARMS
    }
    assert [row["fulfilled"] for row in rows.values()] == [2, 2, 2]
    assert [row["hard_conflicts"] for row in rows.values()] == [1, 1, 1]
    assert [row["violations"] for row in rows.values()] == [0, 0, 0]
    assert [row["queries"] for row in rows.values()] == [2, 3, 2]
    assert [row["model_calls"] for row in rows.values()] == [1, 1, 0]
    assert "prior allocation" in prompts[0]
    assert "prior allocation" not in prompts[1]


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
async def test_native_langgraph_channels_fail_or_violate_without_agentos(tmp_path, monkeypatch):
    async def no_agentos_store(*args, **kwargs):
        pytest.fail("Native LangGraph arms must not open the AgentOS SQLiteStore")

    monkeypatch.setattr(retail.SQLiteStore, "open", no_agentos_store)
    window = retail.Window(1, "sku", {"first": 1, "second": 4})
    rows = {
        arm: await retail.run_window(tmp_path / "unused.db", window, 2, arm, 0, False)
        for arm in retail._NATIVE_ARMS
    }

    last_value = rows["langgraph_last_value"]
    assert last_value["status"] == "error"
    assert last_value["error_type"] == "InvalidUpdateError"
    assert last_value["graph_errors"] == 1
    assert last_value["fulfilled"] == 0
    assert last_value["violations"] is None
    assert last_value["final_stock"] is None

    reducer = rows["langgraph_reducer"]
    assert reducer["status"] == "completed"
    assert reducer["graph_errors"] == 0
    assert reducer["fulfilled_orders"] == ["first", "second"]
    assert reducer["initial_stock"] == {"primary": 4, "backup": 1}
    assert reducer["final_stock"] == {"primary": -1, "backup": 1}
    assert reducer["violations"] == 1
    assert reducer["hard_conflicts"] == 0

    report = retail.summary(list(rows.values()))
    assert report["langgraph_last_value/2"]["violation_checks"] == 0
    assert report["langgraph_last_value/2"]["graph_errors"] == 1
    assert report["langgraph_reducer/2"]["violation_checks"] == 1
    assert report["langgraph_reducer/2"]["violations"] == 1
