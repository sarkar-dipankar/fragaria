import asyncio
import json
import sqlite3
from contextlib import closing
from unittest.mock import AsyncMock

import pytest


def test_init_db_creates_cot_paths(core):
    with closing(sqlite3.connect(core.config["database"]["path"])) as connection:
        table = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'cot_paths'"
        ).fetchone()
    assert table == ("cot_paths",)


def test_update_cot_scores_inserts_then_averages(core):
    paths = [{"method": "decompose"}]
    query = "SELECT problem_type, method, score, uses FROM cot_paths"
    with closing(sqlite3.connect(core.config["database"]["path"])) as connection:
        asyncio.run(core.update_cot_scores("math", paths, {"decompose": 4.0}))
        assert connection.execute(query).fetchall() == [("math", "decompose", 4.0, 1)]

        asyncio.run(core.update_cot_scores("math", paths, {"decompose": 9.0}))
        assert connection.execute(query).fetchall() == [("math", "decompose", 6.5, 2)]


def test_select_cot_paths_returns_three_placeholders_on_empty_db(core):
    paths = core.select_cot_paths("math")
    assert len(paths) == 3
    for path in paths:
        assert path["method"].startswith("New exploratory path ")
        assert path["score"] == 0
        assert path["uses"] == 0


@pytest.mark.parametrize("stored_count", [0, 1, 3])
@pytest.mark.parametrize("generated_count", [3, 5])
def test_reasoning_runs_three_paths_and_generates_only_missing_slots(
    core, monkeypatch, stored_count, generated_count
):
    with sqlite3.connect(core._get_db_path()) as connection:
        connection.executemany(
            "INSERT INTO cot_paths VALUES (?, ?, ?, ?)",
            [("test problem", f"stored-{i}", 7.0, 1)
             for i in range(stored_count)],
        )
    ran = []
    prompts = []

    async def fake_api(model, system_prompt, user_prompt):
        prompts.append((model, user_prompt))
        if model == "classify":
            return json.dumps({"problem_type": "test problem"})
        if model == "generate":
            # Model output can exceed the requested number of approaches.
            return json.dumps({"approaches": [
                {"method": f"new-{i}"} for i in range(generated_count)
            ]})
        if model == "adapt":
            path = user_prompt.split("Original approach: ", 1)[1]
            return path.split("\n\nCurrent problem:", 1)[0]
        if model == "combine":
            return json.dumps({"results": {
                method: f"answer-{method}" for method in ran
            }})
        if model == "evaluate":
            return json.dumps({method: 7.0 for method in ran})
        raise AssertionError(f"Unexpected model call: {model}")

    async def fake_run(session, text, path, problem_type, system_prompt):
        ran.append(path["method"])
        return {"method": path, "result": "test answer"}

    monkeypatch.setattr(core, "call_openai_api", fake_api)
    monkeypatch.setattr(core, "run_cot_path", fake_run)
    generate = AsyncMock(wraps=core.generate_cot_paths)
    monkeypatch.setattr(core, "generate_cot_paths", generate)

    result = asyncio.run(core.parallel_cot_reasoning("test input"))

    assert len(ran) == 3
    assert set(ran) == (
        {f"stored-{i}" for i in range(stored_count)}
        | {f"new-{i}" for i in range(3 - stored_count)}
    )
    assert result["problem_type"] == "test problem"
    assert set(result["all_results"]) == set(ran)
    if stored_count < 3:
        generate.assert_awaited_once_with("test input", "test problem", n=3 - stored_count)
        generation_prompts = [prompt for model, prompt in prompts if model == "generate"]
        assert len(generation_prompts) == 1
        assert f"list of {3 - stored_count} different" in generation_prompts[0]
    else:
        generate.assert_not_awaited()
    with sqlite3.connect(core._get_db_path()) as connection:
        rows = connection.execute("SELECT method, uses FROM cot_paths").fetchall()
    assert dict(rows) == {
        method: 2 if method.startswith("stored-") else 1 for method in ran
    }


def _run_with_evaluation(core, monkeypatch, scores, results=None):
    """Reason over new methods A and B with the given evaluator output."""
    replies = {
        "classify": {"problem_type": "test problem"},
        "generate": {"approaches": [{"method": "Method A"}, {"method": "Method B"}]},
        "combine": {"results": results or {"Method A": "answer A", "Method B": "answer B"}},
        "evaluate": scores,
    }

    async def fake_api(model, system_prompt, user_prompt):
        return json.dumps(replies[model])

    async def fake_run(session, text, path, problem_type, system_prompt):
        return {"method": path, "result": "test answer"}

    monkeypatch.setattr(core, "call_openai_api", fake_api)
    monkeypatch.setattr(core, "run_cot_path", fake_run)
    result = asyncio.run(core.parallel_cot_reasoning("test input"))
    with sqlite3.connect(core._get_db_path()) as connection:
        stored = dict(connection.execute("SELECT method, score FROM cot_paths").fetchall())
    return result["result"], stored


@pytest.mark.parametrize("scores, answer, stored", [
    # A method the evaluator dropped or renamed keeps no score.
    ({"Method A": 6}, "answer A", {"Method A": 6}),
    ({"Method A": 6, "Second method": 9}, "answer A", {"Method A": 6}),
    ({"method a": 6, "METHOD B ": 8}, "answer B", {"Method A": 6, "Method B": 8}),
    ({"Method A": "8/10", "Method B": "7.5"}, "answer A", {"Method A": 8, "Method B": 7.5}),
    ({"Method A": "90/100", "Method B": "8/10"}, "answer A", {"Method A": 9, "Method B": 8}),
    # Text scores compare as numbers.
    ({"Method A": "9", "Method B": "10"}, "answer B", {"Method A": 9, "Method B": 10}),
    ({"Method A": "good", "Method B": None}, "answer A", {}),
    ({"Method A": "3/0", "Method B": 4}, "answer B", {"Method B": 4}),
    # An exact name wins over one that differs in case.
    (
        {"Method A": 4, "method a": 10, "Method B": 8},
        "answer B",
        {"Method A": 4, "Method B": 8},
    ),
    # A score off the 0 to 10 scale is no score.
    ({"Method A": "12/10", "Method B": 8}, "answer B", {"Method B": 8}),
    ({"Method A": 12, "Method B": 8}, "answer B", {"Method B": 8}),
    # The best scored method has no result, so the first one is used.
    ({"Method A": 4, "Method B": 8, "Method C": 9}, "answer A", {"Method A": 4, "Method B": 8}),
    ([7, 8], "answer A", {}),
])
def test_reasoning_accepts_mismatched_or_malformed_scores(
    core, monkeypatch, scores, answer, stored
):
    assert _run_with_evaluation(core, monkeypatch, scores) == (answer, stored)


def test_reasoning_falls_back_to_the_first_result_when_the_best_has_none(core, monkeypatch):
    results = {"Renamed A": "answer A", "Renamed B": "answer B"}
    answer, stored = _run_with_evaluation(
        core, monkeypatch, {"Method A": 5, "Method B": 9}, results
    )
    assert answer == "answer A"
    assert stored == {"Method A": 5, "Method B": 9}


@pytest.mark.parametrize("scores", [
    {"method b": "8/10"},
    {"Method A": "12/10", "Method B": 8},
])
def test_unscored_path_logs_a_warning_and_keeps_its_stored_average(core, caplog, scores):
    with sqlite3.connect(core._get_db_path()) as connection:
        connection.execute("INSERT INTO cot_paths VALUES ('test problem', 'Method A', 7.0, 2)")
    paths = [{"method": "Method A"}, {"method": "Method B"}]
    asyncio.run(core.update_cot_scores("test problem", paths, scores))
    with sqlite3.connect(core._get_db_path()) as connection:
        rows = connection.execute("SELECT method, score, uses FROM cot_paths").fetchall()
    assert sorted(rows) == [("Method A", 7.0, 2), ("Method B", 8.0, 1)]
    assert "Method A" in caplog.text
    assert "Method B" not in caplog.text
