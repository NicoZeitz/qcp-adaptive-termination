"""Boundary logging records identities from the active ranking."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from qcp_adaptive_termination.embedding import VectorIndex
from qcp_adaptive_termination.models import DataAgent
from qcp_adaptive_termination.models.agent import AgentRegistryData, ColumnDescription, TableDescription
from qcp_adaptive_termination.stages.discovery import _llm_steps, discovery_filter


def _registry(names):
    column = ColumnDescription("value", "Stored value.", "value")
    table = TableDescription("items", "Items.", "items", {"value": column})
    return {
        name: AgentRegistryData("Items.", "items", ["Text-to-SQL"], {"items": table})
        for name in names
    }


def _response(decisions, expand_to_rank=None):
    return SimpleNamespace(output=_llm_steps.BoundaryResult(
        decisions=[{"rank": rank, "is_relevant": relevant} for rank, relevant in decisions],
        expand_to_rank=expand_to_rank,
    ))


def test_boundary_log_records_ties_expansions_and_ignored_revisions(monkeypatch, tmp_path, caplog):
    names = ["A9", "A2", "A7"]
    registry = _registry(names)
    index = VectorIndex.build([
        (("A9", "items", "value"), np.array([0.0, 0.0])),
        (("A2", "items", "value"), np.array([0.0, 0.0])),
        (("A7", "items", "value"), np.array([1.0, 0.0])),
    ])
    responses = AsyncMock(side_effect=[
        _response([(1, True), (2, False)], expand_to_rank=3),
        _response([(1, False), (3, True)]),
    ])
    monkeypatch.setattr(_llm_steps.runner, "run_llm", responses)
    monkeypatch.setattr(_llm_steps.context, "get_output_dir", lambda: tmp_path)
    boundary_log = {"round": 4, "searches": []}
    with caplog.at_level("INFO"):
        result = asyncio.run(_llm_steps.select_candidates(
            "query", np.array([0.0, 0.0]), index, registry, {"A9"}, 1, 2,
            boundary_log=boundary_log,
        ))
    assert result == ("query", ["A7"])
    saved = json.loads((tmp_path / "round_4_boundary_decision.json").read_text())
    assert saved["round"] == 4
    search = saved["searches"][0]
    assert [entry["agent_name"] for entry in search["ranked_agents"]] == names
    assert [entry["rank"] for entry in search["ranked_agents"]] == [1, 2, 3]
    first, second = search["llm_calls"]
    assert first["shown_ranks"] == [1, 2]
    assert second["shown_ranks"] == [1, 3]
    assert second["decisions"] == [
        {"rank": 1, "agent_name": "A9", "is_relevant": False, "effective_is_relevant": True},
        {"rank": 3, "agent_name": "A7", "is_relevant": True, "effective_is_relevant": True},
    ]
    assert "'agent_name': 'A9'" in caplog.text
    assert list(tmp_path.iterdir()) == [tmp_path / "round_4_boundary_decision.json"]


def test_boundary_log_retains_parallel_searches_and_replaces_previous_run(monkeypatch, tmp_path):
    registry = _registry(["A9", "A2"])
    index = VectorIndex.build([
        (("A9", "items", "value"), np.array([0.0])),
        (("A2", "items", "value"), np.array([1.0])),
    ])

    async def respond(**kwargs):
        await asyncio.sleep(0)
        return _response([(1, True), (2, False)])

    monkeypatch.setattr(_llm_steps.runner, "run_llm", respond)
    monkeypatch.setattr(_llm_steps.context, "get_output_dir", lambda: tmp_path)
    path = tmp_path / "round_2_boundary_decision.json"
    path.write_text('{"round": 2, "searches": [{"query": "previous run"}]}')

    async def run():
        boundary_log = {"round": 2, "searches": []}
        return await asyncio.gather(
            _llm_steps.select_candidates("first", np.array([0.0]), index, registry, set(), 1, 2,
                                         boundary_log=boundary_log),
            _llm_steps.select_candidates("second", np.array([1.0]), index, registry, set(), 1, 2,
                                         boundary_log=boundary_log),
        )

    assert asyncio.run(run()) == [("first", ["A9"]), ("second", ["A2"])]
    searches = json.loads(path.read_text())["searches"]
    assert [search["query"] for search in searches] == ["first", "second"]
    assert searches[0]["llm_calls"][0]["decisions"][0]["agent_name"] == "A9"
    assert searches[1]["llm_calls"][0]["decisions"][0]["agent_name"] == "A2"


def test_iterative_filter_logs_each_round_with_its_own_ranking(monkeypatch, tmp_path):
    names = ["A9", "A2", "A7"]
    agents = [DataAgent(name=name, path=f"{name}.db") for name in names]
    registry = _registry(names)
    monkeypatch.setattr(discovery_filter.agent_registry, "load", AsyncMock(return_value=registry))
    monkeypatch.setattr(discovery_filter.embedding, "create", AsyncMock(side_effect=[
        [np.array([0.0]), np.array([1.0]), np.array([2.0])],
        [np.array([0.0])],
        [np.array([2.0])],
    ]))
    monkeypatch.setattr(_llm_steps.runner, "run_llm", AsyncMock(side_effect=[
        _response([(1, True), (2, False), (3, False)]),
        _response([(1, True), (2, False), (3, False)]),
    ]))
    monkeypatch.setattr(_llm_steps.context, "get_output_dir", lambda: tmp_path)

    async def relevant(name, *args, **kwargs):
        return name, True, "Stored value.", ""

    monkeypatch.setattr(discovery_filter, "agent_relevance", relevant)
    monkeypatch.setattr(discovery_filter, "query_completeness", AsyncMock(side_effect=[
        _llm_steps.QueryCompletenessResult(is_complete=False, data_not_available=False, queries=["second"]),
        _llm_steps.QueryCompletenessResult(is_complete=True, data_not_available=False, queries=[]),
    ]))
    result = asyncio.run(discovery_filter.iterative_embedding_filter("first", agents, 3, 1, 3))
    assert [agent.name for agent in result] == ["A9", "A7"]
    for number, query, name in [(0, "first", "A9"), (1, "second", "A7")]:
        saved = json.loads((tmp_path / f"round_{number}_boundary_decision.json").read_text())
        assert saved["round"] == number
        assert saved["searches"][0]["query"] == query
        decision = saved["searches"][0]["llm_calls"][0]["decisions"][0]
        assert decision["rank"] == 1
        assert decision["agent_name"] == name
        assert decision["is_relevant"] is True


@pytest.mark.parametrize("final_target,expected_count", [(None, 5), (5, 5), (0, 5), (100, 6)])
def test_boundary_expands_beyond_three_and_stops_on_llm_or_full_ranking(
    monkeypatch, tmp_path, final_target, expected_count
):
    names = [f"A{i}" for i in range(1, 7)]
    registry = _registry(names)
    index = VectorIndex.build([
        ((name, "items", "value"), np.array([float(i)]))
        for i, name in enumerate(names)
    ])
    responses = AsyncMock(side_effect=[
        _response(
            [(rank, True) for rank in range(1, size + 1)],
            expand_to_rank=size + 1 if size < 5 else final_target,
        )
        for size in range(1, expected_count + 1)
    ])
    monkeypatch.setattr(_llm_steps.runner, "run_llm", responses)
    monkeypatch.setattr(_llm_steps.context, "get_output_dir", lambda: tmp_path)
    boundary_log = {"round": 0, "searches": []}

    result = asyncio.run(_llm_steps.select_candidates(
        "query", np.array([0.0]), index, registry, set(), 1, 1,
        boundary_log=boundary_log,
    ))

    assert result == ("query", names[:expected_count])
    assert responses.await_count == expected_count
    saved = json.loads((tmp_path / "round_0_boundary_decision.json").read_text())
    calls = saved["searches"][0]["llm_calls"]
    assert [call["expansion"] for call in calls] == list(range(expected_count))
    assert [call["window_size"] for call in calls] == list(range(1, expected_count + 1))


@pytest.mark.parametrize("invalid_kind", ["missing", "duplicate", "unexpected"])
@pytest.mark.parametrize("failed_attempts", [1, 2])
def test_boundary_retries_invalid_ranks_without_accepting_their_decisions(
    monkeypatch, tmp_path, invalid_kind, failed_attempts
):
    names = ["A1", "A2", "A3", "A4", "A5", "A51"]
    registry = _registry(names)
    index = VectorIndex.build([
        ((name, "items", "value"), np.array([float(i)]))
        for i, name in enumerate(names)
    ])
    invalid = [(rank, rank == 1) for rank in range(1, 7)]
    if invalid_kind == "missing":
        invalid.pop()  # The reported failure: rank 6 maps to A51.
    elif invalid_kind == "duplicate":
        invalid.append((6, True))
    else:
        invalid.append((99, True))
    responses = AsyncMock(side_effect=[
        *[_response(invalid, expand_to_rank=999) for _ in range(failed_attempts)],
        _response([(rank, rank == 6) for rank in range(1, 7)]),
    ])
    monkeypatch.setattr(_llm_steps.runner, "run_llm", responses)
    monkeypatch.setattr(_llm_steps.context, "get_output_dir", lambda: tmp_path)

    result = asyncio.run(_llm_steps.select_candidates(
        "query", np.array([0.0]), index, registry, set(), 1, 6,
    ))

    assert result == ("query", ["A51"])
    assert responses.await_count == failed_attempts + 1
    prompts = [call.kwargs["prompt_parameters"]["ranked_agents"] for call in responses.await_args_list]
    assert len(set(prompts)) == len(prompts)
    assert "[1, 2, 3, 4, 5, 6]" in prompts[1]
    if invalid_kind == "missing":
        assert "missing={6: 'A51'}" in prompts[1]
    saved = json.loads((tmp_path / "round_0_boundary_decision.json").read_text())
    attempts = saved["searches"][0]["llm_calls"]
    assert [call["attempt"] for call in attempts] == list(range(failed_attempts + 1))
    assert all("validation_error" in call for call in attempts[:-1])
    assert "validation_error" not in attempts[-1]
    assert all(call["expansion"] == 0 for call in attempts)
    assert all(
        decision["effective_is_relevant"] is None
        for call in attempts[:-1] for decision in call["decisions"]
    )
