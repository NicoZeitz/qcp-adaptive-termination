"""Discovery records and boundary validation, including disk-cache replay."""

import asyncio
import json
import pickle
import re
from types import SimpleNamespace

import numpy as np
import pytest
from agents.exceptions import ModelBehaviorError
from agents.usage import Usage

from qcp_adaptive_termination.agent_registry import utils as registry_utils
from qcp_adaptive_termination.database import MSchema
from qcp_adaptive_termination.llm import runner
from qcp_adaptive_termination.models import AgentRole, CacheMode, Config, DataAgent
from qcp_adaptive_termination.models.stages import Stage
from qcp_adaptive_termination.observability import context, discovery_log
from qcp_adaptive_termination.pipeline import run_stages
from qcp_adaptive_termination.stages.discovery import discovery_filter


@pytest.fixture
def discovery_environment(monkeypatch, tmp_path):
    agents = [DataAgent(name=f"A{i}", path=f"source{i}") for i in range(1, 4)]
    config = Config(
        models={"agents": {role.value: {"model": "test/model"} for role in AgentRole}},
        discovery={"ief_initial_boundary_window_size": 2},
    )
    calls = []
    behavior = {
        "invalid": None, "invalid_query": None, "invalid_remaining": None,
        "blocked_query": None, "cancelled": False, "decompose": False,
    }

    def schema_engine(agent, schema_description_mode):
        schema = MSchema(db_id=agent.name)
        schema.add_table(f"table_{agent.name}")
        schema.add_field(f"table_{agent.name}", "code", "TEXT")
        return SimpleNamespace(mschema=schema)

    async def embeddings(texts):
        coordinates = {"original": 0, "reference": 2, "region": 4}
        coordinates.update({f"source A{i} column A{i}": (i - 1) * 2 for i in range(1, 4)})
        return [np.array([coordinates[text]], dtype=np.float32) for text in texts]

    async def sdk_run(agent, input, **kwargs):
        await asyncio.sleep(0)  # Exercise parallel schema, boundary and relevance calls.
        role = next(role for role in AgentRole if agent.name.endswith(role.value))
        calls.append(role)
        prompt = input[0]["content"][0]["text"]
        if role == AgentRole.DISCOVERY_DATA_AGENT_SCHEMA_DESCRIPTION:
            name = agent.name.split(" - ")[0]
            payload = {
                f"table_{name}": {"code": f"column {name}"},
                "table_descriptions": {f"table_{name}": f"source {name}"},
                "database_description": f"database {name}",
            }
        elif role == AgentRole.DISCOVERY_EMBEDDING_BOUNDARY_FINDER:
            query = prompt.split("【Query】\n")[1].split("\n")[0]
            ranks = [int(rank) for rank in re.findall(r"(?m)^\[(\d+)\]", prompt)]
            if query == behavior["blocked_query"]:
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    behavior["cancelled"] = True
                    raise
            if (
                behavior["invalid"] is not None
                and behavior["invalid_query"] in (None, query)
                and behavior["invalid_remaining"] != 0
            ):
                if behavior["invalid_remaining"] is not None:
                    behavior["invalid_remaining"] -= 1
                payload = {"decisions": behavior["invalid"], "expand_to_rank": None}
            elif query == "original" and behavior["decompose"]:
                payload = {"decisions": [{"rank": rank, "is_relevant": False} for rank in ranks]}
            else:
                payload = {
                    "decisions": [
                        {"rank": rank, "is_relevant": query != "original" or rank == 1 and ranks == [1, 2]}
                        for rank in ranks
                    ],
                    "expand_to_rank": 3 if query == "original" and ranks == [1, 2] else None,
                }
        elif role == AgentRole.DISCOVERY_ITERATIVE_EMBEDDING_FILTER_AGENT_RELEVANCE:
            payload = {"is_relevant": True, "covered_aspects": agent.name, "missing_aspects": "reference"}
        elif role == AgentRole.DISCOVERY_ITERATIVE_EMBEDDING_FILTER_QUERY_COMPLETENESS:
            complete = behavior["decompose"] or "Agent A2:" in prompt
            payload = {
                "is_complete": complete,
                "data_not_available": False,
                "queries": [] if complete else ["original", "reference", "region"],
            }
        elif role == AgentRole.DISCOVERY_ITERATIVE_EMBEDDING_FILTER_DECOMPOSER:
            payload = {"queries": ["original", "reference"]}
        else:
            raise AssertionError(f"Unexpected role {role}")
        output = agent.output_type.model_validate(payload)
        reasoning_text = f"Reasoning for {agent.name} — unchanged."
        if role == AgentRole.DISCOVERY_DATA_AGENT_SCHEMA_DESCRIPTION:
            reasoning = {"type": "reasoning", "content": [{"type": "reasoning_text", "text": reasoning_text}]}
        else:
            reasoning = {"type": "reasoning", "summary": [{"type": "summary_text", "text": reasoning_text}]}
        return SimpleNamespace(
            final_output=output,
            context_wrapper=SimpleNamespace(usage=Usage()),
            to_input_list=lambda: [*input, reasoning],
        )

    monkeypatch.setattr(registry_utils, "_load_schema_engine", schema_engine)
    monkeypatch.setattr(discovery_filter.embedding, "create", embeddings)
    monkeypatch.setattr(runner.Runner, "run", sdk_run)
    monkeypatch.setattr(runner.model_provider, "get_multi_provider", lambda: None)

    def run(output_dir, mode=CacheMode.READ_AND_WRITE, on_failure=None, extra=None, decision_logging=True):
        registry_utils._load_registry_data.cache_clear()
        settings = config.model_copy(
            update={
                "discovery": config.discovery.model_copy(update={"decision_logging": decision_logging}),
            }
        )
        input_file = tmp_path / f"{output_dir.name}.json"
        input_file.write_text(
            json.dumps(
                {
                    "value": {
                        "__type__": "CollaborativeQueryAnswering",
                        "query": "original",
                        "data_agents": [a.model_dump() for a in agents],
                    },
                    "extra": extra,
                }
            )
        )

        async def execute():
            with (
                context.data_context(tmp_path),
                context.config_context(settings),
                context.cache_context(tmp_path / "cache", mode),
                context.logging_context(output_dir),
            ):
                try:
                    return await run_stages(input_file, start_stage=Stage.DISCOVERY, end_stage=Stage.DISCOVERY)
                except ModelBehaviorError:
                    if on_failure is not None:
                        on_failure()
                    raise

        return asyncio.run(execute())

    yield run, calls, behavior
    registry_utils._load_registry_data.cache_clear()


def _records(output_dir):
    return {path.name: json.loads(path.read_text()) for path in output_dir.glob("*.json")}


def _without_cache_hit(value):
    if isinstance(value, dict):
        return {key: _without_cache_hit(item) for key, item in value.items() if key != "cache_hit"}
    if isinstance(value, list):
        return [_without_cache_hit(item) for item in value]
    return value


def _cache_flags(value):
    if isinstance(value, dict):
        if "cache_hit" in value:
            yield value["cache_hit"]
        for item in value.values():
            yield from _cache_flags(item)
    elif isinstance(value, list):
        for item in value:
            yield from _cache_flags(item)


def test_rounds_windows_grouped_agents_and_legacy_cache_replay(discovery_environment, tmp_path):
    run, calls, _ = discovery_environment
    result = run(tmp_path / "first")
    assert [agent.name for agent in result.relevant_data_agents] == ["A1", "A2", "A3"]
    first = _records(tmp_path / "first")
    assert set(first) == {
        "boundary_r0_q0_w0.json",
        "boundary_r0_q0_w1.json",
        "boundary_r1_q0_w0.json",
        "boundary_r1_q1_w0.json",
        "relevance_r0.json",
        "relevance_r1.json",
        "completeness_r0.json",
        "completeness_r1.json",
        "schema_descriptions.json",
        "discovery.json",
        "round_0_boundary_decision.json",
        "round_1_boundary_decision.json",
    }
    window = first["boundary_r0_q0_w1.json"]
    assert [decision["rank"] for decision in window["decisions"]] == [1, 3]
    assert [decision["agent_name"] for decision in window["decisions"]] == ["A1", "A3"]
    assert window["decisions"][0]["is_relevant"] is False
    assert window["decisions"][0]["effective_is_relevant"] is True
    assert "source A1" in window["prompts"]["user"] and "L2=" in window["prompts"]["user"]
    assert first["boundary_r1_q0_w0.json"]["decisions"][1]["already_confirmed"] is True
    relevance_log = first["relevance_r1.json"]
    relevance = relevance_log["agents"]
    assert set(relevance_log["prompts"]) == {"A2", "A3"}
    for agent_name, prompt in relevance_log["prompts"].items():
        assert set(prompt) == {"user"}
        assert f"table_{agent_name}" in prompt["user"]
        assert "【Matched queries for this agent】" in prompt["user"]
    assert [(entry["agent_name"], entry["query_ids"]) for entry in relevance] == [("A2", [0, 1]), ("A3", [1])]
    for entry in relevance:
        assert set(entry) == {
            "agent_name",
            "query_ids",
            "cache_hit",
            "reasoning",
            "is_relevant",
            "relevance_ground_truth",
            "covered_aspects",
            "missing_aspects",
        }
    for entry in first["schema_descriptions.json"]["agents"]:
        assert set(entry) == {"agent_name", "cache_hit", "reasoning", "descriptions"}
        assert (
            f"table_{entry['agent_name']}" in first["schema_descriptions.json"]["prompts"][entry["agent_name"]]["user"]
        )
        assert (
            entry["reasoning"]
            == f"Reasoning for {entry['agent_name']} - discovery-data-agent-schema-description — unchanged."
        )
    summary = first["discovery.json"]
    assert "prompts" not in summary
    assert "【Confirmed relevant agents so far】" in first["completeness_r0.json"]["prompts"]["user"]
    for filename, record in first.items():
        if filename != "discovery.json" and not filename.startswith("round_"):
            assert isinstance(record["prompts"], dict)
            assert "prompt" not in record
    assert summary["stop_reason"] == "complete"
    assert summary["final_agents"] == ["A1", "A2", "A3"]
    assert summary["rounds"][0]["queries"][0]["candidates"] == ["A1"]
    assert [entry["query"] for entry in summary["rounds"][1]["queries"]] == ["reference", "region"]
    assert summary["rounds"][1]["queries"][0]["candidates"] == ["A2"]
    assert set(_cache_flags(first)) == {False}

    # Older slotted AgentRunResult pickles lack the new metadata field.
    for path in (tmp_path / "cache").glob("*.pkl"):
        with path.open("rb") as file:
            cached = pickle.load(file)
        if isinstance(cached, runner.AgentRunResult):
            del cached.cache_hit
        with path.open("wb") as file:
            pickle.dump(cached, file)

    before_replay = len(calls)
    replay = run(tmp_path / "replay", CacheMode.READ_ONLY_THROW_ON_MISS)
    assert [agent.name for agent in replay.relevant_data_agents] == ["A1", "A2", "A3"]
    assert len(calls) == before_replay
    second = _records(tmp_path / "replay")
    assert set(_cache_flags(second)) == {True}
    assert _without_cache_hit(first) == _without_cache_hit(second)


@pytest.mark.parametrize(
    "decisions,error",
    [
        ([{"rank": 1, "is_relevant": True}], "missing=.*A2"),
        (
            [{"rank": 1, "is_relevant": True}, {"rank": 1, "is_relevant": False}, {"rank": 2, "is_relevant": False}],
            "duplicate_ranks=\\[1\\]",
        ),
        (
            [{"rank": 1, "is_relevant": True}, {"rank": 2, "is_relevant": False}, {"rank": 99, "is_relevant": True}],
            "unexpected_ranks=\\[99\\]",
        ),
    ],
)
def test_invalid_boundary_aborts_after_bounded_retries_fresh_and_cached(
    discovery_environment, tmp_path, decisions, error
):
    run, calls, behavior = discovery_environment
    behavior["invalid"] = decisions
    with pytest.raises(ModelBehaviorError, match=error):
        run(tmp_path / "first")
    assert calls.count(AgentRole.DISCOVERY_EMBEDDING_BOUNDARY_FINDER) == 3
    assert AgentRole.DISCOVERY_ITERATIVE_EMBEDDING_FILTER_AGENT_RELEVANCE not in calls
    records = _records(tmp_path / "first")
    assert "validation_error" in records["boundary_r0_q0_w0.json"]
    for attempt in (1, 2):
        record = records[f"boundary_r0_q0_w0_a{attempt}.json"]
        assert record["attempt"] == attempt
        assert "validation_error" in record
    attempts = records["round_0_boundary_decision.json"]["searches"][0]["llm_calls"]
    assert [call["attempt"] for call in attempts] == [0, 1, 2]
    assert all("validation_error" in call for call in attempts)
    assert all(
        decision["effective_is_relevant"] is None
        for call in attempts for decision in call["decisions"]
    )
    assert records["discovery.json"]["stop_reason"] == "failed"
    assert records["discovery.json"]["final_agents"] == []

    previous_calls = len(calls)
    with pytest.raises(ModelBehaviorError, match=error):
        run(tmp_path / "replay", CacheMode.READ_ONLY_THROW_ON_MISS)
    assert len(calls) == previous_calls
    assert _records(tmp_path / "replay")["boundary_r0_q0_w0.json"]["cache_hit"] is True
    assert _records(tmp_path / "replay")["boundary_r0_q0_w0_a2.json"]["cache_hit"] is True


def test_boundary_recovers_after_missing_rank_and_replays_all_attempts(discovery_environment, tmp_path):
    run, calls, behavior = discovery_environment
    behavior["invalid"] = [{"rank": 1, "is_relevant": True}]
    behavior["invalid_remaining"] = 1
    result = run(tmp_path / "first")
    assert [agent.name for agent in result.relevant_data_agents] == ["A1", "A2", "A3"]
    assert calls.count(AgentRole.DISCOVERY_EMBEDDING_BOUNDARY_FINDER) == 5
    records = _records(tmp_path / "first")
    first = records["boundary_r0_q0_w0.json"]
    repaired = records["boundary_r0_q0_w0_a1.json"]
    assert "validation_error" in first
    assert "validation_error" not in repaired
    assert [decision["rank"] for decision in repaired["decisions"]] == [1, 2]
    assert first["prompts"] != repaired["prompts"]
    assert records["discovery.json"]["stop_reason"] == "complete"

    previous_calls = len(calls)
    replay = run(tmp_path / "replay", CacheMode.READ_ONLY_THROW_ON_MISS)
    assert replay.relevant_data_agents == result.relevant_data_agents
    assert len(calls) == previous_calls
    assert _without_cache_hit(_records(tmp_path / "replay")) == _without_cache_hit(records)
    assert _records(tmp_path / "replay")["boundary_r0_q0_w0_a1.json"]["cache_hit"] is True


def test_decomposer_queries_are_logged_but_only_new_queries_execute(discovery_environment, tmp_path):
    run, _, behavior = discovery_environment
    behavior["decompose"] = True
    run(tmp_path / "output")
    records = _records(tmp_path / "output")
    decomposer = records["decomposer_r0.json"]
    assert decomposer["queries"] == ["original", "reference"]
    assert "【Original query】" in decomposer["prompts"]["user"]
    assert decomposer["reasoning"]
    rounds = records["discovery.json"]["rounds"]
    assert rounds[0]["queries"][0]["candidates"] == []
    assert [entry["query"] for entry in rounds[1]["queries"]] == ["reference"]


def test_invalid_parallel_boundary_cancels_other_calls_before_returning(discovery_environment, tmp_path):
    run, calls, behavior = discovery_environment
    behavior.update(
        {
            "invalid": [{"rank": 1, "is_relevant": True}],
            "invalid_query": "reference",
            "blocked_query": "region",
        }
    )

    def verify_cancellation():
        assert behavior["cancelled"] is True

    with pytest.raises(ModelBehaviorError, match="missing"):
        run(tmp_path / "output", on_failure=verify_cancellation)
    records = _records(tmp_path / "output")
    assert "boundary_r1_q1_w0.json" not in records
    assert "relevance_r1.json" not in records
    assert calls.count(AgentRole.DISCOVERY_ITERATIVE_EMBEDDING_FILTER_AGENT_RELEVANCE) == 1


def test_ground_truth_uses_original_query_metadata_without_changing_cache(discovery_environment, tmp_path):
    run, calls, _ = discovery_environment
    run(tmp_path / "first", extra={"relevant_data_agents": ["A1", "A3"]})
    records = _records(tmp_path / "first")
    first_window = records["boundary_r0_q0_w0.json"]["decisions"]
    assert [(entry["agent_name"], entry["relevance_ground_truth"]) for entry in first_window] == [
        ("A1", True),
        ("A2", False),
    ]
    expanded = records["boundary_r0_q0_w1.json"]["decisions"]
    assert expanded[1]["agent_name"] == "A3"
    assert expanded[1]["is_relevant"] is False
    assert expanded[1]["relevance_ground_truth"] is True
    assert records["relevance_r0.json"]["agents"][0]["relevance_ground_truth"] is True
    assert [
        (entry["agent_name"], entry["relevance_ground_truth"]) for entry in records["relevance_r1.json"]["agents"]
    ] == [
        ("A2", False),
        ("A3", True),
    ]

    previous_calls = len(calls)
    run(tmp_path / "replay", CacheMode.READ_ONLY_THROW_ON_MISS, extra={"relevant_data_agents": ["A2"]})
    assert len(calls) == previous_calls
    replay = _records(tmp_path / "replay")["boundary_r0_q0_w0.json"]
    assert replay["cache_hit"] is True
    assert [(entry["is_relevant"], entry["relevance_ground_truth"]) for entry in replay["decisions"]] == [
        (True, False),
        (False, True),
    ]
    relevance = _records(tmp_path / "replay")["relevance_r1.json"]["agents"]
    assert all(entry["cache_hit"] is True for entry in relevance)
    assert [(entry["agent_name"], entry["relevance_ground_truth"]) for entry in relevance] == [
        ("A2", True),
        ("A3", False),
    ]


@pytest.mark.parametrize("extra,expected", [(None, None), ({}, None), ({"relevant_data_agents": []}, False)])
def test_missing_ground_truth_is_distinct_from_empty_reference_set(discovery_environment, tmp_path, extra, expected):
    run, _, _ = discovery_environment
    run(tmp_path / "output", extra=extra)
    entries = _records(tmp_path / "output")["boundary_r0_q0_w0.json"]["decisions"]
    assert all(entry["relevance_ground_truth"] is expected for entry in entries)
    relevance = _records(tmp_path / "output")["relevance_r1.json"]["agents"]
    assert all(entry["relevance_ground_truth"] is expected for entry in relevance)


def test_logging_toggle_suppresses_collection_and_files_on_cached_replay(discovery_environment, tmp_path, monkeypatch):
    run, calls, _ = discovery_environment
    enabled = run(tmp_path / "enabled")
    previous_calls = len(calls)

    def unexpected_logging(*args, **kwargs):
        raise AssertionError("Disabled logging must not construct collectors or extract prompts/reasoning")

    monkeypatch.setattr(discovery_log, "DiscoveryLog", unexpected_logging)
    monkeypatch.setattr(discovery_log, "_call_data", unexpected_logging)
    disabled = run(tmp_path / "disabled", CacheMode.READ_ONLY_THROW_ON_MISS, decision_logging=False)
    assert len(calls) == previous_calls
    assert disabled == enabled
    assert _records(tmp_path / "disabled") == {}
    assert (tmp_path / "disabled" / "stderr.log").exists()


def test_logging_toggle_does_not_disable_fresh_or_cached_boundary_validation(discovery_environment, tmp_path):
    run, calls, behavior = discovery_environment
    behavior["invalid"] = [{"rank": 1, "is_relevant": True}]
    with pytest.raises(ModelBehaviorError, match="missing=.*A2"):
        run(tmp_path / "first", decision_logging=False)
    assert _records(tmp_path / "first") == {}
    assert calls.count(AgentRole.DISCOVERY_EMBEDDING_BOUNDARY_FINDER) == 3

    previous_calls = len(calls)
    with pytest.raises(ModelBehaviorError, match="missing=.*A2"):
        run(tmp_path / "replay", CacheMode.READ_ONLY_THROW_ON_MISS, decision_logging=False)
    assert len(calls) == previous_calls
    assert _records(tmp_path / "replay") == {}
