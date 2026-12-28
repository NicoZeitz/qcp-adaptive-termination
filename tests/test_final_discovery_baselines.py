"""Behavioral coverage for the two final discovery baselines."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from agents.exceptions import ModelBehaviorError
from agents.usage import Usage

from qcp_adaptive_termination.llm import runner
from qcp_adaptive_termination.models import AgentRole, CacheMode, Config, DataAgent
from qcp_adaptive_termination.observability import context
from qcp_adaptive_termination.stages.discovery import baselines


def agents():
    return [DataAgent(name=f"A{i}", path=f"{i}.db") for i in range(1, 4)]


def test_single_call_full_catalog(monkeypatch, tmp_path):
    catalog = agents()
    build = AsyncMock(return_value="A1 complete schema\nA2 complete schema\nA3 complete schema")
    monkeypatch.setattr(baselines.agent_registry, "build_registry_string", build)
    monkeypatch.setattr(runner.model_provider, "get_multi_provider", lambda: None)
    prompts = []

    async def sdk(agent, input, **kwargs):
        prompts.append(input[0]["content"][0]["text"])
        return SimpleNamespace(
            final_output=baselines.SingleLLMSelection(relevant_agent_names=["A3", "A1"]),
            context_wrapper=SimpleNamespace(usage=Usage(requests=1, input_tokens=10, output_tokens=2)),
            to_input_list=lambda: input,
        )

    monkeypatch.setattr(runner.Runner, "run", sdk)
    config = Config(models={"agents": {AgentRole.DISCOVERY_SINGLE_LLM_FILTER.value: {"model": "test/model"}}})

    async def execute():
        with (
            context.config_context(config),
            context.cache_context(tmp_path, CacheMode.DISABLED),
        ):
            for _ in range(2):
                result = await baselines.filter_by_single_llm("original query", catalog)
                assert [a.name for a in result] == ["A1", "A3"]

    asyncio.run(execute())
    assert len(prompts) == 2
    assert all("A3 complete schema" in p and "original query" in p for p in prompts)
    assert build.await_args.args[0] == catalog
    assert not list(tmp_path.glob("*.pkl"))


@pytest.mark.parametrize("selected", [["unknown"], ["A1", "A1"]])
def test_single_call_rejects_invalid_names(monkeypatch, selected):
    monkeypatch.setattr(baselines.agent_registry, "build_registry_string", AsyncMock(return_value="full schemas"))
    monkeypatch.setattr(
        runner,
        "run_llm",
        AsyncMock(return_value=SimpleNamespace(output=baselines.SingleLLMSelection(relevant_agent_names=selected))),
    )
    with pytest.raises(ModelBehaviorError):
        asyncio.run(baselines.filter_by_single_llm("query", agents()))


def test_empty_single_call_never_uses_model(monkeypatch):
    call = AsyncMock()
    monkeypatch.setattr(runner, "run_llm", call)
    assert asyncio.run(baselines.filter_by_single_llm("query", [])) == []
    call.assert_not_awaited()


def test_embedding_ranks_agents_by_best_column_and_fraction(monkeypatch):
    catalog = agents()
    registry = {}
    for name, coordinates in {"A1": [0, 0.1], "A2": [1], "A3": [2]}.items():
        columns = {
            str(i): SimpleNamespace(natural_language_description=str(value)) for i, value in enumerate(coordinates)
        }
        registry[name] = SimpleNamespace(
            individual_descriptions={"table": SimpleNamespace(natural_language_description="source", columns=columns)}
        )
    monkeypatch.setattr(baselines.agent_registry, "load", AsyncMock(return_value=registry))

    async def vectors(texts):
        if isinstance(texts, str):
            return np.array([0], dtype=np.float32)
        return [np.array([float(t.split()[-1])], dtype=np.float32) for t in texts]

    monkeypatch.setattr(baselines.embedding, "create", vectors)
    llm = AsyncMock()
    monkeypatch.setattr(runner, "run_llm", llm)
    with context.config_context(Config(discovery={"top_k_fraction": 0.5})):
        selected = asyncio.run(baselines.filter_by_embedding_top_k("query", catalog))
    assert [a.name for a in selected] == ["A1", "A2"]
    llm.assert_not_awaited()


@pytest.mark.parametrize("fraction,n,expected", [(0.05, 150, 8), (0.15, 500, 75), (0.75, 5, 4), (1, 3, 3), (0.1, 0, 0)])
def test_fraction_ceil(fraction, n, expected):
    assert baselines.top_k_count(fraction, n) == expected


@pytest.mark.parametrize("fraction", [0, -1, 1.1, float("nan")])
def test_invalid_fraction(fraction):
    with pytest.raises(ValueError):
        baselines.top_k_count(fraction, 500)
