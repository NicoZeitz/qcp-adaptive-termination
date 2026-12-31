"""Exercise raw provider logging and empty-output recovery through the real agents SDK."""

import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from agents import FunctionTool, MultiProvider, OpenAIProvider, RunConfig
from agents.exceptions import MaxTurnsExceeded, ModelBehaviorError
from agents.models.multi_provider import MultiProviderMap
from openai import AsyncOpenAI
from openai.types.shared import Reasoning
from pydantic import BaseModel

from qcp_adaptive_termination.llm import model_provider, runner
from qcp_adaptive_termination.models import AgentRole, Config
from qcp_adaptive_termination.observability import context


class _Relevance(BaseModel):
    is_relevant: bool


def _completion(content, *, reasoning=None, finish_reason="stop", response_id="response-1"):
    return {
        "id": response_id,
        "object": "chat.completion",
        "created": 0,
        "model": "deepseek",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content, "reasoning_content": reasoning},
            "finish_reason": finish_reason,
        }],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }


async def _run(monkeypatch, prefix, responses, *, retries=1, tools=None, max_turns=1):
    requests = []

    async def respond(request):
        requests.append(json.loads(b"".join([chunk async for chunk in request.stream])))
        return httpx.Response(200, json=responses[len(requests) - 1])

    transport_type = (
        model_provider._vLlmTransport if prefix == "university" else model_provider._OpenRouterTransport
    )
    transport = transport_type()
    await transport._inner.aclose()
    transport._inner = httpx.MockTransport(respond)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = AsyncOpenAI(base_url="https://model.test/v1", api_key="test-key", http_client=http_client)
        providers = MultiProviderMap()
        providers.add_provider(prefix, OpenAIProvider(openai_client=client, use_responses=False))
        provider = MultiProvider(provider_map=providers)
        monkeypatch.setattr(model_provider, "get_multi_provider", lambda: provider)
        monkeypatch.setattr(
            runner, "_resolve_model_config", lambda role: (f"{prefix}/deepseek", Reasoning(effort="high"))
        )
        monkeypatch.setattr(runner.prompt, "load_prompt", lambda *args: ("Check relevance.", [
            {"role": "user", "content": "Is this data relevant?"},
        ]))
        monkeypatch.setattr(runner, "RunConfig", lambda **kwargs: RunConfig(tracing_disabled=True, **kwargs))
        monkeypatch.setattr(runner, "_AGENT_SEMAPHORE", asyncio.Semaphore(5))
        monkeypatch.setattr(runner.asyncio, "sleep", AsyncMock())
        monkeypatch.setattr(runner.hooks, "fire_post", AsyncMock())
        config = Config(execution={"llm_max_retries": retries})
        with context.config_context(config):
            result = await runner.run_agent(
                AgentRole.DISCOVERY_ITERATIVE_EMBEDDING_FILTER_AGENT_RELEVANCE, {},
                agent_name="A7", output_type=_Relevance, max_turns=max_turns, tools=tools,
            )
    return result, requests


@pytest.mark.parametrize("prefix", ["university", "openrouter"])
def test_reasoning_only_response_is_logged_and_retried_without_increasing_turns(monkeypatch, caplog, prefix):
    first = _completion(None, reasoning="Still thinking.", finish_reason="length")
    second = _completion('{"is_relevant": true}', response_id="response-2")
    with caplog.at_level("INFO"):
        result, requests = asyncio.run(_run(monkeypatch, prefix, [first, second]))
    assert result.output.is_relevant is True
    assert len(requests) == 2
    assert requests[0]["messages"] == requests[1]["messages"]
    assert result.usage.requests == 2
    assert result.usage.total_tokens == 36
    assert runner.hooks.fire_post.await_args.kwargs["usage"].total_tokens == 36
    records = [
        record.message for record in caplog.records
        if "[LLM raw response]" in record.message and "body=" in record.message
    ]
    assert len(records) == 2
    assert "agent=A7 - discovery-iterative-embedding-filter-agent-relevance" in records[0]
    assert f"model={prefix}/deepseek attempt=1 status=200" in records[0]
    assert json.loads(records[0].split("body=", 1)[1]) == first
    assert "attempt=2" in records[1]
    assert "retrying the single-turn call" in caplog.text
    assert model_provider._model_call_context.get() is None


@pytest.mark.parametrize("retries", [0, 2])
def test_persistently_empty_output_exhausts_the_configured_retry_budget(monkeypatch, caplog, retries):
    responses = [_completion(None, reasoning="No final answer.")] * (retries + 1)
    with caplog.at_level("INFO"), pytest.raises(MaxTurnsExceeded):
        asyncio.run(_run(monkeypatch, "university", responses, retries=retries))
    assert sum("body=" in record.message for record in caplog.records) == retries + 1
    assert f"attempt={retries + 1}/{retries + 1} failed" in caplog.text


def test_invalid_json_is_logged_without_being_treated_as_empty_output(monkeypatch, caplog):
    response = _completion("invalid JSON")
    with caplog.at_level("INFO"), pytest.raises(ModelBehaviorError):
        asyncio.run(_run(monkeypatch, "university", [response]))
    assert "invalid JSON" in caplog.text
    assert "retrying the single-turn call" not in caplog.text


@pytest.mark.parametrize("max_turns,with_tools", [(2, False), (1, True)])
def test_tool_and_multi_turn_agents_are_not_restarted(monkeypatch, caplog, max_turns, with_tools):
    tools = [FunctionTool(
        name="noop", description="No op.",
        params_json_schema={"type": "object", "properties": {}, "additionalProperties": False},
        on_invoke_tool=AsyncMock(return_value="done"),
    )] if with_tools else None
    responses = [_completion(None, reasoning="No final answer.")] * max_turns
    with caplog.at_level("INFO"), pytest.raises(MaxTurnsExceeded):
        asyncio.run(_run(monkeypatch, "university", responses, tools=tools, max_turns=max_turns))
    assert sum("body=" in record.message for record in caplog.records) == max_turns
    assert "retrying the single-turn call" not in caplog.text


def test_university_response_is_logged_before_json_prefix_is_removed(monkeypatch, caplog):
    response = _completion('Here is the answer: {"is_relevant": false}')
    with caplog.at_level("INFO"):
        result, requests = asyncio.run(_run(monkeypatch, "university", [response]))
    assert result.output.is_relevant is False
    assert len(requests) == 1
    assert "Here is the answer:" in caplog.text


@pytest.mark.parametrize("effort", [None, "none", "high"])
def test_openrouter_reasoning_and_routing_are_sent_at_the_top_level(monkeypatch, effort):
    monkeypatch.setenv("OPENROUTER_PROVIDER_ONLY", "provider-a, provider-b")
    monkeypatch.setenv("OPENROUTER_ALLOW_FALLBACKS", "false")
    body = {"model": "deepseek", "messages": [], "extra_body": {"custom": True}}
    if effort is not None:
        body["reasoning_effort"] = effort
    request = httpx.Request("POST", "https://model.test/v1/chat/completions", json=body)
    asyncio.run(model_provider._OpenRouterTransport._modify_request(request))
    modified = json.loads(b"".join(request.stream))
    assert "extra_body" not in modified
    assert "reasoning_effort" not in modified
    assert modified["custom"] is True
    assert modified["provider"] == {"only": ["provider-a", "provider-b"], "allow_fallbacks": False}
    if effort is None:
        assert "reasoning" not in modified
    else:
        assert modified["reasoning"] == {"enabled": effort != "none", "effort": effort}
