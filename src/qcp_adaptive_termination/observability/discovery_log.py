"""Minimal JSON records for discovery calls and their actual selection flow."""

import json
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from qcp_adaptive_termination.llm.runner import AgentRunResult


def _reasoning(items: Sequence[Mapping[str, Any]]) -> str | None:
    texts: list[str] = []
    for item in items:
        if item.get("type") != "reasoning":
            continue
        for block in [*(item.get("summary") or []), *(item.get("content") or [])]:
            text = block.get("text") or block.get("reasoning_text")
            if isinstance(text, str) and text and text not in texts:
                texts.append(text)
    return "\n\n".join(texts) if texts else None


def _call_data(result: AgentRunResult[Any]) -> dict[str, Any]:
    messages = []
    for item in result.continuation_input:
        if item.get("role") != "user":
            continue
        content = item.get("content", "")
        messages.append(content if isinstance(content, str) else "\n".join(block.get("text", "") for block in content))
    return {
        "cache_hit": result.cache_hit,
        "reasoning": _reasoning(result.continuation_input),
        "prompts": {"user": "\n".join(messages)},
    }


@dataclass
class DiscoveryLog:
    """One discovery invocation, with grouped agent records and a compact overview."""

    output_dir: Path | None
    relevant_agents: frozenset[str] | None = None
    relevance: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    relevance_prompts: dict[int, dict[str, Any]] = field(default_factory=dict)
    schema_descriptions: list[dict[str, Any]] = field(default_factory=list)
    schema_prompts: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=lambda: {"rounds": [], "final_agents": [], "stop_reason": None})

    def write(self, filename: str, data: Any):
        if self.output_dir is None:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / filename
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

    def start_round(self, round_idx: int, queries: list[str]):
        self.summary["rounds"].append(
            {
                "round": round_idx,
                "queries": [{"query_id": i, "query": query, "candidates": []} for i, query in enumerate(queries)],
            }
        )

    def candidates(self, results: list[tuple[str, list[str]]]):
        queries = self.summary["rounds"][-1]["queries"]
        for entry, (_, agents) in zip(queries, results, strict=True):
            entry["candidates"] = agents

    def confirmed(self, agent_names: list[str]):
        self.summary["final_agents"] = list(agent_names)

    def finish(self, agent_names: list[str], reason: str):
        self.confirmed(agent_names)
        self.summary["stop_reason"] = reason

    def ground_truth(self, agent_name: str | None) -> bool | None:
        if self.relevant_agents is None or agent_name is None:
            return None
        return agent_name in self.relevant_agents

    def boundary(
        self,
        round_idx: int,
        query_idx: int,
        window_idx: int,
        result: AgentRunResult[Any],
        rank_to_agent: dict[int, str],
        previous: dict[int, bool],
        selected: set[str],
        error: str | None = None,
        *,
        attempt: int = 0,
    ):
        decisions = []
        for decision in result.output.decisions:
            name = rank_to_agent.get(decision.rank)
            entry = {
                "rank": decision.rank,
                "agent_name": name,
                "is_relevant": decision.is_relevant,
                "relevance_ground_truth": self.ground_truth(name),
            }
            if name in selected:
                entry["already_confirmed"] = True
            if decision.rank in previous and previous[decision.rank] != decision.is_relevant:
                entry["effective_is_relevant"] = previous[decision.rank]
            decisions.append(entry)
        data = {
            **_call_data(result),
            "attempt": attempt,
            "decisions": decisions,
            "expand_to_rank": result.output.expand_to_rank,
        }
        if error is not None:
            data["validation_error"] = error
        suffix = f"_a{attempt}" if attempt else ""
        self.write(f"boundary_r{round_idx}_q{query_idx}_w{window_idx}{suffix}.json", data)

    def agent_relevance(self, round_idx: int, agent_name: str, query_ids: list[int], result: AgentRunResult[Any]):
        data = _call_data(result)
        self.relevance_prompts.setdefault(round_idx, {})[agent_name] = data.pop("prompts")
        self.relevance.setdefault(round_idx, []).append(
            {
                "agent_name": agent_name,
                "query_ids": query_ids,
                "relevance_ground_truth": self.ground_truth(agent_name),
                **data,
                **result.output.model_dump(mode="json"),
            }
        )

    def step(self, name: str, round_idx: int, result: AgentRunResult[Any]):
        self.write(
            f"{name}_r{round_idx}.json",
            {
                **_call_data(result),
                **result.output.model_dump(mode="json"),
            },
        )

    def schema_description(self, agent_name: str, result: AgentRunResult[Any]):
        data = _call_data(result)
        self.schema_prompts[agent_name] = data.pop("prompts")
        self.schema_descriptions.append(
            {
                "agent_name": agent_name,
                **data,
                "descriptions": result.output.model_dump(mode="json"),
            }
        )

    def flush(self):
        for round_idx, entries in self.relevance.items():
            self.write(
                f"relevance_r{round_idx}.json",
                {
                    "prompts": dict(sorted(self.relevance_prompts[round_idx].items())),
                    "agents": sorted(entries, key=lambda entry: entry["agent_name"]),
                },
            )
        if self.schema_descriptions:
            self.write(
                "schema_descriptions.json",
                {
                    "prompts": dict(sorted(self.schema_prompts.items())),
                    "agents": sorted(self.schema_descriptions, key=lambda entry: entry["agent_name"]),
                },
            )
        self.write("discovery.json", self.summary)


_current_log: ContextVar[DiscoveryLog | None] = ContextVar("discovery_log", default=None)
_ground_truth: ContextVar[frozenset[str] | None] = ContextVar("discovery_ground_truth", default=None)


def get_log() -> DiscoveryLog | None:
    return _current_log.get()


@contextmanager
def relevance_ground_truth_context(extra: Mapping[str, Any] | None):
    """Scope reference labels for the original query to one discovery run."""
    names = extra.get("relevant_data_agents") if extra is not None else None
    relevant = frozenset(names) if isinstance(names, list) and all(isinstance(name, str) for name in names) else None
    token = _ground_truth.set(relevant)
    try:
        yield
    finally:
        _ground_truth.reset(token)


@contextmanager
def discovery_logging():
    from qcp_adaptive_termination.observability.context import get_config, get_output_dir

    if not get_config().discovery.decision_logging:
        token = _current_log.set(None)
        try:
            yield None
        finally:
            _current_log.reset(token)
        return

    log = DiscoveryLog(get_output_dir(), relevant_agents=_ground_truth.get())
    token = _current_log.set(log)
    try:
        yield log
    except Exception:
        log.summary["stop_reason"] = "failed"
        raise
    finally:
        try:
            log.flush()
        finally:
            _current_log.reset(token)
