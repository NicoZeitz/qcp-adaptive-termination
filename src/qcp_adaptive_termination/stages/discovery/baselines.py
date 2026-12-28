"""Single-call selection and pure embedding selection over agent metadata."""

import math

from agents.exceptions import ModelBehaviorError
from pydantic import BaseModel, Field

import qcp_adaptive_termination.agent_registry as agent_registry
import qcp_adaptive_termination.embedding as embedding
from qcp_adaptive_termination.embedding import VectorIndex
from qcp_adaptive_termination.llm import runner
from qcp_adaptive_termination.models import AgentRegistryType, AgentRole, DataAgent
from qcp_adaptive_termination.observability import context
from qcp_adaptive_termination.observability.discovery_log import get_log


class SingleLLMSelection(BaseModel):
    relevant_agent_names: list[str] = Field(description="Names of all relevant agents, without duplicates")


async def embedding_agent_ranking(query: str, data_agents: list[DataAgent]) -> list[DataAgent]:
    """Rank distinct agents by their closest column's squared L2 distance."""
    if not data_agents:
        return []
    if len({a.name for a in data_agents}) != len(data_agents):
        raise ValueError("Agent names must be unique")
    agent_data = await agent_registry.load(data_agents)
    entries, descriptions = [], []
    for agent in data_agents:
        for table_name, table in agent_data[agent.name].individual_descriptions.items():
            for column_name, column in table.columns.items():
                entries.append((agent.name, table_name, column_name))
                descriptions.append(f"{table.natural_language_description} {column.natural_language_description}")
    if not entries:
        raise ValueError("Embedding baseline requires at least one column description")
    vectors = await embedding.create(descriptions)
    index = VectorIndex.build(list(zip(entries, vectors, strict=True)))
    query_vector = await embedding.create(query)
    best: dict[str, float] = {}
    for (name, _table, _column), distance in index.search_all(query_vector):
        best[name] = min(best.get(name, math.inf), float(distance))
    missing = {a.name for a in data_agents} - best.keys()
    if missing:
        raise ValueError(f"Agents without column embeddings: {sorted(missing)}")
    order = {a.name: i for i, a in enumerate(data_agents)}
    return sorted(data_agents, key=lambda a: (best[a.name], order[a.name]))


def top_k_count(fraction: float, total_agents: int) -> int:
    if not 0 < fraction <= 1:
        raise ValueError("top-k fraction must be in (0, 1]")
    if total_agents < 0:
        raise ValueError("total_agents must be nonnegative")
    return min(total_agents, math.ceil(fraction * total_agents))


async def filter_by_embedding_top_k(query: str, data_agents: list[DataAgent]) -> list[DataAgent]:
    ranking = await embedding_agent_ranking(query, data_agents)
    selected = ranking[: top_k_count(context.get_config().discovery.top_k_fraction, len(data_agents))]
    if log := get_log():
        log.finish([a.name for a in selected], "embedding_top_k_complete")
    return selected


async def filter_by_single_llm(query: str, data_agents: list[DataAgent]) -> list[DataAgent]:
    """Send every complete schema in one selection call, without truncation."""
    if not data_agents:
        return []
    names = [a.name for a in data_agents]
    if len(names) != len(set(names)):
        raise ValueError("Agent names must be unique")
    schemas = await agent_registry.build_registry_string(data_agents, AgentRegistryType.TECHNICAL)
    result = await runner.run_llm(
        role=AgentRole.DISCOVERY_SINGLE_LLM_FILTER,
        prompt_parameters={"schemas": schemas, "query": query},
        output_type=SingleLLMSelection,
    )
    selected = result.output.relevant_agent_names
    unknown = set(selected) - set(names)
    if unknown or len(selected) != len(set(selected)):
        raise ModelBehaviorError(f"Invalid single-call selection: unknown={sorted(unknown)}, names={selected}")
    selected_set = set(selected)
    relevant = [a for a in data_agents if a.name in selected_set]
    if log := get_log():
        log.finish([a.name for a in relevant], "single_llm_complete")
    return relevant
