"""LLM call wrappers for the iterative embedding filter."""

import asyncio
import json
import logging
import os
from collections import Counter
from itertools import count
from pathlib import Path
from tempfile import mkstemp
from typing import Any

import numpy as np
from agents.exceptions import ModelBehaviorError
from pydantic import BaseModel

import qcp_adaptive_termination.agent_registry as agent_registry
from qcp_adaptive_termination.embedding import VectorIndex
from qcp_adaptive_termination.llm import runner
from qcp_adaptive_termination.models import AgentRegistryType, AgentRole, DataAgent
from qcp_adaptive_termination.models.agent import AgentRegistryData
from qcp_adaptive_termination.observability import context, tracing
from qcp_adaptive_termination.observability.discovery_log import get_log

# --- Output models ---


class _SingleAgentRelevanceResult(BaseModel):
    is_relevant: bool


class _RankDecision(BaseModel):
    rank: int
    is_relevant: bool


class BoundaryResult(BaseModel):
    decisions: list[_RankDecision]
    expand_to_rank: int | None = None


class DecomposerResult(BaseModel):
    queries: list[str]


class AgentRelevanceResult(BaseModel):
    is_relevant: bool
    covered_aspects: str
    missing_aspects: str


class QueryCompletenessResult(BaseModel):
    is_complete: bool
    data_not_available: bool
    queries: list[str]


def _validate_boundary_decisions(
    boundary: BoundaryResult, shown_ranks: list[int], rank_to_agent: dict[int, str], query: str
):
    counts = Counter(decision.rank for decision in boundary.decisions)
    expected = set(shown_ranks)
    missing = {rank: rank_to_agent[rank] for rank in sorted(expected - counts.keys())}
    duplicates = sorted(rank for rank, count in counts.items() if count > 1)
    unexpected = sorted(counts.keys() - expected)
    if missing or duplicates or unexpected:
        raise ModelBehaviorError(
            f"Invalid boundary decisions for query {query!r}: "
            f"missing={missing}, duplicate_ranks={duplicates}, unexpected_ranks={unexpected}. "
            "Every shown rank must have exactly one decision."
        )


def write_boundary_log(boundary_log: dict[str, Any]) -> None:
    """Persist the current round's boundary responses as they arrive."""
    output_dir = context.get_output_dir()
    if output_dir is None:
        return
    if not context.get_config().discovery.decision_logging:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"round_{boundary_log['round']}_boundary_decision.json"
    descriptor, temporary = mkstemp(dir=output_dir, prefix=f".{path.name}.")
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(boundary_log, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


# --- LLM steps ---


async def baseline_filter(query: str, agent: DataAgent) -> tuple[DataAgent, bool]:
    schema = await agent_registry.build_registry_string(agent, AgentRegistryType.TECHNICAL)
    result = await runner.run_llm(
        role=AgentRole.DISCOVERY_BASELINE_FILTER,
        agent_name=agent.name,
        prompt_parameters={"schema": schema, "query": query},
        output_type=_SingleAgentRelevanceResult,
    )
    is_relevant = result.output.is_relevant
    if log := get_log():
        log.agent_relevance(0, agent.name, [0], result)
    logging.info("Baseline filter [%s] is_relevant=%s", agent.name, is_relevant)
    tracing.append_to_span_output({f"{agent.name}_relevant": is_relevant})
    return agent, is_relevant


async def select_candidates(
    query: str,
    query_embedding: np.ndarray,
    vector_index: VectorIndex[tuple[str, str, str]],
    agent_data: dict[str, AgentRegistryData],
    selected_set: set[str],
    top_cols_per_agent: int,
    boundary_window: int,
    *,
    round_idx: int = 0,
    query_idx: int = 0,
    boundary_log: dict[str, Any] | None = None,
) -> tuple[str, list[str]]:
    """Evaluate a ranking, expanding until the LLM stops or all agents have been shown."""
    agent_col_hits: dict[str, list[tuple[float, str, str]]] = {}
    for (agent_name, table_name, col_name), dist in vector_index.search_all(query_embedding):
        cols = agent_col_hits.setdefault(agent_name, [])
        if len(cols) < top_cols_per_agent:
            cols.append((dist, table_name, col_name))

    agent_best_hit = {name: cols[0] for name, cols in agent_col_hits.items()}
    agents_by_distance = sorted(agent_best_hit.items(), key=lambda x: x[1][0])
    rank_to_agent = {rank: name for rank, (name, _) in enumerate(agents_by_distance, start=1)}

    def _build_ranked_lines(window: list[tuple[str, tuple[float, str, str]]]) -> list[str]:
        lines = []
        for rank, (name, (_dist, best_tbl, _)) in enumerate(window, start=1):
            td = agent_data[name].individual_descriptions.get(best_tbl)
            tbl_nl = td.natural_language_description if td else best_tbl
            col_parts = []
            for col_dist, col_tbl, col_col in agent_col_hits[name]:
                col_td = agent_data[name].individual_descriptions.get(col_tbl)
                col_nl = (
                    col_td.columns[col_col].natural_language_description
                    if col_td and col_col in col_td.columns
                    else col_col
                )
                col_parts.append(f"{col_nl} (L2={col_dist:.4f})")
            lines.append(f"[{rank}] {tbl_nl} {' '.join(col_parts)}")
        return lines

    def _tail_line(shown_count: int) -> str | None:
        tail = agents_by_distance[shown_count:]
        if not tail:
            return None
        tail_dists = [d for _, (d, _, _) in tail]
        return f"[tail] {len(tail)} agents not shown, L2 range: {min(tail_dists):.4f} to {max(tail_dists):.4f}"

    all_ranked_lines = _build_ranked_lines(agents_by_distance)
    if boundary_log is None:
        boundary_log = {"round": round_idx, "searches": []}
    search_log: dict[str, Any] = {
        "query": query,
        "ranked_agents": [
            {"rank": rank, "agent_name": name, "l2_distance": float(hit[0])}
            for rank, (name, hit) in enumerate(agents_by_distance, start=1)
        ],
        "llm_calls": [],
    }
    boundary_log["searches"].append(search_log)
    write_boundary_log(boundary_log)
    current_window_size = min(boundary_window, len(agents_by_distance))
    shown_ranks = list(range(1, current_window_size + 1))
    prompt_lines = all_ranked_lines[:current_window_size]
    tail = _tail_line(current_window_size)
    prompt_lines.append(tail or "[all agents shown — no further agents exist]")

    logging.info(
        "Iterative Embedding Filter query %r — boundary ranked agents (window=%d/%d):",
        query,
        current_window_size,
        len(agents_by_distance),
    )
    for rank, line in enumerate(all_ranked_lines[:current_window_size], start=1):
        logging.info("  agent_name=%s %s", rank_to_agent[rank], line)

    all_decisions: dict[int, bool] = {}

    for expansion in count():
        ranked_agents = "\n".join(prompt_lines)
        for attempt in range(3):
            result = await runner.run_llm(
                role=AgentRole.DISCOVERY_EMBEDDING_BOUNDARY_FINDER,
                prompt_parameters={
                    "query": query,
                    "ranked_agents": ranked_agents,
                },
                output_type=BoundaryResult,
            )
            boundary = result.output
            try:
                _validate_boundary_decisions(boundary, shown_ranks, rank_to_agent, query)
            except ModelBehaviorError as exc:
                if log := get_log():
                    log.boundary(
                        round_idx, query_idx, expansion, result, rank_to_agent, all_decisions,
                        selected_set, str(exc), attempt=attempt,
                    )
                search_log["llm_calls"].append({
                    "expansion": expansion,
                    "attempt": attempt,
                    "window_size": current_window_size,
                    "shown_ranks": shown_ranks,
                    "decisions": [
                        {
                            "rank": decision.rank,
                            "agent_name": rank_to_agent.get(decision.rank),
                            "is_relevant": decision.is_relevant,
                            "effective_is_relevant": all_decisions.get(decision.rank),
                        }
                        for decision in boundary.decisions
                    ],
                    "expand_to_rank": boundary.expand_to_rank,
                    "validation_error": str(exc),
                })
                write_boundary_log(boundary_log)
                logging.warning(
                    "Boundary attempt %d/3 failed validation: %s", attempt + 1, exc
                )
                if attempt == 2:
                    raise
                # Change the prompt/cache key so a cached invalid answer cannot repeat unchanged.
                ranked_agents = (
                    "\n".join(prompt_lines)
                    + f"\n\nCorrection attempt {attempt + 1}: the previous response was invalid. {exc}\n"
                    + f"Return exactly one decision for each of these ranks: {shown_ranks}. "
                    + "Return the complete decisions list, with no duplicates or other ranks."
                )
                continue
            if log := get_log():
                log.boundary(
                    round_idx, query_idx, expansion, result, rank_to_agent, all_decisions,
                    selected_set, attempt=attempt,
                )
            break

        for d in boundary.decisions:
            if d.rank not in all_decisions:
                all_decisions[d.rank] = d.is_relevant

        decision_records = [
            {
                "rank": decision.rank,
                "agent_name": rank_to_agent.get(decision.rank),
                "is_relevant": decision.is_relevant,
                "effective_is_relevant": all_decisions[decision.rank],
            }
            for decision in boundary.decisions
        ]
        search_log["llm_calls"].append({
            "expansion": expansion,
            "attempt": attempt,
            "window_size": current_window_size,
            "shown_ranks": shown_ranks,
            "decisions": decision_records,
            "expand_to_rank": boundary.expand_to_rank,
        })
        write_boundary_log(boundary_log)

        logging.info(
            "Iterative Embedding Filter round %d query %r (expansion=%d): decisions=%s expand_to_rank=%s",
            boundary_log["round"],
            query,
            expansion,
            decision_records,
            boundary.expand_to_rank,
        )

        if boundary.expand_to_rank is None or boundary.expand_to_rank <= current_window_size:
            break
        if current_window_size >= len(agents_by_distance):
            break

        new_window_size = min(boundary.expand_to_rank, len(agents_by_distance))
        new_tail_lines = all_ranked_lines[current_window_size:new_window_size]
        new_ranks = list(range(current_window_size + 1, new_window_size + 1))
        logging.info(
            "Iterative Embedding Filter query %r: expanding window %d → %d (%d new agents)",
            query,
            current_window_size,
            new_window_size,
            len(new_tail_lines),
        )
        current_window_size = new_window_size

        relevant_ranks = sorted(r for r, v in all_decisions.items() if v)
        shown_ranks = relevant_ranks + new_ranks
        curated_prior = [all_ranked_lines[r - 1] for r in relevant_ranks if r <= len(all_ranked_lines)]
        tail = _tail_line(current_window_size)
        tail_part = [tail] if tail else ["[all agents shown — no further agents exist]"]
        prompt_lines = curated_prior + new_tail_lines + tail_part

    candidates = [
        name
        for rank, (name, _) in enumerate(agents_by_distance[:current_window_size], start=1)
        if all_decisions[rank] and name not in selected_set
    ]
    return query, candidates


async def agent_relevance(
    agent_name: str,
    matched_queries: list[str],
    query: str,
    agent_data: dict[str, AgentRegistryData],
    semaphore: asyncio.Semaphore,
    round_label: str,
    *,
    round_idx: int = 0,
    query_ids: list[int] | None = None,
) -> tuple[str, bool, str, str]:
    schema = agent_data[agent_name].technical_description
    matched_str = "\n".join(f"- {q}" for q in matched_queries)
    async with semaphore:
        result = await runner.run_llm(
            role=AgentRole.DISCOVERY_ITERATIVE_EMBEDDING_FILTER_AGENT_RELEVANCE,
            agent_name=f"{round_label} - {agent_name}",
            prompt_parameters={
                "query": query,
                "matched_queries": matched_str,
                "schema": schema,
            },
            output_type=AgentRelevanceResult,
        )
    relevance = result.output
    if log := get_log():
        log.agent_relevance(round_idx, agent_name, query_ids or [], result)
    logging.info(
        "Iterative Embedding Filter agent [%s] is_relevant=%s matched=%s covered=%r missing=%r",
        agent_name,
        relevance.is_relevant,
        matched_queries,
        relevance.covered_aspects,
        relevance.missing_aspects,
    )
    return agent_name, relevance.is_relevant, relevance.covered_aspects, relevance.missing_aspects


async def decompose(query: str, failed_queries: list[tuple[str, str]], *, round_idx: int = 0) -> list[str]:
    failed_str = "\n".join(f"- {q} ({reason})" for q, reason in failed_queries)
    result = await runner.run_llm(
        role=AgentRole.DISCOVERY_ITERATIVE_EMBEDDING_FILTER_DECOMPOSER,
        prompt_parameters={"query": query, "failed_queries": failed_str},
        output_type=DecomposerResult,
    )
    queries = result.output.queries
    if log := get_log():
        log.step("decomposer", round_idx, result)
    logging.info("Iterative Embedding Filter: queries=%s", queries)
    return queries


async def query_completeness(
    query: str,
    selected_order: list[str],
    agent_coverage: dict[str, tuple[str, str]],
    failed_queries: list[tuple[str, str]],
    round_label: str,
    *,
    round_idx: int = 0,
) -> QueryCompletenessResult:
    coverage_lines = [
        f"Agent {name}: {agent_coverage[name][0]}"
        + (f" - Missing: {agent_coverage[name][1]}" if agent_coverage[name][1] else "")
        for name in selected_order
    ]
    result = await runner.run_llm(
        role=AgentRole.DISCOVERY_ITERATIVE_EMBEDDING_FILTER_QUERY_COMPLETENESS,
        agent_name=round_label,
        prompt_parameters={
            "query": query,
            "agent_coverage_summary": "\n".join(coverage_lines),
            "failed_queries": "\n".join(f"- {q} ({reason})" for q, reason in failed_queries),
            "original_query_found_nothing": "",
        },
        output_type=QueryCompletenessResult,
    )
    if log := get_log():
        log.step("completeness", round_idx, result)
    return result.output


async def try_decompose(
    query: str,
    failed_queries: list[tuple[str, str]],
    all_tried_queries: set[str],
    round_idx: int,
) -> list[str] | None:
    """Call the decomposer and return new queries, or None if nothing new was produced."""
    new_queries = [q for q in await decompose(query, failed_queries, round_idx=round_idx) if q not in all_tried_queries]
    if not new_queries:
        logging.info(
            "Iterative Embedding Filter round %d: decomposer returned no new queries, stopping",
            round_idx,
        )
        return None
    all_tried_queries.update(new_queries)
    return new_queries
